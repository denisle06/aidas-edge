from __future__ import annotations

import math
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from ..storage.repository import Repository
from .inference import BEHAVIOR_CLASSES, DROWSINESS_CLASSES, InferenceResult
from .telemetry.source import utc_iso


_DRIVER_STATES = {"attentive", "warning", "dangerous"}
_SUPPORTED_MODEL_LABELS = frozenset((*BEHAVIOR_CLASSES, *DROWSINESS_CLASSES))
_STATE_PRIORITY = {"unknown": 0, "attentive": 1, "warning": 2, "dangerous": 3}


def _duration(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"class_map {field} must be a finite nonnegative number")
    return float(value)


def validate_class_map(class_map: dict[str, Any]) -> None:
    if not isinstance(class_map, dict):
        raise ValueError("ai.class_map must be an object")
    for label, rule in class_map.items():
        if not isinstance(label, str) or not label or not isinstance(rule, dict):
            raise ValueError("Each ai.class_map entry must map a model label to a rule object")
        if label not in _SUPPORTED_MODEL_LABELS:
            raise ValueError(f"ai.class_map label {label!r} is not a supported model class")
        if rule.get("driver_state") not in _DRIVER_STATES:
            raise ValueError(f"class_map rule {label!r} must set driver_state to attentive, warning, or dangerous")
        threshold = rule.get("confidence_threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"class_map rule {label!r} must set confidence_threshold between 0 and 1")
        for field in ("minimum_duration_seconds", "clear_after_seconds", "cooldown_seconds"):
            _duration(rule.get(field), field)
        if rule["driver_state"] != "attentive":
            if rule.get("param") != "health" or rule.get("subparam") not in {"fatigue", "distraction"}:
                raise ValueError(f"class_map rule {label!r} must map confirmed events to health fatigue or distraction")
            if isinstance(rule.get("severity"), bool) or rule.get("severity") not in {1, 2, 3}:
                raise ValueError(f"class_map rule {label!r} must set severity to 1, 2, or 3")
        detail = rule.get("detail")
        if detail is not None and (not isinstance(detail, str) or detail not in {"eyes_closed", "yawning", "distraction"}):
            raise ValueError(f"class_map rule {label!r} detail must use a supported model semantic")


@dataclass
class _Episode:
    label: str
    rule: dict[str, Any]
    trip_uuid: str | None
    started_at: datetime
    last_detected_at: datetime
    confidence: float
    model_name: str
    model_version: str | None
    confirmed: bool = False
    absent_since: datetime | None = None


class EventProcessor:
    def __init__(
        self,
        repository: Repository,
        class_map: dict[str, Any],
        stale_timeout_seconds: float,
        model_name: str,
        model_version: str | None,
        publish: Callable[[str, dict[str, Any]], None] | None = None,
    ):
        validate_class_map(class_map)
        self.repository = repository
        self.class_map = class_map
        self.stale_timeout_seconds = stale_timeout_seconds
        self.model_name = model_name
        self.model_version = model_version
        self.publish = publish
        self._lock = threading.RLock()
        self._episodes: dict[str, _Episode] = {}
        self._last_result_at: datetime | None = None
        self._last_trip_uuid: str | None = None
        self._last_confidence: float | None = None
        self._last_status = "unknown"
        self._last_alert_at: dict[str, datetime] = {}

    def process(self, result: InferenceResult, trip_uuid: str | None) -> None:
        with self._lock:
            if self._episodes and any(episode.trip_uuid != trip_uuid for episode in self._episodes.values()):
                for label in list(self._episodes):
                    self._close_episode(label, result.timestamp, truncated=True)
            self._last_result_at = result.timestamp
            self._last_trip_uuid = trip_uuid
            self._last_confidence = None
            seen: set[str] = set()
            for detection in result.detections:
                rule = self.class_map.get(detection.class_name)
                if not rule or detection.confidence < float(rule["confidence_threshold"]):
                    continue
                label = detection.class_name
                seen.add(label)
                self._last_confidence = max(self._last_confidence or 0.0, detection.confidence)
                episode = self._episodes.get(label)
                if episode is None:
                    episode = _Episode(
                        label, rule, trip_uuid, result.timestamp, result.timestamp,
                        detection.confidence, detection.model_name, detection.model_version,
                    )
                    self._episodes[label] = episode
                else:
                    episode.last_detected_at = result.timestamp
                    episode.absent_since = None
                    episode.confidence = max(episode.confidence, detection.confidence)
                if not episode.confirmed and (result.timestamp - episode.started_at).total_seconds() >= float(rule["minimum_duration_seconds"]):
                    episode.confirmed = True
            for label, episode in list(self._episodes.items()):
                if label in seen:
                    continue
                if episode.rule["driver_state"] == "attentive":
                    self._close_episode(label, episode.last_detected_at, truncated=True)
                    continue
                if episode.absent_since is None:
                    episode.absent_since = result.timestamp
                elif (result.timestamp - episode.absent_since).total_seconds() >= float(episode.rule["clear_after_seconds"]):
                    self._close_episode(label, episode.last_detected_at, truncated=False)
            self._update_status(result.timestamp, trip_uuid)

    def snapshot(self, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now(timezone.utc)
        with self._lock:
            if self._last_result_at is None or (now - self._last_result_at).total_seconds() > self.stale_timeout_seconds:
                if self._last_result_at is not None:
                    for label in list(self._episodes):
                        self._close_episode(label, self._episodes[label].last_detected_at, truncated=True)
                self._update_status(now, self._last_trip_uuid)
            return {
                "driver_status": self._last_status,
                "confidence": self._last_confidence,
                "updated_at": utc_iso(self._last_result_at) if self._last_result_at else utc_iso(now),
                "source": "edge-dms",
            }

    def finish_trip(self, trip_uuid: str, ended_at: datetime, interrupted: bool) -> None:
        with self._lock:
            for label, episode in list(self._episodes.items()):
                if episode.trip_uuid == trip_uuid:
                    truncated = interrupted or (
                        ended_at - episode.last_detected_at
                    ).total_seconds() > self.stale_timeout_seconds
                    self._close_episode(label, episode.last_detected_at, truncated=truncated)
            self._update_status(ended_at, trip_uuid)

    @staticmethod
    def _event_id(episode: _Episode) -> str:
        namespace = uuid.UUID(episode.trip_uuid) if episode.trip_uuid else uuid.NAMESPACE_URL
        return str(uuid.uuid5(namespace, f"{episode.label}:{utc_iso(episode.started_at)}"))

    def _close_episode(self, label: str, ended_at: datetime, truncated: bool) -> None:
        episode = self._episodes.pop(label, None)
        if episode is None or not episode.confirmed:
            return
        rule = episode.rule
        event_id = self._event_id(episode)
        duration = max(0.0, (episode.last_detected_at - episode.started_at).total_seconds())
        if episode.trip_uuid and rule["driver_state"] != "attentive":
            sample = self.repository.latest_sample(episode.trip_uuid)
            self.repository.insert_event({
                "event_id": event_id, "trip_uuid": episode.trip_uuid,
                "ts": utc_iso(episode.started_at), "end_time": utc_iso(ended_at),
                "param": rule["param"], "subparam": rule["subparam"], "detail": rule.get("detail"),
                "severity": int(rule["severity"]), "duration_seconds": duration,
                "confidence": episode.confidence, "lat": sample["lat"] if sample else None,
                "lon": sample["lon"] if sample else None, "model_name": episode.model_name,
                "model_version": episode.model_version, "source": "edge-dms",
                "truncated": truncated, "class_name": episode.label,
            })
            if self.publish:
                self.publish("ai.event", {
                    "event_id": event_id, "trip_uuid": episode.trip_uuid,
                    "ts": utc_iso(episode.started_at), "end_time": utc_iso(ended_at),
                    "type": f"{rule['param']}.{rule['subparam']}", "detail": rule.get("detail"),
                    "severity": int(rule["severity"]), "duration_seconds": duration,
                    "confidence": episode.confidence, "source": "edge-dms", "truncated": truncated,
                })
            log_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{event_id}:completed"))
            log_ts = utc_iso(ended_at)
            log_message = f"Confirmed event completed ({episode.label})"
            self.repository.insert_ai_log(
                log_id, log_ts, "INFO", log_message,
                episode.trip_uuid, event_id,
            )
            if self.publish:
                self.publish("ai.log", {
                    "log_id": log_id, "ts": log_ts, "level": "INFO",
                    "message": log_message, "trip_uuid": episode.trip_uuid,
                    "event_id": event_id, "source": "edge-dms",
                })
        self._update_status(ended_at, episode.trip_uuid)

    def _update_status(self, at: datetime, trip_uuid: str | None = None) -> None:
        state = "unknown"
        confidence = None
        selected: _Episode | None = None
        for episode in self._episodes.values():
            if not episode.confirmed:
                continue
            candidate = episode.rule["driver_state"]
            if _STATE_PRIORITY[candidate] > _STATE_PRIORITY[state]:
                state, confidence, selected = candidate, episode.confidence, episode
            elif candidate == state:
                confidence = max(confidence or 0.0, episode.confidence)
        if state != self._last_status:
            message = f"Driver state changed to {state}"
            if selected:
                message += f" ({selected.label})"
            timestamp = utc_iso(at)
            event_id = self._event_id(selected) if selected else None
            log_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"driver-state:{trip_uuid or ''}:{state}:{timestamp}",
            ))
            level = "WARNING" if state in {"warning", "dangerous"} else "INFO"
            self.repository.insert_ai_log(log_id, timestamp, level, message, trip_uuid, event_id)
            if self.publish:
                self.publish("ai.log", {
                    "log_id": log_id, "ts": timestamp, "level": level,
                    "message": message, "trip_uuid": trip_uuid,
                    "event_id": event_id, "source": "edge-dms",
                })
            if self.publish:
                if state in {"warning", "dangerous"} and selected:
                    last = self._last_alert_at.get(selected.label)
                    cooldown = float(selected.rule["cooldown_seconds"])
                    if last is None or (at - last).total_seconds() >= cooldown:
                        self._last_alert_at[selected.label] = at
                        self.publish("driver.alert", {
                            "action": "update", "driver_status": state,
                            "severity": selected.rule.get("severity"),
                            "message": f"Driver state changed to {state} ({selected.label})",
                            "ts": utc_iso(at), "event_id": self._event_id(selected),
                        })
                else:
                    self.publish("driver.alert", {
                        "action": "update" if state == "attentive" else "clear",
                        "driver_status": state, "severity": None,
                        "message": f"Driver state changed to {state}", "ts": utc_iso(at),
                        "event_id": None,
                    })
            self._last_status = state
        self._last_confidence = confidence
