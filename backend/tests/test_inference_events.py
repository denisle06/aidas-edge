from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.config import PROJECT_ROOT, load_settings
from app.services.camera import Frame
from app.services.events import EventProcessor
from app.services.inference import Detection, InferenceResult
from app.storage.database import Database
from app.storage.repository import Repository


def active_trip_repository(tmp_path: Path):
    database = Database(tmp_path / "edge.db", Path(__file__).parents[1] / "app/storage/schema.sql")
    database.initialize()
    repository = Repository(database)
    trip, _created = repository.start_trip("event-trip", "driver", "device", "simulator")
    return repository, trip["trip_uuid"]


def make_event_processor(repository, class_map=None):
    return EventProcessor(
        repository=repository,
        class_map=class_map or {},
        stale_timeout_seconds=2,
        model_name="YOLO26n",
        model_version="configured-v1",
    )


def result(at, detections, sequence=1):
    return InferenceResult(sequence, at, detections, 12.5, source="edge-dms")


def test_temporal_events_use_detection_timestamps_and_mark_interruption(tmp_path):
    repository, trip_uuid = active_trip_repository(tmp_path)
    rule = {
        "driver_state": "warning", "confidence_threshold": 0.7,
        "minimum_duration_seconds": 2.0, "clear_after_seconds": 1.0,
        "cooldown_seconds": 5.0, "param": "health", "subparam": "fatigue",
        "detail": "eyes_closed", "severity": 2,
    }
    processor = make_event_processor(repository, {"eyes_closed": rule})
    start = datetime.now(timezone.utc)
    detection = Detection(0, "eyes_closed", 0.91, [1, 2, 8, 9])

    processor.process(result(start, [detection]), trip_uuid)
    processor.process(result(start + timedelta(seconds=2), [detection], 2), trip_uuid)
    assert processor.snapshot(start + timedelta(seconds=2))["driver_status"] == "warning"
    assert any("Driver state changed to warning" in row["message"] for row in repository.list_ai_logs(50, None)["items"])
    assert repository.list_events(trip_uuid, 50, None)["items"] == []

    processor.process(result(start + timedelta(seconds=3), [], 3), trip_uuid)
    processor.finish_trip(trip_uuid, start + timedelta(seconds=4), interrupted=True)
    with repository.database.connection() as connection:
        rows = connection.execute("SELECT * FROM events WHERE trip_uuid=?", (trip_uuid,)).fetchall()
    assert len(rows) == 1
    assert rows[0]["duration_seconds"] == 2.0
    assert rows[0]["truncated"] == 1
    assert rows[0]["class_name"] == "eyes_closed"
    assert rows[0]["model_name"] == "YOLO26n"
    assert repository.list_ai_logs(50, None)["items"]

    replay = make_event_processor(repository, {"eyes_closed": rule})
    replay.process(result(start, [detection]), trip_uuid)
    replay.process(result(start + timedelta(seconds=2), [detection], 2), trip_uuid)
    replay.finish_trip(trip_uuid, start + timedelta(seconds=4), interrupted=True)
    with repository.database.connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM events WHERE trip_uuid=?", (trip_uuid,)).fetchone()[0] == 1


def test_unmapped_or_below_threshold_detections_cannot_create_safety_events(tmp_path):
    repository, trip_uuid = active_trip_repository(tmp_path)
    start = datetime.now(timezone.utc)
    policy = {"eyes_closed": {
        "driver_state": "dangerous", "confidence_threshold": 0.95,
        "minimum_duration_seconds": 0.0, "clear_after_seconds": 1.0,
        "cooldown_seconds": 1.0, "param": "health", "subparam": "fatigue",
        "detail": "eyes_closed", "severity": 3,
    }}
    detection = Detection(13, "unknown_model_class", 0.99, [0, 0, 1, 1])
    processor = make_event_processor(repository, policy)
    processor.process(result(start, [detection]), trip_uuid)

    assert processor.snapshot(start)["driver_status"] == "unknown"
    assert repository.list_events(trip_uuid, 50, None)["items"] == []

    mapped = make_event_processor(repository, policy)
    mapped.process(result(start, [Detection(0, "eyes_closed", 0.8, [0, 0, 1, 1])]), trip_uuid)
    assert mapped.snapshot(start)["driver_status"] == "unknown"
    assert repository.list_events(trip_uuid, 50, None)["items"] == []


def test_stale_inference_clears_driver_state_and_persists_truncated_episode(tmp_path):
    repository, trip_uuid = active_trip_repository(tmp_path)
    processor = make_event_processor(repository, {"eyes_closed": {
        "driver_state": "dangerous", "confidence_threshold": 0.7,
        "minimum_duration_seconds": 0.0, "clear_after_seconds": 1.0,
        "cooldown_seconds": 0.0, "param": "health", "subparam": "fatigue",
        "detail": "eyes_closed", "severity": 3,
    }})
    start = datetime.now(timezone.utc)
    processor.process(result(start, [Detection(0, "eyes_closed", 0.9, [0, 0, 1, 1])]), trip_uuid)
    assert processor.snapshot(start)["driver_status"] == "dangerous"

    assert processor.snapshot(start + timedelta(seconds=3))["driver_status"] == "unknown"
    with repository.database.connection() as connection:
        row = connection.execute("SELECT truncated FROM events WHERE trip_uuid=?", (trip_uuid,)).fetchone()
    assert row["truncated"] == 1


def test_cooldown_rate_limits_alerts_without_dropping_confirmed_events(tmp_path):
    repository, trip_uuid = active_trip_repository(tmp_path)
    alerts = []
    processor = EventProcessor(
        repository, {"eyes_closed": {
            "driver_state": "warning", "confidence_threshold": 0.7,
            "minimum_duration_seconds": 1.0, "clear_after_seconds": 1.0,
            "cooldown_seconds": 100.0, "param": "health", "subparam": "fatigue",
            "detail": "eyes_closed", "severity": 2,
        }},
        stale_timeout_seconds=10, model_name="YOLO26n", model_version="configured-v1",
        publish=lambda kind, data: alerts.append((kind, data)),
    )
    start = datetime.now(timezone.utc)
    detection = Detection(0, "eyes_closed", 0.9, [0, 0, 1, 1])
    processor.process(result(start, [detection]), trip_uuid)
    processor.process(result(start + timedelta(seconds=1), [detection], 2), trip_uuid)
    processor.process(result(start + timedelta(seconds=2), [], 3), trip_uuid)
    processor.process(result(start + timedelta(seconds=4), [], 4), trip_uuid)
    processor.process(result(start + timedelta(seconds=5), [detection], 5), trip_uuid)
    processor.process(result(start + timedelta(seconds=6), [detection], 6), trip_uuid)
    processor.finish_trip(trip_uuid, start + timedelta(seconds=6), interrupted=False)

    driver_alerts = [data for kind, data in alerts if kind == "driver.alert"]
    assert sum(data["action"] == "update" for data in driver_alerts) == 1
    assert any(data["action"] == "clear" for data in driver_alerts)
    assert any(kind == "ai.log" for kind, _data in alerts)
    persisted_logs = repository.list_ai_logs(50, None)["items"]
    published_logs = [data for kind, data in alerts if kind == "ai.log"]
    assert {row["log_id"] for row in persisted_logs} == {data["log_id"] for data in published_logs}
    log_messages = [row["message"] for row in persisted_logs]
    assert any("Driver state changed to warning" in message for message in log_messages)
    assert any("Driver state changed to unknown" in message for message in log_messages)
    with repository.database.connection() as connection:
        event_count = connection.execute("SELECT COUNT(*) FROM events WHERE trip_uuid=?", (trip_uuid,)).fetchone()[0]
    assert event_count == 2


def test_attentive_state_clears_immediately_when_its_mapped_class_disappears(tmp_path):
    repository, trip_uuid = active_trip_repository(tmp_path)
    processor = make_event_processor(repository, {"eyes_open": {
        "driver_state": "attentive", "confidence_threshold": 0.7,
        "minimum_duration_seconds": 0.0, "clear_after_seconds": 5.0,
        "cooldown_seconds": 0.0,
    }})
    start = datetime.now(timezone.utc)
    processor.process(result(start, [Detection(0, "eyes_open", 0.95, [0, 0, 1, 1])]), trip_uuid)
    assert processor.snapshot(start)["driver_status"] == "attentive"

    processor.process(result(start + timedelta(milliseconds=100), [], 2), trip_uuid)
    assert processor.snapshot(start + timedelta(milliseconds=100))["driver_status"] == "unknown"


def test_persisted_event_uses_the_detection_model_provenance(tmp_path):
    repository, trip_uuid = active_trip_repository(tmp_path)
    processor = make_event_processor(repository, {"eyes_closed": {
        "driver_state": "warning", "confidence_threshold": 0.0,
        "minimum_duration_seconds": 0.0, "clear_after_seconds": 0.0,
        "cooldown_seconds": 0.0, "param": "health", "subparam": "fatigue",
        "detail": "eyes_closed", "severity": 2,
    }})
    at = datetime.now(timezone.utc)
    detection = Detection(1, "eyes_closed", 0.96, [1, 2, 8, 9], "drowsiness", "EfficientNet-B0")
    processor.process(result(at, [detection]), trip_uuid)
    processor.finish_trip(trip_uuid, at + timedelta(seconds=1), interrupted=False)

    with repository.database.connection() as connection:
        event = connection.execute("SELECT model_name,model_version,source FROM events WHERE trip_uuid=?", (trip_uuid,)).fetchone()
    assert event is not None
    assert event["model_name"] == "EfficientNet-B0"
    assert event["model_version"] is None
    assert event["source"] == "edge-dms"


def test_default_config_does_not_warn_on_unvalidated_model_output(tmp_path, monkeypatch):
    for name in (
        "AIDAS_CONFIG", "AIDAS_BEHAVIOR_MODEL_PATH", "AIDAS_DROWSINESS_MODEL_PATH",
        "AIDAS_FACE_DETECTOR_MODEL_PATH", "AIDAS_AI_PROVIDER", "AIDAS_AI_DEVICE",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = load_settings(PROJECT_ROOT / "config.yaml")
    repository, trip_uuid = active_trip_repository(tmp_path)
    processor = make_event_processor(repository, settings.model_class_map)
    at = datetime.now(timezone.utc)

    processor.process(result(at, [Detection(1, "eyes_closed", 0.99, [1, 2, 8, 9], "drowsiness", "EfficientNet-B0")]), trip_uuid)

    assert processor.snapshot(at)["driver_status"] == "unknown"
    persisted_events = repository.list_events(trip_uuid, 50, None)
    assert persisted_events is not None
    assert persisted_events["items"] == []


def test_class_map_rejects_labels_not_emitted_by_models(tmp_path):
    repository, _trip_uuid = active_trip_repository(tmp_path)
    invalid_label_rule = {
        "driver_state": "warning", "confidence_threshold": 0.7,
        "minimum_duration_seconds": 0.0, "clear_after_seconds": 1.0,
        "cooldown_seconds": 0.0, "param": "health", "subparam": "distraction",
        "detail": "distraction", "severity": 2,
    }

    with pytest.raises(ValueError, match="supported model class"):
        make_event_processor(repository, {"unapproved-class": invalid_label_rule})