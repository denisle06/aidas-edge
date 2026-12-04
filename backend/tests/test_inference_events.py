from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from app.services.camera import Frame
from app.services.events import EventProcessor
from app.services.inference import Detection, InferenceEngine, InferenceResult
from app.storage.database import Database
from app.storage.repository import Repository


class FixtureDetector:
    names = {0: "eyes_closed"}

    def predict(self, _pixels):
        return [{"class_id": 0, "class_name": "eyes_closed", "confidence": 0.91, "bbox": [1, 2, 8, 9]}]


def inference_settings(model_path):
    return SimpleNamespace(
        model_path=model_path, ai_device="cpu", model_version="fixture-model",
        ai_model_version="fixture-model",
        camera_width=16, camera_height=12, model_class_map={}, ai_stale_timeout_seconds=2,
    )


def test_inference_adapter_returns_timestamped_real_model_interface_output(tmp_path):
    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"fixture placeholder; loader is injected")
    engine = InferenceEngine(inference_settings(weights), model_loader=lambda _path, _device: FixtureDetector())
    assert engine.initialize()["status"] == "available"
    captured_at = datetime.now(timezone.utc)
    result = engine.process(Frame(7, captured_at, 4.2, object(), b"jpeg"))

    assert result.frame_sequence == 7
    assert result.timestamp == captured_at
    assert result.detections == [Detection(0, "eyes_closed", 0.91, [1.0, 2.0, 8.0, 9.0])]
    assert result.latency_ms >= 0
    assert engine.status()["device"] == "cpu"


def test_missing_model_never_invokes_detector_or_returns_fixture_detections(tmp_path):
    loader_calls = []
    engine = InferenceEngine(
        inference_settings(tmp_path / "missing.pt"),
        model_loader=lambda *args: (loader_calls.append(args) or FixtureDetector()),
    )

    assert engine.initialize()["status"] == "unavailable"
    assert engine.status()["unavailable_reason"] == "model_weights_missing"
    assert engine.process(Frame(1, datetime.now(timezone.utc), 1, object(), None)) is None
    assert loader_calls == []


def test_model_class_map_must_match_loaded_weights(tmp_path):
    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"fixture weights path")
    settings = inference_settings(weights)
    settings.model_class_map = {"unapproved-class": {"driver_state": "attentive"}}
    engine = InferenceEngine(settings, model_loader=lambda _path, _device: FixtureDetector())

    assert engine.initialize()["unavailable_reason"] == "class_map_invalid"


def test_configured_cuda_without_runtime_is_reported_unavailable(monkeypatch, tmp_path):
    import sys

    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"fixture weights path")
    settings = inference_settings(weights)
    settings.ai_device = "cuda"
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    engine = InferenceEngine(settings, model_loader=lambda _path, _device: FixtureDetector())

    assert engine.initialize()["unavailable_reason"] == "cuda_device_unavailable"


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
    detection = Detection(13, "unknown_model_class", 0.99, [0, 0, 1, 1])
    processor = make_event_processor(repository)
    processor.process(result(start, [detection]), trip_uuid)

    assert processor.snapshot(start)["driver_status"] == "unknown"
    assert repository.list_events(trip_uuid, 50, None)["items"] == []

    mapped = make_event_processor(repository, {"eyes_closed": {
        "driver_state": "dangerous", "confidence_threshold": 0.95,
        "minimum_duration_seconds": 0.0, "clear_after_seconds": 1.0,
        "cooldown_seconds": 1.0, "param": "health", "subparam": "fatigue",
        "detail": "eyes_closed", "severity": 3,
    }})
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
    processor = make_event_processor(repository, {"attentive_face": {
        "driver_state": "attentive", "confidence_threshold": 0.7,
        "minimum_duration_seconds": 0.0, "clear_after_seconds": 5.0,
        "cooldown_seconds": 0.0,
    }})
    start = datetime.now(timezone.utc)
    processor.process(result(start, [Detection(0, "attentive_face", 0.95, [0, 0, 1, 1])]), trip_uuid)
    assert processor.snapshot(start)["driver_status"] == "attentive"

    processor.process(result(start + timedelta(milliseconds=100), [], 2), trip_uuid)
    assert processor.snapshot(start + timedelta(milliseconds=100))["driver_status"] == "unknown"
