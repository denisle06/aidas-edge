from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.services.telemetry.scenarios import SCENARIOS, ScenarioEvents, RATE_RANGES
from app.services.telemetry.source import TelemetryObservation, utc_iso
from app.storage.database import Database
from app.storage.repository import Repository


def context(tmp_path):
    db = Database(tmp_path / "edge.db", Path(__file__).parents[1] / "app/storage/schema.sql")
    db.initialize()
    repo = Repository(db)
    trip, _ = repo.start_trip("scenario-start", "D001", "edge-001", "simulator")
    return repo, trip["trip_uuid"]


def test_all_metrics_have_bounded_rates_and_are_included_in_sync_manifest(tmp_path):
    repo, trip_id = context(tmp_path)
    published = []
    generator = ScenarioEvents(repo, lambda kind, data: published.append((kind, data)))
    start = datetime.now(timezone.utc)
    for offset in range(1,501):
        with repo.database.transaction() as conn:
            conn.execute('UPDATE trips SET distance_km=? WHERE trip_uuid=?',(offset,trip_id))
        at = start + timedelta(seconds=offset)
        observation = TelemetryObservation(at, offset, 21, 105, 40, 90, "simulator")
        generator.process(trip_id, offset, observation)
    with repo.database.connection() as conn:
        events = [dict(row) for row in conn.execute('SELECT * FROM events')]
        counts = {row['subparam']:row['n'] for row in conn.execute('SELECT subparam,COUNT(*) AS n FROM events GROUP BY subparam')}
    assert set(counts)=={row[2] for row in SCENARIOS}
    for name,bounds in RATE_RANGES.items():
        rate=counts[name]*100/500
        assert bounds[0]-.2<=rate<=bounds[1]
    assert all(row['source']=='simulator' for row in events)
    assert len(published) == len(events)
    repo.create_sync_batch("scenario-batch", utc_iso(start + timedelta(seconds=51)))
    import json
    items = repo.sync_items_for_type("scenario-batch", "event")
    payloads = [json.loads(item["payload_snapshot"]) for item in items]
    assert len(payloads) == len(events)
    assert all(item["short_id"] == "D001" and item["model_name"] is None for item in payloads)
    assert all(item["level"] in (1, 2, 3) for item in payloads)


def test_short_drive_populates_server_metrics_and_local_demo_alert(tmp_path, route_file):
    from app.services.telemetry.simulator import Route, SimulatorSession
    from app.services.trip_metrics import trip_metrics

    repo, trip_id = context(tmp_path)
    generator = ScenarioEvents(repo, lambda *_: None)
    simulator = SimulatorSession(Route.load(route_file), 60)
    start = datetime.now(timezone.utc)
    for second in range(47):
        now = start + timedelta(seconds=second)
        observation = replace(simulator.observation(second, int(second > 0)), ts=now)
        repo.record_sample(str(second), trip_id, observation, second, 3)
        generator.process(trip_id, second, observation)
        generator.process(trip_id, second, observation)
        risk = generator.fatigue_snapshot(trip_id, now)
        if second == 44:
            assert risk['fatigue_risk_score'] == 36
    assert risk['fatigue_risk_score'] == 48 and risk['fatigue_risk_level'] == 'high'
    assert generator.fatigue_snapshot('different-trip', now)['fatigue_risk_score'] is None
    metrics = trip_metrics(repo, trip_id)
    assert 0 < metrics['trip_distance'] < 0.5
    assert metrics['event_counts'] == dict.fromkeys(RATE_RANGES, 1)
    assert metrics['safety_score'] == 0
    with repo.database.connection() as conn:
        assert conn.execute('SELECT COUNT(*) FROM driver_monitor_state').fetchone()[0] == 0
    generator.process(trip_id, 47, observation, include_health=False)
    assert generator.fatigue_snapshot(trip_id, now)['fatigue_risk_score'] is None


def test_real_camera_or_missing_speed_does_not_generate_scenarios(tmp_path):
    repo, trip_id = context(tmp_path)
    generator = ScenarioEvents(repo, lambda *_: None)
    for source, speed in (("gps", 40), ("camera", 40), ("simulator", None)):
        generator.process(trip_id, 5, TelemetryObservation(datetime.now(timezone.utc), 5, 21, 105, speed, 90, source))
    assert repo.list_events(trip_id, 100, None)["items"] == []


def test_synthetic_camera_records_actual_decodable_mp4(tmp_path):
    import time
    from types import SimpleNamespace
    import cv2
    from app.services.camera import CameraManager
    from app.services.recorder import VideoRecorder

    repo, trip_id = context(tmp_path)
    settings = SimpleNamespace(
        data_dir=tmp_path, camera_source="simulator", camera_width=320,
        camera_height=240, camera_fps=10, camera_reconnect_seconds=1,
        camera_recording_queue_size=8, recording_segment_seconds=15,
        recording_bitrate_bps=100_000, recording_disk_reserve_bytes=0,
    )
    camera = CameraManager(settings)
    recorder = VideoRecorder(settings, camera, repo)
    try:
        camera.start()
        assert camera.wait_for_frame(timeout=3)
        recorder.start_trip(trip_id)
        time.sleep(0.8)
        recorder.stop_trip(trip_id, datetime.now(timezone.utc))
        deadline = time.monotonic() + 10
        while recorder.worker_alive and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not recorder.worker_alive
        segments = repo.list_videos(trip_id)["segments"]
        assert len(segments) == 1
        video = repo.get_video(segments[0]["segment_id"])
        assert video["source"] == "simulator" and video["recording_state"] == "finalized"
        assert video["size_bytes"] > 0 and len(video["sha256"]) == 64
        capture = cv2.VideoCapture(video["file_path"])
        try:
            ok, frame = capture.read()
            assert ok and frame.shape == (240, 320, 3)
        finally:
            capture.release()
    finally:
        recorder.stop()
        camera.stop()
