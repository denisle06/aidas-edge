from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.runtime_lock import RuntimeLock
from app.services.telemetry.source import TelemetryObservation
from app.services.trips import TripManager
from app.storage.database import Database
from app.storage.repository import ConflictError, Repository


SCHEMA = Path(__file__).parents[1] / "app" / "storage" / "schema.sql"


def test_sqlite_initializes_and_persists_trip(tmp_path):
    path = tmp_path / "edge.db"
    database = Database(path, SCHEMA)
    database.initialize()
    trip, _ = Repository(database).start_trip("start-1", "D001", "edge-001", "simulator")

    reopened = Database(path, SCHEMA)
    assert Repository(reopened).get_trip(trip["trip_uuid"])["status"] == "active"
    with reopened.connection() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_runtime_lock_rejects_second_owner_and_releases(tmp_path):
    first, second = RuntimeLock(tmp_path), RuntimeLock(tmp_path)
    first.acquire()
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            second.acquire()
    finally:
        first.release()
    second.acquire()
    second.release()


def test_trip_start_end_and_request_replays_are_idempotent(tmp_path):
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    manager = TripManager(Repository(database))

    started = manager.start("start-1", "D001", "edge-001", "simulator")
    replayed_start = manager.start("start-1", "D001", "edge-001", "simulator")
    assert replayed_start["trip_uuid"] == started["trip_uuid"]
    with pytest.raises(ConflictError):
        manager.start("start-2", "D001", "edge-001", "simulator")

    ended = manager.end("end-1", started["trip_uuid"])
    replayed_end = manager.end("end-1", started["trip_uuid"])
    assert ended["status"] == "completed"
    assert replayed_end["trip_uuid"] == ended["trip_uuid"]
    assert replayed_end["end_time"] == ended["end_time"]


def test_active_trip_recovers_as_interrupted_without_losing_duration(tmp_path):
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip, _ = repository.start_trip("start-1", "D001", "edge-001", "simulator")
    at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    observation = TelemetryObservation(at, 10.0, 21.0, 105.8, 0.0, 90.0, "simulator")
    assert repository.record_sample("sample-1", trip["trip_uuid"], observation, 12.5, 3.0)

    Repository(Database(tmp_path / "edge.db", SCHEMA)).recover_active_trips()
    recovered = Repository(database).current_trip()
    assert recovered["status"] == "interrupted"
    assert recovered["duration_seconds"] == 12.5
    with pytest.raises(ConflictError):
        TripManager(repository).start("start-2", "D001", "edge-001", "simulator")


def test_sample_distance_and_acceleration_use_haversine_and_speed_delta(tmp_path):
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip, _ = repository.start_trip("start-1", "D001", "edge-001", "simulator")
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    first = TelemetryObservation(t0, 1.0, 0.0, 0.0, 0.0, 90.0, "simulator")
    second = TelemetryObservation(t0 + timedelta(seconds=1), 2.0, 0.0, 0.001, 3.6, 90.0, "simulator")
    repository.record_sample("sample-1", trip["trip_uuid"], first, 0.0, 3.0)
    repository.record_sample("sample-2", trip["trip_uuid"], second, 1.0, 3.0)

    summary = repository.get_trip(trip["trip_uuid"])
    latest = repository.latest_sample(trip["trip_uuid"])
    assert summary["distance_km"] == pytest.approx(0.1111949, rel=1e-5)
    assert latest["accel_g"] == pytest.approx(1 / 9.80665, rel=1e-6)
