from __future__ import annotations

import sqlite3
from pathlib import Path

from app.storage.database import Database
from app.storage.repository import Repository


def storage(tmp_path):
    database = Database(tmp_path / "edge.db", Path(__file__).parents[1] / "app/storage/schema.sql")
    database.initialize()
    repository = Repository(database)
    trip, _ = repository.start_trip("pipeline-trip", "driver", "device", "simulator")
    return database, repository, trip["trip_uuid"]


def test_schema_upgrade_adds_event_class_without_losing_be1_data(tmp_path):
    database = Database(tmp_path / "edge.db", Path(__file__).parents[1] / "app/storage/schema.sql")
    with sqlite3.connect(database.path) as connection:
        connection.execute("CREATE TABLE schema_meta(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
        connection.execute("INSERT INTO schema_meta VALUES(1, '2026-01-01T00:00:00Z')")
        connection.execute("""CREATE TABLE events(
            event_id TEXT PRIMARY KEY, trip_uuid TEXT NOT NULL, ts TEXT NOT NULL, end_time TEXT,
            param TEXT NOT NULL, subparam TEXT NOT NULL, detail TEXT, severity INTEGER NOT NULL,
            duration_seconds REAL NOT NULL, confidence REAL, lat REAL, lon REAL, model_name TEXT,
            model_version TEXT, source TEXT NOT NULL, truncated INTEGER NOT NULL DEFAULT 0, acked_at TEXT
        )""")
        connection.execute(
            """INSERT INTO events(event_id,trip_uuid,ts,param,subparam,severity,duration_seconds,source)
               VALUES('legacy-event','legacy-trip','2026-01-01T00:00:00Z','health','fatigue',2,1,'edge-dms')"""
        )
    database.initialize()
    repository = Repository(database)
    repository.insert_ai_log("log-stable", "2026-01-01T00:00:00Z", "INFO", "model initialized")
    repository.insert_ai_log("log-stable", "2026-01-01T00:00:00Z", "INFO", "model initialized")

    with database.connection() as connection:
        version = connection.execute("SELECT MAX(version) FROM schema_meta").fetchone()[0]
        log_count = connection.execute("SELECT COUNT(*) FROM ai_logs").fetchone()[0]
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(events)")}

    assert version >= 2
    assert log_count == 1
    assert "class_name" in columns
    with database.connection() as connection:
        legacy = connection.execute("SELECT class_name FROM events WHERE event_id='legacy-event'").fetchone()
    assert legacy["class_name"] is None


def test_video_metadata_finalizes_and_remains_available_after_database_reopen(tmp_path):
    database, repository, trip_uuid = storage(tmp_path)
    video_path = tmp_path / "videos" / "segment.mp4"
    video_path.parent.mkdir()
    video_path.write_bytes(b"test mp4 bytes")
    repository.create_video_segment(
        "segment-stable", trip_uuid, "2026-01-01T00:00:00Z", str(video_path), "replay",
    )
    repository.finalize_video_segment(
        "segment-stable", "2026-01-01T00:00:05Z", str(video_path), video_path.stat().st_size, "sha256-test",
    )

    reopened = Repository(Database(database.path, database.schema_path))
    result = reopened.list_videos(trip_uuid)["segments"][0]
    row = reopened.get_video("segment-stable")
    assert result["availability"] == "available"
    assert result["playback_url"] == "/api/videos/segment-stable"
    assert row["sha256"] == "sha256-test"
    assert row["recording_state"] == "finalized"
    assert row["source"] == "replay"


def test_interrupted_finalization_replay_resumes_with_the_same_request_id(tmp_path):
    _database, repository, trip_uuid = storage(tmp_path)
    begun = repository.begin_trip_finalization("end-stable", trip_uuid, 4.0)
    assert begun["status"] == "finalizing"
    repository.recover_active_trips()

    replay = repository.begin_trip_finalization("end-stable", trip_uuid)
    assert replay["status"] == "finalizing"
    completed = repository.complete_trip_finalization(trip_uuid)
    assert completed["status"] == "completed"
    assert completed["duration_seconds"] == 4.0


def test_ai_log_retention_keeps_the_newest_configured_rows(tmp_path):
    database = Database(tmp_path / "edge.db", Path(__file__).parents[1] / "app/storage/schema.sql")
    database.initialize()
    repository = Repository(database, ai_log_max_rows=2)
    for index in range(3):
        repository.insert_ai_log(
            f"log-{index}", f"2026-01-01T00:00:0{index}Z", "INFO", f"message {index}",
        )

    logs = repository.list_ai_logs(10, None)["items"]
    assert [row["log_id"] for row in logs] == ["log-2", "log-1"]
