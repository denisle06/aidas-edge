from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.services.sync import SyncManager
from app.services.telemetry.source import TelemetryObservation, utc_iso
from app.storage.database import Database
from app.storage.repository import Repository
from platform_receiver import FakeObjectStore, make_receiver


SCHEMA = Path(__file__).parents[1] / "app" / "storage" / "schema.sql"


def manager_settings(platform_url: str | None):
    return SimpleNamespace(
        platform_base_url=platform_url, api_key_env="AIDAS_TEST_DEVICE_KEY", device_id="edge-test",
        sync_interval_seconds=1800, sync_chunk_rows=1, sync_chunk_bytes=1_048_576, sync_poll_seconds=0.05,
    )


def add_trip(repository: Repository, name: str, source: str = "simulator") -> str:
    trip, _ = repository.start_trip(f"start-{name}", f"driver-{name}", "edge-test", source)
    at = datetime.now(timezone.utc)
    observation = TelemetryObservation(at, 1.0, 21.0, 105.8, 20.0, 90.0, source)
    assert repository.record_sample(f"sample-{name}", trip["trip_uuid"], observation, 1.0, 3.0)
    repository.end_trip(f"end-{name}", trip["trip_uuid"], 1.0)
    return trip["trip_uuid"]


def add_event(repository: Repository, trip_uuid: str, event_id: str, source: str) -> None:
    timestamp = utc_iso(datetime.now(timezone.utc))
    repository.insert_event({
        "event_id": event_id, "trip_uuid": trip_uuid, "ts": timestamp, "end_time": timestamp,
        "param": "health", "subparam": "fatigue", "detail": "eyes_closed", "severity": 2,
        "duration_seconds": 1.0, "confidence": None, "lat": None, "lon": None,
        "model_name": None, "model_version": None, "source": source, "truncated": False,
    })


@pytest.mark.anyio
async def test_cross_trip_manifest_acks_sources_and_streams_video_directly(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDAS_TEST_DEVICE_KEY", "receiver-fixture-key")
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip_one = add_trip(repository, "one", "simulator")
    trip_two = add_trip(repository, "two", "replay")
    add_event(repository, trip_two, "event-two", "replay")

    video = tmp_path / "replay-segment.mp4"
    video.write_bytes(bytes(range(256)) * 1024)
    repository.create_video_segment("video-two", trip_two, utc_iso(datetime.now(timezone.utc)), str(video), "replay")
    repository.finalize_video_segment(
        "video-two", utc_iso(datetime.now(timezone.utc)), str(video), video.stat().st_size,
        hashlib.sha256(video.read_bytes()).hexdigest(),
    )

    store = FakeObjectStore()
    receiver = make_receiver(tmp_path / "receiver.db", store)
    transport = ExpireFirstPutTransport(receiver)
    sync = SyncManager(manager_settings("http://receiver.test"), repository, transport)
    batch_id = await sync.run_due_once(force=True)

    assert batch_id
    batch = repository.sync_batch(batch_id)
    assert batch["status"] == "completed"
    assert batch["acknowledged_bytes"] == batch["total_bytes"]
    assert repository.sync_counts()[0] == 0
    assert sync.platform_reachable is True

    with sqlite3.connect(tmp_path / "receiver.db") as remote:
        trips = {row[0]: json.loads(row[1]) for row in remote.execute("SELECT trip_uuid,payload FROM trips")}
        samples = list(remote.execute("SELECT sample_id FROM gps_samples"))
        events = {row[0]: json.loads(row[1]) for row in remote.execute("SELECT event_id,payload FROM events")}
        videos = list(remote.execute("SELECT segment_id,state FROM video_segments"))
    assert set(trips) == {trip_one, trip_two}
    assert trips[trip_one]["source"] == "simulator"
    assert trips[trip_two]["source"] == "replay"
    assert len(samples) == 2
    assert events["event-two"]["source"] == "replay"
    assert events["event-two"]["model_name"] is None
    assert videos == [("video-two", "complete")]
    assert next(iter(store.objects.values())) == video.read_bytes()
    assert video.is_file()
    assert len(store.put_chunks) == 1 and store.put_chunks[0] > 1
    assert "x-api-key" not in store.put_headers[0]
    assert transport.put_count == 2


@pytest.mark.anyio
async def test_all_simulated_driving_events_reach_platform_for_correct_driver(monkeypatch, tmp_path):
    from app.services.telemetry.scenarios import ScenarioEvents, SCENARIOS

    monkeypatch.setenv("AIDAS_TEST_DEVICE_KEY", "receiver-fixture-key")
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip_id = add_trip(repository, "D001")
    with repository.database.transaction() as conn:
        conn.execute('UPDATE trips SET distance_km=500 WHERE trip_uuid=?',(trip_id,))
    generator = ScenarioEvents(repository, lambda *_: None)
    for offset, _param, _subparam in SCENARIOS:
        generator.process(trip_id, offset, TelemetryObservation(
            datetime.now(timezone.utc), offset, 21, 105, 40, 90, "simulator",
        ))
    footage = tmp_path / "simulator.mp4"
    footage.write_bytes(b"simulated-upload-bytes")
    timestamp = utc_iso(datetime.now(timezone.utc))
    repository.create_video_segment("video-simulated", trip_id, timestamp, str(footage), "simulator")
    repository.finalize_video_segment(
        "video-simulated", timestamp, str(footage), footage.stat().st_size,
        hashlib.sha256(footage.read_bytes()).hexdigest(),
    )
    store = FakeObjectStore()
    receiver = make_receiver(tmp_path / "receiver.db", store, allowed_drivers={"driver-D001"})
    sync = SyncManager(manager_settings("http://receiver.test"), repository, httpx.ASGITransport(app=receiver))
    batch_id = await sync.run_due_once(force=True)
    assert repository.sync_batch(batch_id)["status"] == "completed"
    with sqlite3.connect(tmp_path / "receiver.db") as remote:
        records = [json.loads(row[0]) for row in remote.execute("SELECT payload FROM events")]
    assert len(records) >= len(SCENARIOS)
    assert {item["subparam"] for item in records} == {item[2] for item in SCENARIOS}
    assert all(item["short_id"] == "driver-D001" and item["source"] == "simulator" for item in records)
    assert list(store.objects.values()) == [footage.read_bytes()]
    assert repository.sync_counts()[0] == 0


class TimeoutAfterCommitTransport(httpx.AsyncBaseTransport):
    def __init__(self, app):
        self.inner = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        self.failed = False
        self.chunk_ids: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        if request.url.path == "/acquisition/ingest/batch":
            body = json.loads(request.content)
            self.chunk_ids.append(body["chunk_id"])
            if not self.failed:
                self.failed = True
                await response.aread()
                await response.aclose()
                raise httpx.ReadTimeout("response lost after receiver commit", request=request)
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


class TimeoutAfterVideoCommitTransport(httpx.AsyncBaseTransport):
    def __init__(self, app):
        self.inner = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        self.failed = False
        self.put_count = 0
        self.complete_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "PUT":
            self.put_count += 1
        response = await self.inner.handle_async_request(request)
        if request.url.path == "/acquisition/videos/complete":
            self.complete_count += 1
            if not self.failed:
                self.failed = True
                await response.aread()
                await response.aclose()
                raise httpx.ReadTimeout("completion response lost after object verification", request=request)
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


class ExpireFirstPutTransport(httpx.AsyncBaseTransport):
    def __init__(self, app):
        self.inner = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        self.put_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "PUT":
            self.put_count += 1
            if self.put_count == 1:
                return httpx.Response(403, request=request)
        return await self.inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self.inner.aclose()


class PauseAfterPutTransport(httpx.AsyncBaseTransport):
    def __init__(self, app):
        self.inner = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        self.ready = asyncio.Event()
        self.release = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        if request.method == "PUT":
            self.ready.set()
            await self.release.wait()
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


@pytest.mark.anyio
async def test_timeout_after_remote_commit_replays_manifest_after_restart_without_duplicates(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDAS_TEST_DEVICE_KEY", "receiver-fixture-key")
    db_path = tmp_path / "edge.db"
    database = Database(db_path, SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip_uuid = add_trip(repository, "retry")
    store = FakeObjectStore()
    receiver = make_receiver(tmp_path / "receiver.db", store)
    lost_response = TimeoutAfterCommitTransport(receiver)
    settings = manager_settings("http://receiver.test")
    first = SyncManager(settings, repository, lost_response)

    batch_id = await first.run_due_once(force=True)
    assert batch_id
    assert repository.sync_batch(batch_id)["status"] == "retry_waiting"
    assert repository.sync_counts()[0] > 0

    restarted_repository = Repository(Database(db_path, SCHEMA))
    now = utc_iso(datetime.now(timezone.utc))
    restarted_repository.initialize_sync_schedule(now, now)
    second = SyncManager(settings, restarted_repository, lost_response)
    resumed_id = await second.run_due_once(force=True)

    assert resumed_id == batch_id
    assert restarted_repository.sync_batch(batch_id)["status"] == "completed"
    assert restarted_repository.sync_counts()[0] == 0
    assert lost_response.chunk_ids[0] == lost_response.chunk_ids[1]
    with sqlite3.connect(tmp_path / "receiver.db") as remote:
        assert remote.execute("SELECT COUNT(*) FROM trips").fetchone()[0] == 1
        assert remote.execute("SELECT COUNT(*) FROM gps_samples").fetchone()[0] == 1
        current = json.loads(remote.execute("SELECT payload FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()[0])
    assert current["trip_uuid"] == trip_uuid


@pytest.mark.anyio
async def test_receiver_auth_conflicts_and_chunk_rollback(tmp_path):
    receiver = make_receiver(tmp_path / "receiver.db", FakeObjectStore())
    transport = httpx.ASGITransport(app=receiver)
    trip = {
        "trip_uuid": "receiver-trip", "short_id": "driver-one", "revision": 1,
        "start_time": "2026-12-01T00:00:00Z", "end_time": "2026-12-01T00:01:00Z",
        "duration_seconds": 60, "distance_km": 0.2, "source": "simulator",
        "origin": "live", "status": "completed",
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://receiver.test") as client:
        body = {"batch_id": "batch-one", "chunk_id": "chunk-one", "device_id": "edge-test", "trips": [trip], "gps_samples": [], "events": []}
        assert (await client.post("/acquisition/ingest/batch", json=body)).status_code == 401
        headers = {"X-API-Key": "receiver-fixture-key"}
        assert (await client.post("/acquisition/ingest/batch", json={**body, "device_id": "other-device"}, headers=headers)).status_code == 403
        assert (await client.post("/acquisition/ingest/batch", json=body, headers=headers)).status_code == 200

        conflict = {**trip, "distance_km": 9.0}
        response = await client.post(
            "/acquisition/ingest/batch", json={**body, "chunk_id": "chunk-conflict", "trips": [conflict]}, headers=headers,
        )
        assert response.status_code == 409

        rollback = {**trip, "trip_uuid": "rolled-back-trip"}
        invalid_sample = {
            "sample_id": "unauthorized-sample", "trip_uuid": "missing-trip", "ts": "2026-12-01T00:00:01Z",
            "lat": 21.0, "lon": 105.8, "speed": 2.0, "heading": 90.0, "accel_g": None, "source": "simulator",
        }
        response = await client.post(
            "/acquisition/ingest/batch",
            json={**body, "chunk_id": "chunk-rollback", "trips": [rollback], "gps_samples": [invalid_sample]},
            headers=headers,
        )
        assert response.status_code == 409

    with sqlite3.connect(tmp_path / "receiver.db") as remote:
        assert remote.execute("SELECT COUNT(*) FROM trips").fetchone()[0] == 1
        assert remote.execute("SELECT COUNT(*) FROM gps_samples").fetchone()[0] == 0


@pytest.mark.anyio
async def test_video_put_then_lost_complete_response_recovers_without_reupload(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDAS_TEST_DEVICE_KEY", "receiver-fixture-key")
    db_path = tmp_path / "edge.db"
    database = Database(db_path, SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip_uuid = add_trip(repository, "retry")
    video = tmp_path / "replay-segment.mp4"
    content = b"replay-video-test" * 4096
    video.write_bytes(content)
    repository.create_video_segment("video-retry", trip_uuid, utc_iso(datetime.now(timezone.utc)), str(video), "replay")
    repository.finalize_video_segment(
        "video-retry", utc_iso(datetime.now(timezone.utc)), str(video), len(content), hashlib.sha256(content).hexdigest(),
    )
    store = FakeObjectStore()
    receiver = make_receiver(tmp_path / "receiver.db", store)
    transport = TimeoutAfterVideoCommitTransport(receiver)
    settings = manager_settings("http://receiver.test")
    first = SyncManager(settings, repository, transport)

    batch_id = await first.run_due_once(force=True)
    assert batch_id
    assert repository.sync_batch(batch_id)["status"] == "retry_waiting"
    assert transport.put_count == 1

    restarted_repository = Repository(Database(db_path, SCHEMA))
    now = utc_iso(datetime.now(timezone.utc))
    restarted_repository.initialize_sync_schedule(now, now)
    second = SyncManager(settings, restarted_repository, transport)
    assert await second.run_due_once(force=True) == batch_id

    assert restarted_repository.sync_batch(batch_id)["status"] == "completed"
    assert transport.put_count == 1
    assert transport.complete_count == 2
    assert store.objects and next(iter(store.objects.values())) == content
    assert video.is_file()


@pytest.mark.anyio
async def test_sync_status_reports_live_transfer_separately_from_durable_ack(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDAS_TEST_DEVICE_KEY", "receiver-fixture-key")
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip_uuid = add_trip(repository, "retry")
    video = tmp_path / "progress.mp4"
    content = b"progress-fixture" * 4096
    video.write_bytes(content)
    repository.create_video_segment("video-progress", trip_uuid, utc_iso(datetime.now(timezone.utc)), str(video), "replay")
    repository.finalize_video_segment(
        "video-progress", utc_iso(datetime.now(timezone.utc)), str(video), len(content), hashlib.sha256(content).hexdigest(),
    )
    receiver = make_receiver(tmp_path / "receiver.db", FakeObjectStore())
    transport = PauseAfterPutTransport(receiver)
    sync = SyncManager(manager_settings("http://receiver.test"), repository, transport)
    task = asyncio.create_task(sync.run_due_once(force=True))

    await asyncio.wait_for(transport.ready.wait(), timeout=3)
    status = sync.snapshot()
    assert status["status"] == "uploading"
    assert status["transferring_bytes"] == len(content)
    assert status["acknowledged_bytes"] < status["total_bytes"]
    assert status["upload_bps"] and status["upload_bps"] > 0
    transport.release.set()
    await task
    assert sync.snapshot()["status"] == "idle"


def test_unconfigured_sync_reports_pending_rows_without_creating_a_manifest(tmp_path):
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    repository = Repository(database)
    add_trip(repository, "offline")
    sync = SyncManager(manager_settings(None), repository)

    assert asyncio.run(sync.run_due_once(force=True)) is None
    status = sync.snapshot()
    assert status["status"] == "not_configured"
    assert status["pending_count"] == 2
    assert status["active_batch_id"] is None
    assert repository.sync_counts()[0] == 2


def test_sync_schema_upgrade_preserves_existing_trip_and_ack_state(tmp_path):
    db_path = tmp_path / "edge.db"
    database = Database(db_path, SCHEMA)
    database.initialize()
    repository = Repository(database)
    trip_uuid = add_trip(repository, "offline")
    with database.transaction() as connection:
        connection.execute("UPDATE trips SET acked_revision=1 WHERE trip_uuid=?", (trip_uuid,))

    Database(db_path, SCHEMA).initialize()
    with Database(db_path, SCHEMA).connection() as connection:
        trip = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
        version = connection.execute("SELECT MAX(version) FROM schema_meta").fetchone()[0]
        indexes = {row["name"] for row in connection.execute("PRAGMA index_list(sync_items)")}
    assert trip["source"] == "simulator"
    assert trip["acked_revision"] == 1
    assert version == 3
    assert "sync_items_manifest_idx" in indexes


@pytest.mark.anyio
async def test_scheduler_waits_for_30_minute_deadline_and_catches_up_due_backlog(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDAS_TEST_DEVICE_KEY", "receiver-fixture-key")
    database = Database(tmp_path / "edge.db", SCHEMA)
    database.initialize()
    repository = Repository(database)
    add_trip(repository, "offline")
    now = datetime.now(timezone.utc)
    repository.initialize_sync_schedule(utc_iso(now), utc_iso(now + timedelta(seconds=1800)))
    receiver = make_receiver(tmp_path / "receiver.db", FakeObjectStore())
    sync = SyncManager(
        manager_settings("http://receiver.test"), repository, httpx.ASGITransport(app=receiver),
    )

    assert await sync.run_due_once() is None
    assert repository.current_sync_batch() is None
    repository.set_next_sync_at(utc_iso(now - timedelta(seconds=1)))
    batch_id = await sync.run_due_once()

    assert batch_id
    assert repository.sync_batch(batch_id)["status"] == "completed"
    assert repository.sync_overview()["state"]["next_scheduled_at"] > utc_iso(now)
