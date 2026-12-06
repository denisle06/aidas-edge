from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Header, HTTPException, Request


def _canonical(value: dict) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


class FakeObjectStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.put_chunks: list[int] = []
        self.put_headers: list[dict[str, str]] = []


def make_receiver(
    db_path: Path,
    object_store: FakeObjectStore,
    api_key: str = "receiver-fixture-key",
    device_id: str = "edge-test",
    allowed_drivers: set[str] | None = None,
) -> FastAPI:
    app = FastAPI()
    app.state.object_store = object_store
    allowed_drivers = allowed_drivers or {"driver-one", "driver-two", "driver-retry", "driver-offline"}

    def connect():
        connection = sqlite3.connect(db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS trips(
              trip_uuid TEXT PRIMARY KEY, device_id TEXT NOT NULL, revision INTEGER NOT NULL,
              payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gps_samples(
              sample_id TEXT PRIMARY KEY, trip_uuid TEXT NOT NULL REFERENCES trips(trip_uuid), payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events(
              event_id TEXT PRIMARY KEY, trip_uuid TEXT NOT NULL REFERENCES trips(trip_uuid), payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS video_segments(
              segment_id TEXT PRIMARY KEY, device_id TEXT NOT NULL, trip_uuid TEXT NOT NULL REFERENCES trips(trip_uuid),
              object_key TEXT NOT NULL, payload TEXT NOT NULL, state TEXT NOT NULL
            );
            """
        )
        return connection

    async def authorize(x_api_key: str | None, requested_device_id: str | None = None):
        if x_api_key != api_key:
            raise HTTPException(status_code=401, detail="unauthorized")
        if requested_device_id is not None and requested_device_id != device_id:
            raise HTTPException(status_code=403, detail="device is not authorized")

    def valid_utc(value) -> bool:
        if not isinstance(value, str) or not value.endswith("Z"):
            return False
        try:
            datetime.fromisoformat(value[:-1] + "+00:00")
            return True
        except ValueError:
            return False

    def is_number(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def finite(value) -> bool:
        return value is None or is_number(value)

    @app.post("/acquisition/ingest/batch")
    async def ingest(body: dict, request: Request, x_api_key: str | None = Header(default=None)):
        requested_device_id = body.get("device_id")
        await authorize(x_api_key, requested_device_id)
        if not body.get("batch_id") or not body.get("chunk_id") or requested_device_id != device_id:
            raise HTTPException(422, "missing batch identity")
        if int(request.headers.get("content-length", "0")) > 1_048_576:
            raise HTTPException(413, "chunk is too large")
        trips, gps, events = (body.get(name) for name in ("trips", "gps_samples", "events"))
        if not all(isinstance(rows, list) for rows in (trips, gps, events)) or sum(map(len, (trips, gps, events))) > 500:
            raise HTTPException(413, "invalid chunk size")
        connection = connect()
        inserted_count = 0
        duplicate_count = 0
        try:
            connection.execute("BEGIN IMMEDIATE")
            for trip in trips:
                if (
                    not trip.get("source") or trip.get("origin") not in {"live", "seeded_history"}
                    or trip.get("short_id") not in allowed_drivers or int(trip.get("revision", 0)) < 1
                    or trip.get("status") not in {"active", "finalizing", "interrupted", "completed"}
                    or not valid_utc(trip.get("start_time"))
                    or trip.get("end_time") is not None and not valid_utc(trip.get("end_time"))
                    or not is_number(trip.get("duration_seconds")) or trip["duration_seconds"] < 0
                    or not is_number(trip.get("distance_km")) or trip["distance_km"] < 0
                ):
                    raise HTTPException(422, "invalid trip")
                prior = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip["trip_uuid"],)).fetchone()
                payload = _canonical(trip)
                if prior and prior["device_id"] != device_id:
                    raise HTTPException(409, "trip belongs to another device")
                if prior and trip["revision"] == prior["revision"] and payload != prior["payload"]:
                    raise HTTPException(409, "same trip revision has different content")
                if not prior:
                    connection.execute("INSERT INTO trips VALUES(?,?,?,?)", (trip["trip_uuid"], device_id, trip["revision"], payload))
                    inserted_count += 1
                elif trip["revision"] > prior["revision"]:
                    connection.execute("UPDATE trips SET revision=?,payload=? WHERE trip_uuid=?", (trip["revision"], payload, trip["trip_uuid"]))
                    inserted_count += 1
                else:
                    duplicate_count += 1
            for table, key in (("gps_samples", "sample_id"), ("events", "event_id")):
                rows = gps if table == "gps_samples" else events
                for record in rows:
                    trip_uuid = record.get("trip_uuid")
                    trip = connection.execute("SELECT device_id FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
                    if not trip or trip["device_id"] != device_id or not record.get("source"):
                        raise HTTPException(409, "record trip ownership or source invalid")
                    if table == "gps_samples":
                        if (
                            not valid_utc(record.get("ts")) or not is_number(record.get("lat"))
                            or not is_number(record.get("lon")) or not -90 <= record.get("lat", 999) <= 90
                            or not -180 <= record.get("lon", 999) <= 180
                            or not finite(record.get("speed")) or record.get("speed") is not None and record["speed"] < 0
                            or not finite(record.get("heading")) or record.get("heading") is not None and not 0 <= record["heading"] < 360
                        ):
                            raise HTTPException(422, "invalid GPS sample")
                    else:
                        trip_payload = json.loads(connection.execute("SELECT payload FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()[0])
                        if (
                            record.get("short_id") != trip_payload["short_id"] or not valid_utc(record.get("ts"))
                            or record.get("end_time") is not None and not valid_utc(record.get("end_time"))
                            or record.get("level") not in {1, 2, 3} or not is_number(record.get("duration"))
                            or record["duration"] < 0 or not finite(record.get("confidence"))
                        ):
                            raise HTTPException(422, "invalid event")
                    payload = _canonical(record)
                    prior = connection.execute(f"SELECT payload FROM {table} WHERE {key}=?", (record[key],)).fetchone()
                    if prior and prior["payload"] != payload:
                        raise HTTPException(409, "record ID has different content")
                    if not prior:
                        connection.execute(f"INSERT INTO {table} VALUES(?,?,?)", (record[key], trip_uuid, payload))
                        inserted_count += 1
                    else:
                        duplicate_count += 1
            connection.commit()
            return {
                "batch_id": body["batch_id"], "chunk_id": body["chunk_id"],
                "acknowledged": {
                    "trips": [{"trip_uuid": row["trip_uuid"], "revision": row["revision"]} for row in trips],
                    "gps_sample_ids": [row["sample_id"] for row in gps],
                    "event_ids": [row["event_id"] for row in events],
                },
                "inserted_count": inserted_count, "duplicate_count": duplicate_count,
            }
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @app.post("/acquisition/videos/prepare")
    async def prepare(body: dict, x_api_key: str | None = Header(default=None)):
        await authorize(x_api_key)
        required = {"segment_id", "trip_uuid", "start_time", "end_time", "size_bytes", "sha256", "mime_type", "source"}
        if not required <= body.keys():
            raise HTTPException(422, "video metadata incomplete")
        if (
            not valid_utc(body.get("start_time")) or not valid_utc(body.get("end_time"))
            or not is_number(body.get("size_bytes")) or body["size_bytes"] < 0
            or not isinstance(body.get("sha256"), str) or len(body["sha256"]) != 64
            or body.get("mime_type") != "video/mp4" or body.get("source") not in {"camera", "replay", "simulator"}
        ):
            raise HTTPException(422, "video metadata invalid")
        connection = connect()
        try:
            trip = connection.execute("SELECT device_id FROM trips WHERE trip_uuid=?", (body["trip_uuid"],)).fetchone()
            if not trip:
                raise HTTPException(409, "unknown trip")
            object_key = f"devices/{trip['device_id']}/trips/{body['trip_uuid']}/{body['segment_id']}.mp4"
            payload = _canonical(body)
            existing = connection.execute("SELECT * FROM video_segments WHERE segment_id=?", (body["segment_id"],)).fetchone()
            if existing and (existing["payload"] != payload or existing["device_id"] != trip["device_id"]):
                raise HTTPException(409, "video ID has different metadata")
            if existing and existing["state"] == "complete":
                return {"segment_id": body["segment_id"], "object_key": object_key, "already_complete": True}
            if not existing:
                connection.execute(
                    "INSERT INTO video_segments VALUES(?,?,?,?,?,'prepared')",
                    (body["segment_id"], trip["device_id"], body["trip_uuid"], object_key, payload),
                )
                connection.commit()
        finally:
            connection.close()
        return {
            "segment_id": body["segment_id"], "object_key": object_key,
            "upload_url": f"http://receiver.test/object/{quote(object_key, safe='/')}",
            "expires_at": "2099-01-01T00:00:00Z", "required_headers": {"Content-Type": body["mime_type"]},
        }

    @app.put("/object/{object_key:path}")
    async def put_object(object_key: str, request: Request):
        connection = connect()
        try:
            prepared = connection.execute(
                "SELECT 1 FROM video_segments WHERE object_key=? AND state='prepared'", (object_key,),
            ).fetchone()
        finally:
            connection.close()
        if not prepared:
            raise HTTPException(403, "object key was not prepared")
        chunks = []
        async for chunk in request.stream():
            if chunk:
                chunks.append(chunk)
        data = b"".join(chunks)
        app.state.object_store.objects[object_key] = data
        app.state.object_store.put_chunks.append(len(chunks))
        app.state.object_store.put_headers.append(dict(request.headers))
        return {"stored": True}

    @app.post("/acquisition/videos/complete")
    async def complete(body: dict, x_api_key: str | None = Header(default=None)):
        await authorize(x_api_key)
        connection = connect()
        try:
            row = connection.execute("SELECT * FROM video_segments WHERE segment_id=?", (body.get("segment_id"),)).fetchone()
            if not row or row["device_id"] != device_id:
                raise HTTPException(404, "video was not prepared")
            metadata = json.loads(row["payload"])
            data = object_store.objects.get(row["object_key"])
            if data is None or len(data) != metadata["size_bytes"] or hashlib.sha256(data).hexdigest() != metadata["sha256"]:
                raise HTTPException(409, "stored object does not match expected metadata")
            connection.execute("UPDATE video_segments SET state='complete' WHERE segment_id=?", (body["segment_id"],))
            connection.commit()
            return {"segment_id": body["segment_id"], "object_key": row["object_key"], "acknowledged": True}
        finally:
            connection.close()

    return app
