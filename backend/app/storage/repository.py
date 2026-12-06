from __future__ import annotations

import base64
import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .database import Database
from ..services.telemetry import TelemetryObservation, validate_observation
from ..services.telemetry.simulator import haversine_m
from ..services.telemetry.source import parse_utc, utc_iso


class ConflictError(Exception):
    pass


def now_iso() -> str:
    return utc_iso(datetime.now(timezone.utc))


def encode_cursor(*values: str) -> str:
    raw = json.dumps(values, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str | None, field_count: int) -> tuple[str, ...] | None:
    if not cursor:
        return None
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        values = json.loads(raw)
    except (ValueError, json.JSONDecodeError) as error:
        raise ValueError("Invalid cursor") from error
    if not isinstance(values, list) or len(values) != field_count or not all(isinstance(v, str) for v in values):
        raise ValueError("Invalid cursor")
    return tuple(values)


class Repository:
    def __init__(self, database: Database, ai_log_max_rows: int = 5_000):
        self.database = database
        self.ai_log_max_rows = max(1, int(ai_log_max_rows))

    def recover_active_trips(self) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE trips SET status='interrupted', revision=revision+1, updated_at=? WHERE status IN ('active','finalizing')",
                (now_iso(),),
            )

    def open_video_segments(self) -> list[dict[str, Any]]:
        with self.database.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM video_segments WHERE recording_state IN ('recording','open')"
            ).fetchall()
        return [dict(row) for row in rows]

    def current_trip(self) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM trips WHERE status IN ('active','finalizing','interrupted') LIMIT 1"
            ).fetchone()
        return self._summary(row) if row else None

    def start_trip(self, request_id: str, driver_id: str, device_id: str, source: str) -> tuple[dict[str, Any], bool]:
        with self.database.transaction() as connection:
            existing = connection.execute("SELECT * FROM trips WHERE start_request_id=?", (request_id,)).fetchone()
            if existing:
                return self._summary(existing, connection), False
            open_trip = connection.execute(
                "SELECT trip_uuid FROM trips WHERE status IN ('active','finalizing','interrupted') LIMIT 1"
            ).fetchone()
            if open_trip:
                raise ConflictError("An active or interrupted trip must be closed before another can start")
            trip_uuid = str(uuid.uuid4())
            started = now_iso()
            connection.execute(
                """INSERT INTO trips(trip_uuid,driver_id,device_id,source,origin,start_time,duration_seconds,
                   distance_km,status,revision,updated_at,start_request_id) VALUES(?,?,?,?,? ,?,0,0,'active',1,?,?)""",
                (trip_uuid, driver_id, device_id, source, "live", started, started, request_id),
            )
            row = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
            return self._summary(row, connection), True

    def end_trip(self, request_id: str, trip_uuid: str, duration_seconds: float | None = None) -> dict[str, Any]:
        with self.database.transaction() as connection:
            replay = connection.execute("SELECT * FROM trips WHERE end_request_id=?", (request_id,)).fetchone()
            if replay:
                if replay["trip_uuid"] != trip_uuid:
                    raise ConflictError("End request ID was already used for another trip")
                return self._summary(replay, connection)
            current = connection.execute(
                "SELECT * FROM trips WHERE status IN ('active','finalizing','interrupted') LIMIT 1"
            ).fetchone()
            if current is None or current["trip_uuid"] != trip_uuid:
                raise ConflictError("The requested trip is not the current open trip")
            duration = current["duration_seconds"]
            if duration_seconds is not None:
                duration = max(duration, max(0.0, duration_seconds))
            ended = now_iso()
            connection.execute(
                """UPDATE trips SET status='completed', end_time=?, duration_seconds=?, revision=revision+1,
                   updated_at=?, end_request_id=? WHERE trip_uuid=?""",
                (ended, duration, ended, request_id, trip_uuid),
            )
            row = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
            return self._summary(row, connection)

    def begin_trip_finalization(
        self, request_id: str, trip_uuid: str, duration_seconds: float | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            replay = connection.execute("SELECT * FROM trips WHERE end_request_id=?", (request_id,)).fetchone()
            if replay:
                if replay["trip_uuid"] != trip_uuid:
                    raise ConflictError("End request ID was already used for another trip")
                if replay["status"] == "interrupted":
                    connection.execute(
                        "UPDATE trips SET status='finalizing',revision=revision+1,updated_at=? WHERE trip_uuid=?",
                        (now_iso(), trip_uuid),
                    )
                    replay = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
                return self._summary(replay, connection)
            current = connection.execute(
                "SELECT * FROM trips WHERE status IN ('active','finalizing','interrupted') LIMIT 1"
            ).fetchone()
            if current is None or current["trip_uuid"] != trip_uuid:
                raise ConflictError("The requested trip is not the current open trip")
            if current["status"] == "finalizing":
                raise ConflictError("The requested trip is already finalizing")
            duration = current["duration_seconds"]
            if duration_seconds is not None:
                duration = max(duration, max(0.0, duration_seconds))
            ended = now_iso()
            connection.execute(
                """UPDATE trips SET status='finalizing',end_time=?,duration_seconds=?,revision=revision+1,
                   updated_at=?,end_request_id=? WHERE trip_uuid=?""",
                (ended, duration, ended, request_id, trip_uuid),
            )
            row = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
            return self._summary(row, connection)

    def complete_trip_finalization(self, trip_uuid: str) -> dict[str, Any]:
        with self.database.transaction() as connection:
            row = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
            if row is None:
                raise ConflictError("Trip not found")
            if row["status"] == "finalizing":
                connection.execute(
                    """UPDATE trips SET status='completed',revision=revision+1,updated_at=?
                       WHERE trip_uuid=? AND status='finalizing'""",
                    (now_iso(), trip_uuid),
                )
                row = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
            return self._summary(row, connection)

    def interrupt_trip(self, trip_uuid: str, duration_seconds: float, interrupted_at: str | None = None) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """UPDATE trips SET status='interrupted',end_time=?,duration_seconds=MAX(duration_seconds,?),
                   revision=revision+1,updated_at=? WHERE trip_uuid=? AND status IN ('active','finalizing')""",
                (interrupted_at or now_iso(), max(0.0, duration_seconds), interrupted_at or now_iso(), trip_uuid),
            )

    def record_sample(
        self,
        sample_id: str,
        trip_uuid: str,
        observation: TelemetryObservation,
        duration_seconds: float,
        gap_timeout_seconds: float,
    ) -> bool:
        validate_observation(observation)
        timestamp = utc_iso(observation.ts)
        with self.database.transaction() as connection:
            trip = connection.execute("SELECT status FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
            if not trip or trip["status"] != "active":
                return False
            previous = connection.execute(
                "SELECT ts,lat,lon,speed_kmh FROM gps_samples WHERE trip_uuid=? ORDER BY ts DESC,sample_id DESC LIMIT 1",
                (trip_uuid,),
            ).fetchone()
            distance_km = 0.0
            accel_g = None
            if previous:
                elapsed = (parse_utc(timestamp) - parse_utc(previous["ts"])).total_seconds()
                if elapsed <= 0:
                    raise ValueError("Telemetry timestamps must increase within a trip")
                if elapsed <= gap_timeout_seconds:
                    distance_km = haversine_m(previous["lat"], previous["lon"], observation.lat, observation.lon) / 1000
                    if observation.speed_kmh is not None and previous["speed_kmh"] is not None:
                        accel_g = ((observation.speed_kmh - previous["speed_kmh"]) / 3.6) / elapsed / 9.80665
            connection.execute(
                """INSERT INTO gps_samples(sample_id,trip_uuid,ts,lat,lon,speed_kmh,heading,accel_g,source)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (sample_id, trip_uuid, timestamp, observation.lat, observation.lon,
                 observation.speed_kmh, observation.heading, accel_g, observation.source),
            )
            connection.execute(
                """UPDATE trips SET distance_km=distance_km+?, duration_seconds=MAX(duration_seconds,?),
                   revision=revision+1, updated_at=? WHERE trip_uuid=? AND status='active'""",
                (distance_km, max(0, duration_seconds), timestamp, trip_uuid),
            )
            return True

    def insert_seeded_trip(
        self,
        trip: dict[str, Any],
        samples: Iterable[dict[str, Any]],
        events: Iterable[dict[str, Any]],
    ) -> tuple[bool, int, int]:
        with self.database.transaction() as connection:
            existing = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip["trip_uuid"],)).fetchone()
            if existing:
                if existing["seed_signature"] != trip["seed_signature"]:
                    raise ConflictError(f"Seeded trip content differs for existing trip {trip['trip_uuid']}")
                sample_count = connection.execute(
                    "SELECT COUNT(*) AS n FROM gps_samples WHERE trip_uuid=?", (trip["trip_uuid"],)
                ).fetchone()["n"]
                event_count = connection.execute(
                    "SELECT COUNT(*) AS n FROM events WHERE trip_uuid=?", (trip["trip_uuid"],)
                ).fetchone()["n"]
                return False, sample_count, event_count
            connection.execute(
                """INSERT INTO trips(trip_uuid,driver_id,device_id,source,origin,start_time,end_time,duration_seconds,
                   distance_km,status,revision,updated_at,seed_signature) VALUES(?,?,?,?,?,?,?,?,?,'completed',1,?,?)""",
                (trip["trip_uuid"], trip["driver_id"], trip["device_id"], "simulator", "seeded_history",
                 trip["start_time"], trip["end_time"], trip["duration_seconds"], 0.0, trip["updated_at"], trip["seed_signature"]),
            )
            distance_m = 0.0
            previous = None
            sample_count = 0
            for sample in samples:
                if previous is not None:
                    elapsed = (parse_utc(sample["ts"]) - parse_utc(previous["ts"])).total_seconds()
                    if elapsed > 0:
                        distance_m += haversine_m(previous["lat"], previous["lon"], sample["lat"], sample["lon"])
                connection.execute(
                    """INSERT INTO gps_samples(sample_id,trip_uuid,ts,lat,lon,speed_kmh,heading,accel_g,source)
                       VALUES(?,?,?,?,?,?,?,?, 'simulator')""",
                    (sample["sample_id"], trip["trip_uuid"], sample["ts"], sample["lat"], sample["lon"],
                     sample["speed_kmh"], sample["heading"], sample["accel_g"]),
                )
                previous = sample
                sample_count += 1
            event_count = 0
            for event in events:
                connection.execute(
                    """INSERT INTO events(event_id,trip_uuid,ts,end_time,param,subparam,detail,severity,
                       duration_seconds,confidence,lat,lon,model_name,model_version,source,truncated)
                       VALUES(?,?,?,?,?,?,?,?,?,NULL,?,?,NULL,NULL,'simulator',0)""",
                    (event["event_id"], trip["trip_uuid"], event["ts"], event["end_time"], event["param"],
                     event["subparam"], event["detail"], event["severity"], event["duration_seconds"],
                     event["lat"], event["lon"]),
                )
                event_count += 1
            connection.execute("UPDATE trips SET distance_km=? WHERE trip_uuid=?", (distance_m / 1000, trip["trip_uuid"]))
            return True, sample_count, event_count

    def get_trip(self, trip_uuid: str) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone()
            return self._summary(row, connection) if row else None

    def latest_sample(self, trip_uuid: str) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM gps_samples WHERE trip_uuid=? ORDER BY ts DESC,sample_id DESC LIMIT 1", (trip_uuid,)
            ).fetchone()
        return dict(row) if row else None

    def list_trips(self, limit: int, cursor: str | None) -> dict[str, Any]:
        decoded = decode_cursor(cursor, 2)
        sql = "SELECT * FROM trips"
        params: list[Any] = []
        if decoded:
            sql += " WHERE start_time < ? OR (start_time=? AND trip_uuid < ?)"
            params.extend((decoded[0], decoded[0], decoded[1]))
        sql += " ORDER BY start_time DESC,trip_uuid DESC LIMIT ?"
        params.append(limit + 1)
        with self.database.connection() as connection:
            rows = connection.execute(sql, params).fetchall()
            page = rows[:limit]
            items = [self._summary(row, connection) for row in page]
        next_cursor = encode_cursor(page[-1]["start_time"], page[-1]["trip_uuid"]) if len(rows) > limit and page else None
        return {"items": items, "next_cursor": next_cursor}

    def list_route(self, trip_uuid: str, max_points: int = 1000) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            if not connection.execute("SELECT 1 FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone():
                return None
            rows = connection.execute(
                "SELECT ts,lat,lon FROM gps_samples WHERE trip_uuid=? ORDER BY ts,sample_id", (trip_uuid,)
            ).fetchall()
            events = connection.execute(
                "SELECT event_id,ts,lat,lon,subparam,severity FROM events WHERE trip_uuid=? AND lat IS NOT NULL AND lon IS NOT NULL ORDER BY ts,event_id",
                (trip_uuid,),
            ).fetchall()
        step = max(1, math.ceil(len(rows) / max_points))
        indices = set(range(0, len(rows), step))
        if rows:
            indices.add(len(rows) - 1)
        return {
            "points": [{"ts": row["ts"], "lat": row["lat"], "lon": row["lon"]} for index, row in enumerate(rows) if index in indices],
            "event_markers": [dict(event) for event in events],
            "truncated": step > 1,
        }

    def list_events(self, trip_uuid: str, limit: int, cursor: str | None) -> dict[str, Any] | None:
        decoded = decode_cursor(cursor, 2)
        with self.database.connection() as connection:
            if not connection.execute("SELECT 1 FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone():
                return None
            sql = "SELECT e.*,v.segment_id FROM events e LEFT JOIN video_segments v ON v.trip_uuid=e.trip_uuid AND e.ts BETWEEN v.start_time AND COALESCE(v.end_time,v.start_time) WHERE e.trip_uuid=?"
            params: list[Any] = [trip_uuid]
            if decoded:
                sql += " AND (e.ts < ? OR (e.ts=? AND e.event_id < ?))"
                params.extend((decoded[0], decoded[0], decoded[1]))
            sql += " ORDER BY e.ts DESC,e.event_id DESC LIMIT ?"
            params.append(limit + 1)
            rows = connection.execute(sql, params).fetchall()
        page = rows[:limit]
        items = [{
            "event_id": row["event_id"], "ts": row["ts"],
            "type": f"{row['param']}.{row['subparam']}", "detail": row["detail"],
            "severity": row["severity"], "duration_seconds": row["duration_seconds"],
            "segment_id": row["segment_id"], "source": row["source"],
        } for row in page]
        next_cursor = encode_cursor(page[-1]["ts"], page[-1]["event_id"]) if len(rows) > limit and page else None
        return {"items": items, "next_cursor": next_cursor}

    def list_videos(self, trip_uuid: str) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            if not connection.execute("SELECT 1 FROM trips WHERE trip_uuid=?", (trip_uuid,)).fetchone():
                return None
            rows = connection.execute(
                "SELECT * FROM video_segments WHERE trip_uuid=? ORDER BY start_time,segment_id", (trip_uuid,)
            ).fetchall()
        segments = []
        for row in rows:
            path_exists = row["file_path"] and Path(row["file_path"]).is_file()
            availability = "available" if row["recording_state"] == "finalized" and path_exists else "expired" if row["local_deleted_at"] else "unavailable"
            segments.append({
                "segment_id": row["segment_id"], "start_time": row["start_time"], "end_time": row["end_time"],
                "size_bytes": row["size_bytes"], "source": row["source"], "availability": availability,
                "playback_url": f"/api/videos/{row['segment_id']}" if availability == "available" else None,
            })
        return {"segments": segments}

    def get_video(self, segment_id: str) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM video_segments WHERE segment_id=?", (segment_id,)).fetchone()
        return dict(row) if row else None

    def create_video_segment(
        self,
        segment_id: str,
        trip_uuid: str,
        start_time: str,
        file_path: str,
        source: str,
    ) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO video_segments
                   (segment_id,trip_uuid,start_time,file_path,source,recording_state)
                   VALUES(?,?,?,?,?,'recording')""",
                (segment_id, trip_uuid, start_time, file_path, source),
            )

    def finalize_video_segment(
        self,
        segment_id: str,
        end_time: str,
        file_path: str,
        size_bytes: int,
        sha256: str,
    ) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """UPDATE video_segments SET end_time=?,file_path=?,size_bytes=?,sha256=?,
                   mime_type='video/mp4',recording_state='finalized' WHERE segment_id=?""",
                (end_time, file_path, size_bytes, sha256, segment_id),
            )

    def fail_video_segment(self, segment_id: str, end_time: str, file_path: str, size_bytes: int) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """UPDATE video_segments SET end_time=?,file_path=?,size_bytes=?,recording_state='corrupt'
                   WHERE segment_id=?""",
                (end_time, file_path, size_bytes, segment_id),
            )

    def mark_video_segment_corrupt(self, segment_id: str, end_time: str, file_path: str, size_bytes: int) -> None:
        self.fail_video_segment(segment_id, end_time, file_path, size_bytes)

    def insert_event(self, event: dict[str, Any]) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO events
                   (event_id,trip_uuid,ts,end_time,param,subparam,detail,severity,duration_seconds,
                    confidence,lat,lon,model_name,model_version,class_name,source,truncated)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    event["event_id"], event["trip_uuid"], event["ts"], event.get("end_time"),
                    event["param"], event["subparam"], event.get("detail"), event["severity"],
                    event["duration_seconds"], event.get("confidence"), event.get("lat"), event.get("lon"),
                    event.get("model_name"), event.get("model_version"), event.get("class_name"),
                    event["source"], int(bool(event.get("truncated", False))),
                ),
            )

    def insert_ai_log(
        self,
        log_id: str,
        ts: str,
        level: str,
        message: str,
        trip_uuid: str | None = None,
        event_id: str | None = None,
        source: str = "edge-dms",
    ) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO ai_logs(log_id,ts,level,message,trip_uuid,event_id,source)
                   VALUES(?,?,?,?,?,?,?)""",
                (log_id, ts, level, message, trip_uuid, event_id, source),
            )
            connection.execute(
                """DELETE FROM ai_logs WHERE log_id IN (
                     SELECT log_id FROM ai_logs ORDER BY ts DESC,log_id DESC LIMIT -1 OFFSET ?
                   )""",
                (self.ai_log_max_rows,),
            )

    def list_ai_logs(self, limit: int, cursor: str | None) -> dict[str, Any]:
        decoded = decode_cursor(cursor, 2)
        sql = "SELECT log_id,ts,level,message,trip_uuid,event_id,source FROM ai_logs"
        params: list[Any] = []
        if decoded:
            sql += " WHERE ts < ? OR (ts=? AND log_id < ?)"
            params.extend((decoded[0], decoded[0], decoded[1]))
        sql += " ORDER BY ts DESC,log_id DESC LIMIT ?"
        params.append(limit + 1)
        with self.database.connection() as connection:
            rows = connection.execute(sql, params).fetchall()
        page = rows[:limit]
        next_cursor = encode_cursor(page[-1]["ts"], page[-1]["log_id"]) if len(rows) > limit and page else None
        return {"items": [dict(row) for row in page], "next_cursor": next_cursor}

    def initialize_sync_schedule(self, now: str, next_attempt: str) -> dict[str, Any]:
        with self.database.transaction() as connection:
            state = connection.execute("SELECT * FROM sync_state WHERE singleton=1").fetchone()
            if state["next_scheduled_at"] is None:
                connection.execute("UPDATE sync_state SET next_scheduled_at=? WHERE singleton=1", (next_attempt,))
            connection.execute("UPDATE sync_items SET status='pending' WHERE status='uploading' AND record_type!='video'")
            connection.execute(
                "UPDATE sync_batches SET status='retry_waiting',next_attempt_at=? WHERE status IN ('uploading','failed')",
                (now,),
            )
            return dict(connection.execute("SELECT * FROM sync_state WHERE singleton=1").fetchone())

    def set_next_sync_at(self, timestamp: str) -> None:
        with self.database.transaction() as connection:
            connection.execute("UPDATE sync_state SET next_scheduled_at=? WHERE singleton=1", (timestamp,))

    def sync_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM sync_batches WHERE batch_id=?", (batch_id,)).fetchone()
        return dict(row) if row else None

    def current_sync_batch(self) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM sync_batches WHERE status!='completed' ORDER BY created_at,batch_id LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def create_sync_batch(self, batch_id: str, created_at: str) -> dict[str, Any] | None:
        """Snapshot all eligible records in one transaction; batch windows are display metadata only."""
        window_start: str | None = None
        window_end: str | None = None
        total_bytes = 0
        with self.database.transaction() as connection:
            prior = connection.execute(
                "SELECT * FROM sync_batches WHERE status!='completed' ORDER BY created_at,batch_id LIMIT 1"
            ).fetchone()
            if prior:
                return dict(prior)
            connection.execute(
                "INSERT INTO sync_batches(batch_id,window_start,window_end,created_at,status) VALUES(?,?,?,?, 'pending')",
                (batch_id, created_at, created_at, created_at),
            )

            def add_item(record_type: str, record_id: str, revision: int, payload: dict[str, Any], media_bytes: int = 0) -> None:
                nonlocal total_bytes
                snapshot = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False)
                size = len(snapshot.encode("utf-8")) + media_bytes
                connection.execute(
                    "INSERT INTO sync_items(item_id,batch_id,record_type,record_id,record_revision,payload_snapshot,size_bytes,status) VALUES(?,?,?,?,?,?,?,'pending')",
                    (str(uuid.uuid4()), batch_id, record_type, record_id, revision, snapshot, size),
                )
                total_bytes += size

            def include_time(*values: str | None) -> None:
                nonlocal window_start, window_end
                for value in values:
                    if value:
                        window_start = value if window_start is None else min(window_start, value)
                        window_end = value if window_end is None else max(window_end, value)

            for row in connection.execute("SELECT * FROM trips WHERE revision>acked_revision ORDER BY trip_uuid"):
                payload = {
                    "trip_uuid": row["trip_uuid"], "short_id": row["driver_id"], "revision": row["revision"],
                    "start_time": row["start_time"], "end_time": row["end_time"],
                    "duration_seconds": row["duration_seconds"], "distance_km": row["distance_km"],
                    "source": row["source"], "origin": row["origin"], "status": row["status"],
                }
                add_item("trip", row["trip_uuid"], row["revision"], payload)
                include_time(row["start_time"], row["end_time"])
            for row in connection.execute(
                "SELECT sample_id,trip_uuid,ts,lat,lon,speed_kmh,heading,accel_g,source FROM gps_samples WHERE acked_at IS NULL ORDER BY ts,sample_id"
            ):
                payload = {
                    "sample_id": row["sample_id"], "trip_uuid": row["trip_uuid"], "ts": row["ts"],
                    "lat": row["lat"], "lon": row["lon"], "speed": row["speed_kmh"],
                    "heading": row["heading"], "accel_g": row["accel_g"], "source": row["source"],
                }
                add_item("gps_sample", row["sample_id"], 0, payload)
                include_time(row["ts"])
            for row in connection.execute(
                "SELECT e.*,t.driver_id FROM events e JOIN trips t USING(trip_uuid) WHERE e.acked_at IS NULL AND e.finalized = 1 ORDER BY e.ts,e.event_id"
            ):
                payload = {
                    "event_id": row["event_id"], "trip_uuid": row["trip_uuid"], "short_id": row["driver_id"],
                    "ts": row["ts"], "param": row["param"], "subparam": row["subparam"], "detail": row["detail"],
                    "duration": row["duration_seconds"], "level": row["severity"], "model_name": row["model_name"],
                    "model_version": row["model_version"], "confidence": row["confidence"],
                    "end_time": row["end_time"], "source": row["source"], "truncated": bool(row["truncated"]),
                }
                if row["lat"] is not None:
                    payload["lat"] = row["lat"]
                if row["lon"] is not None:
                    payload["lon"] = row["lon"]
                add_item("event", row["event_id"], 0, payload)
                include_time(row["ts"], row["end_time"])
            for row in connection.execute(
                """SELECT segment_id,trip_uuid,start_time,end_time,size_bytes,sha256,mime_type,source
                   FROM video_segments WHERE acked_at IS NULL AND recording_state='finalized' ORDER BY start_time,segment_id"""
            ):
                payload = {
                    "segment_id": row["segment_id"], "trip_uuid": row["trip_uuid"], "start_time": row["start_time"],
                    "end_time": row["end_time"], "size_bytes": row["size_bytes"], "sha256": row["sha256"],
                    "mime_type": row["mime_type"], "source": row["source"],
                }
                add_item("video", row["segment_id"], 0, payload, row["size_bytes"])
                include_time(row["start_time"], row["end_time"])

            count = connection.execute("SELECT COUNT(*) n FROM sync_items WHERE batch_id=?", (batch_id,)).fetchone()["n"]
            if not count:
                connection.execute("DELETE FROM sync_batches WHERE batch_id=?", (batch_id,))
                return None
            connection.execute(
                "UPDATE sync_batches SET window_start=?,window_end=?,total_bytes=? WHERE batch_id=?",
                (window_start or created_at, window_end or created_at, total_bytes, batch_id),
            )
            return dict(connection.execute("SELECT * FROM sync_batches WHERE batch_id=?", (batch_id,)).fetchone())

    def sync_items_for_type(self, batch_id: str, record_type: str) -> list[dict[str, Any]]:
        with self.database.connection() as connection:
            rows = connection.execute(
                """SELECT * FROM sync_items WHERE batch_id=? AND record_type=? AND status IN ('pending','uploading')
                   ORDER BY record_id,record_revision LIMIT 500""",
                (batch_id, record_type),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_sync_batch_status(self, batch_id: str, status: str) -> None:
        with self.database.transaction() as connection:
            connection.execute("UPDATE sync_batches SET status=? WHERE batch_id=?", (status, batch_id))

    def set_sync_items_status(self, item_ids: list[str], status: str) -> None:
        if not item_ids:
            return
        with self.database.transaction() as connection:
            connection.executemany(
                "UPDATE sync_items SET status=? WHERE item_id=? AND status!='acked'",
                [(status, item_id) for item_id in item_ids],
            )

    def acknowledge_sync_items(self, batch_id: str, item_ids: list[str]) -> None:
        if not item_ids:
            return
        timestamp = now_iso()
        placeholders = ",".join("?" for _ in item_ids)
        with self.database.transaction() as connection:
            rows = connection.execute(
                f"SELECT * FROM sync_items WHERE batch_id=? AND item_id IN ({placeholders})", [batch_id, *item_ids],
            ).fetchall()
            if len(rows) != len(set(item_ids)):
                raise ConflictError("Platform ACK referenced an item outside the active manifest")
            acked_size = 0
            for row in rows:
                if row["status"] == "acked":
                    continue
                record_type, record_id = row["record_type"], row["record_id"]
                if record_type == "trip":
                    connection.execute("UPDATE trips SET acked_revision=MAX(acked_revision,?) WHERE trip_uuid=?", (row["record_revision"], record_id))
                elif record_type == "gps_sample":
                    connection.execute("UPDATE gps_samples SET acked_at=? WHERE sample_id=?", (timestamp, record_id))
                elif record_type == "event":
                    connection.execute("UPDATE events SET acked_at=? WHERE event_id=?", (timestamp, record_id))
                elif record_type == "video":
                    connection.execute("UPDATE video_segments SET acked_at=? WHERE segment_id=?", (timestamp, record_id))
                connection.execute("UPDATE sync_items SET status='acked',acked_at=? WHERE item_id=?", (timestamp, row["item_id"]))
                acked_size += row["size_bytes"]
            connection.execute("UPDATE sync_batches SET acknowledged_bytes=acknowledged_bytes+? WHERE batch_id=?", (acked_size, batch_id))
            remaining = connection.execute("SELECT COUNT(*) n FROM sync_items WHERE batch_id=? AND status!='acked'", (batch_id,)).fetchone()["n"]
            if remaining == 0:
                connection.execute(
                    "UPDATE sync_batches SET status='completed',completed_at=?,next_attempt_at=NULL,last_error=NULL WHERE batch_id=?",
                    (timestamp, batch_id),
                )
                connection.execute(
                    "UPDATE sync_state SET last_successful_sync_at=?,last_completed_window_end=(SELECT window_end FROM sync_batches WHERE batch_id=?) WHERE singleton=1",
                    (timestamp, batch_id),
                )

    def mark_sync_retry(self, batch_id: str, next_attempt_at: str, error: str) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE sync_batches SET status='retry_waiting',retry_count=retry_count+1,next_attempt_at=?,last_error=? WHERE batch_id=?",
                (next_attempt_at, error, batch_id),
            )

    def mark_sync_failed(self, batch_id: str, error: str) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE sync_batches SET status='failed',last_error=?,next_attempt_at=NULL WHERE batch_id=?",
                (error, batch_id),
            )

    def sync_overview(self) -> dict[str, Any]:
        with self.database.connection() as connection:
            state = dict(connection.execute("SELECT * FROM sync_state WHERE singleton=1").fetchone())
            row = connection.execute(
                "SELECT * FROM sync_batches WHERE status!='completed' ORDER BY created_at,batch_id LIMIT 1"
            ).fetchone()
        return {"state": state, "batch": dict(row) if row else None}

    def sync_counts(self) -> tuple[int, int]:
        with self.database.connection() as connection:
            trip_count = connection.execute("SELECT COUNT(*) n FROM trips WHERE revision>acked_revision").fetchone()["n"]
            sample_count = connection.execute("SELECT COUNT(*) n FROM gps_samples WHERE acked_at IS NULL").fetchone()["n"]
            event_count = connection.execute("SELECT COUNT(*) n FROM events WHERE acked_at IS NULL").fetchone()["n"]
            video_rows = connection.execute("SELECT COUNT(*) n,COALESCE(SUM(size_bytes),0) b FROM video_segments WHERE acked_at IS NULL AND recording_state='finalized'").fetchone()
        count = trip_count + sample_count + event_count + video_rows["n"]
        return count, video_rows["b"]

    def sync_metadata(self) -> dict[str, Any]:
        with self.database.connection() as connection:
            state = connection.execute("SELECT * FROM sync_state WHERE singleton=1").fetchone()
            batches = connection.execute(
                "SELECT * FROM sync_batches ORDER BY created_at DESC,batch_id DESC LIMIT 200"
            ).fetchall()
        return {"state": dict(state), "batches": [dict(row) for row in batches]}

    def list_batches(self, limit: int, cursor: str | None) -> dict[str, Any]:
        decoded = decode_cursor(cursor, 2)
        sql = "SELECT * FROM sync_batches"
        params: list[Any] = []
        if decoded:
            sql += " WHERE created_at < ? OR (created_at=? AND batch_id < ?)"
            params.extend((decoded[0], decoded[0], decoded[1]))
        sql += " ORDER BY created_at DESC,batch_id DESC LIMIT ?"
        params.append(limit + 1)
        with self.database.connection() as connection:
            rows = connection.execute(sql, params).fetchall()
        page = rows[:limit]
        items = [{
            "batch_id": row["batch_id"], "window_start": row["window_start"], "window_end": row["window_end"],
            "total_bytes": row["total_bytes"], "acknowledged_bytes": row["acknowledged_bytes"],
            "status": row["status"], "retry_count": row["retry_count"], "last_error": row["last_error"],
        } for row in page]
        next_cursor = encode_cursor(page[-1]["created_at"], page[-1]["batch_id"]) if len(rows) > limit and page else None
        return {"items": items, "next_cursor": next_cursor}

    def _summary(self, row: sqlite3.Row, connection: sqlite3.Connection | None = None) -> dict[str, Any]:
        duration = row["duration_seconds"]
        distance = row["distance_km"]
        if connection:
            count = connection.execute("SELECT COUNT(*) n FROM events WHERE trip_uuid=?", (row["trip_uuid"],)).fetchone()["n"]
        else:
            with self.database.connection() as db_connection:
                count = db_connection.execute("SELECT COUNT(*) n FROM events WHERE trip_uuid=?", (row["trip_uuid"],)).fetchone()["n"]
        return {
            "trip_uuid": row["trip_uuid"], "driver_id": row["driver_id"], "device_id": row["device_id"],
            "start_time": row["start_time"], "end_time": row["end_time"], "status": row["status"],
            "duration_seconds": duration, "distance_km": distance,
            "avg_speed_kmh": distance / duration * 3600 if duration > 0 and distance > 0 else None,
            "event_count": count, "source": row["source"], "origin": row["origin"], "revision": row["revision"],
        }
