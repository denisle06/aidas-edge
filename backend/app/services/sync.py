from __future__ import annotations

import asyncio
import logging
import json
import os
import random
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from ..config import Settings
from ..storage.repository import Repository
from .health import network_status
from .telemetry.source import parse_utc, utc_iso


_CHUNK_NAMESPACE = uuid.UUID("d847f075-1f58-4a36-a4a4-10f14d6c20f0")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)


class SyncError(Exception):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class PermanentSyncError(SyncError):
    pass


class SyncManager:
    def __init__(self, settings: Settings, repository: Repository, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.repository = repository
        self.transport = transport
        self.platform_reachable = False
        self._task: asyncio.Task | None = None
        self._stopping = False
        self._last_network_state = "unknown"
        self._transferring_bytes = 0
        self._upload_started = 0.0
        self._upload_bps: float | None = None
        self._active_batch_id: str | None = None
        self._configuration_error: str | None = None

    def start(self) -> None:
        now = datetime.now(timezone.utc)
        self.repository.initialize_sync_schedule(utc_iso(now), utc_iso(now + timedelta(seconds=self.settings.sync_interval_seconds)))
        self._last_network_state = network_status()
        self._stopping = False
        self._task = asyncio.create_task(self._run(), name="edge-platform-sync")

    async def stop(self) -> None:
        self._stopping = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def snapshot(self) -> dict[str, Any]:
        pending_count, _ = self.repository.sync_counts()
        overview = self.repository.sync_overview()
        state, batch = overview["state"], overview["batch"]
        configured = bool(self.settings.platform_base_url)
        if configured:
            self._configuration_error = None if os.getenv(self.settings.api_key_env) else "Device API key is not configured"
        status = "not_configured" if not configured else "idle"
        if batch:
            status = "failed" if self._configuration_error else batch["status"]
        elif configured and self._configuration_error:
            status = "failed"
        elif configured and pending_count:
            status = "offline" if network_status() == "disconnected" else "pending"
        return {
            "status": status,
            "active_batch_id": batch["batch_id"] if batch else None,
            "total_bytes": batch["total_bytes"] if batch else 0,
            "acknowledged_bytes": batch["acknowledged_bytes"] if batch else 0,
            "transferring_bytes": self._transferring_bytes if batch and batch["batch_id"] == self._active_batch_id else 0,
            "upload_bps": self._upload_bps if batch and batch["batch_id"] == self._active_batch_id else None,
            "pending_count": pending_count,
            "last_successful_sync_at": state["last_successful_sync_at"],
            "next_scheduled_at": state["next_scheduled_at"],
            "platform_reachable": self.platform_reachable,
            "last_error": self._configuration_error or (batch["last_error"] if batch else None),
        }

    async def run_due_once(self, force: bool = False) -> str | None:
        """One scheduler step, exposed for in-project contract tests."""
        if not self.settings.platform_base_url:
            return None
        key = os.getenv(self.settings.api_key_env)
        if not key:
            self._configuration_error = "Device API key is not configured"
            return None
        self._configuration_error = None
        now = datetime.now(timezone.utc)
        batch = self.repository.current_sync_batch()
        if batch is None:
            state = self.repository.sync_overview()["state"]
            due = state["next_scheduled_at"] is None or parse_utc(state["next_scheduled_at"]) <= now
            if not force and not due:
                return None
            pending_count, _ = self.repository.sync_counts()
            next_time = utc_iso(now + timedelta(seconds=self.settings.sync_interval_seconds))
            if not pending_count:
                self.repository.set_next_sync_at(next_time)
                return None
            batch = self.repository.create_sync_batch(str(uuid.uuid4()), utc_iso(now))
            self.repository.set_next_sync_at(next_time)
            if not batch:
                return None
        elif batch["status"] == "retry_waiting" and not force:
            retry_at = batch["next_attempt_at"]
            if retry_at and parse_utc(retry_at) > now:
                return batch["batch_id"]
        elif batch["status"] == "failed":
            return batch["batch_id"]
        await self.process_batch(batch["batch_id"], key)
        return batch["batch_id"]

    async def process_batch(self, batch_id: str, api_key: str | None = None) -> None:
        key = api_key or os.getenv(self.settings.api_key_env)
        if not self.settings.platform_base_url or not key:
            self.repository.mark_sync_failed(batch_id, "Device API key is not configured")
            return
        self._active_batch_id = batch_id
        self._set_progress(0)
        self.repository.set_sync_batch_status(batch_id, "uploading")
        base_url = self.settings.platform_base_url.rstrip("/")
        headers = {"X-API-Key": key, "Accept": "application/json"}
        timeout = httpx.Timeout(connect=10, read=60, write=60, pool=10)
        try:
            async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout, transport=self.transport) as client:
                for record_type in ("trip", "gps_sample", "event"):
                    await self._send_record_chunks(client, batch_id, record_type)
                await self._send_videos(client, batch_id)
            current = self.repository.sync_batch(batch_id)
            if current and current["status"] != "completed":
                raise PermanentSyncError("Batch has unacknowledged manifest items")
        except PermanentSyncError as error:
            self.repository.mark_sync_failed(batch_id, str(error))
        except (httpx.TimeoutException, httpx.TransportError, OSError) as error:
            self.platform_reachable = False
            await self._retry_batch(batch_id, "Platform connection failed", getattr(error, "retry_after", None))
        except SyncError as error:
            await self._retry_batch(batch_id, str(error), error.retry_after)
        except Exception:
            logger.error("Unexpected sync worker error for batch %s", batch_id)
            await self._retry_batch(batch_id, "Unexpected sync worker error", None)
        finally:
            self._set_progress(0)

    async def _send_record_chunks(self, client: httpx.AsyncClient, batch_id: str, record_type: str) -> None:
        names = {"trip": "trips", "gps_sample": "gps_samples", "event": "events"}
        while True:
            pending = self.repository.sync_items_for_type(batch_id, record_type)
            if not pending:
                return
            selected: list[dict[str, Any]] = []
            for item in pending:
                candidate = [*selected, item]
                body = self._chunk_body(batch_id, record_type, candidate, names[record_type])
                if selected and (len(candidate) > self.settings.sync_chunk_rows or len(self._json_bytes(body)) > self.settings.sync_chunk_bytes):
                    break
                if len(self._json_bytes(body)) > self.settings.sync_chunk_bytes:
                    raise PermanentSyncError("A single manifest record exceeds the configured chunk size")
                selected = candidate
                if len(selected) >= self.settings.sync_chunk_rows:
                    break
            if not selected:
                return
            body = self._chunk_body(batch_id, record_type, selected, names[record_type])
            self.repository.set_sync_items_status([item["item_id"] for item in selected], "uploading")
            self._upload_started = 0.0
            self._set_progress(len(self._json_bytes(body)))
            response = await self._post(client, "/acquisition/ingest/batch", body)
            ack = self._json_response(response)
            acked_ids = self._validate_record_ack(ack, record_type, selected, batch_id, body["chunk_id"])
            self.repository.acknowledge_sync_items(batch_id, acked_ids)

    def _chunk_body(self, batch_id: str, record_type: str, items: list[dict[str, Any]], field: str) -> dict[str, Any]:
        data = [json.loads(item["payload_snapshot"]) for item in items]
        refs = ",".join(f"{item['record_id']}:{item['record_revision']}" for item in items)
        chunk_id = str(uuid.uuid5(_CHUNK_NAMESPACE, f"{batch_id}:{record_type}:{refs}"))
        arrays = {"trips": [], "gps_samples": [], "events": []}
        arrays[field] = data
        return {
            "batch_id": batch_id, "chunk_id": chunk_id, "device_id": self.settings.device_id, **arrays,
        }

    def _validate_record_ack(
        self, response: dict[str, Any], record_type: str, items: list[dict[str, Any]], batch_id: str, chunk_id: str,
    ) -> list[str]:
        if response.get("batch_id") != batch_id or response.get("chunk_id") != chunk_id:
            raise PermanentSyncError("Platform ACK did not match the submitted batch chunk")
        ack = response.get("acknowledged")
        if not isinstance(ack, dict):
            raise PermanentSyncError("Platform returned an invalid record ACK")
        if record_type == "trip":
            expected = {(item["record_id"], item["record_revision"]) for item in items}
            received = {(entry.get("trip_uuid"), entry.get("revision")) for entry in ack.get("trips", []) if isinstance(entry, dict)}
            if expected != received:
                raise PermanentSyncError("Platform trip ACK did not match the submitted revisions")
        else:
            key = "gps_sample_ids" if record_type == "gps_sample" else "event_ids"
            expected = {item["record_id"] for item in items}
            received = set(ack.get(key, [])) if isinstance(ack.get(key), list) else set()
            if expected != received:
                raise PermanentSyncError("Platform record ACK did not match the submitted IDs")
        return [item["item_id"] for item in items]

    async def _send_videos(self, client: httpx.AsyncClient, batch_id: str) -> None:
        while True:
            pending = self.repository.sync_items_for_type(batch_id, "video")
            if not pending:
                return
            item = pending[0]
            payload = json.loads(item["payload_snapshot"])
            segment = self.repository.get_video(item["record_id"])
            if not segment or segment["recording_state"] != "finalized":
                raise PermanentSyncError("A manifest video segment is no longer finalized")
            self.repository.set_sync_items_status([item["item_id"]], "uploading")
            if item["status"] == "uploading":
                try:
                    complete = await self._post(client, "/acquisition/videos/complete", {"segment_id": item["record_id"]}, allow_not_found=True)
                except SyncError:
                    raise
                if complete is not None:
                    self._validate_video_ack(self._json_response(complete), payload)
                    self.repository.acknowledge_sync_items(batch_id, [item["item_id"]])
                    continue

            prepared = self._json_response(await self._post(client, "/acquisition/videos/prepare", payload))
            if prepared.get("segment_id") != payload["segment_id"]:
                raise PermanentSyncError("Platform prepared a different video segment")
            if prepared.get("already_complete") is True:
                self._validate_video_ack(prepared, payload, allow_prepare=True)
                self.repository.acknowledge_sync_items(batch_id, [item["item_id"]])
                continue
            object_key = prepared.get("object_key")
            if not isinstance(object_key, str) or not object_key:
                raise PermanentSyncError("Platform did not return a stable video object key")
            upload_url = prepared.get("upload_url")
            if not isinstance(upload_url, str) or not upload_url:
                raise PermanentSyncError("Platform did not return a presigned upload URL")
            required_headers = prepared.get("required_headers") or {}
            if not isinstance(required_headers, dict):
                raise PermanentSyncError("Platform returned invalid presigned upload headers")
            uploaded = False
            for refresh in range(2):
                try:
                    await self._put_file(upload_url, segment["file_path"], required_headers, payload["size_bytes"])
                    uploaded = True
                    break
                except httpx.HTTPStatusError as error:
                    self.platform_reachable = True
                    if error.response.status_code == 403 and refresh == 0:
                        refreshed = self._json_response(await self._post(client, "/acquisition/videos/prepare", payload))
                        if refreshed.get("already_complete") is True:
                            self._validate_video_ack(refreshed, payload, allow_prepare=True)
                            self.repository.acknowledge_sync_items(batch_id, [item["item_id"]])
                            uploaded = False
                            break
                        if refreshed.get("segment_id") != payload["segment_id"] or refreshed.get("object_key") != object_key:
                            raise PermanentSyncError("Platform refreshed a different video object")
                        upload_url = refreshed.get("upload_url")
                        if not isinstance(upload_url, str) or not upload_url:
                            raise PermanentSyncError("Platform did not refresh the presigned upload URL")
                        required_headers = refreshed.get("required_headers") or {}
                        continue
                    if error.response.status_code in {401, 403, 404, 409, 422}:
                        raise PermanentSyncError("Presigned storage rejected the video upload") from error
                    raise SyncError("Direct video upload failed", self._retry_after(error.response)) from error
            if not uploaded:
                continue
            completed = self._json_response(await self._post(client, "/acquisition/videos/complete", {"segment_id": item["record_id"]}))
            self._validate_video_ack(completed, payload, object_key=object_key)
            self.repository.acknowledge_sync_items(batch_id, [item["item_id"]])

    async def _put_file(self, upload_url: str, file_path: str, headers: dict[str, str], expected_size: int) -> None:
        path = Path(file_path)
        if not path.is_file():
            raise PermanentSyncError("A finalized video file is unavailable")
        if path.stat().st_size != expected_size:
            raise PermanentSyncError("A finalized video file size no longer matches its manifest")
        self._set_progress(0)
        self._upload_started = time.monotonic()
        put_headers = {**headers}

        async def chunks() -> AsyncIterator[bytes]:
            with path.open("rb") as video:
                while True:
                    chunk = video.read(65_536)
                    if not chunk:
                        return
                    self._set_progress(self._transferring_bytes + len(chunk))
                    yield chunk

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=60, write=60, pool=10), transport=self.transport) as client:
                response = await client.put(upload_url, content=chunks(), headers=put_headers)
        except (httpx.TimeoutException, httpx.TransportError) as error:
            raise SyncError("Direct video upload connection failed") from error
        self.platform_reachable = True
        response.raise_for_status()

    def _validate_video_ack(
        self,
        response: dict[str, Any],
        payload: dict[str, Any],
        allow_prepare: bool = False,
        object_key: str | None = None,
    ) -> None:
        if response.get("segment_id") != payload["segment_id"]:
            raise PermanentSyncError("Platform video ACK did not match the manifest segment")
        if not isinstance(response.get("object_key"), str) or object_key and response["object_key"] != object_key:
            raise PermanentSyncError("Platform video ACK did not match the prepared object key")
        if not (response.get("already_complete") is True if allow_prepare else response.get("acknowledged") is True):
            raise PermanentSyncError("Platform did not durably acknowledge the video segment")

    async def _post(
        self,
        client: httpx.AsyncClient,
        path: str,
        body: dict[str, Any],
        allow_not_found: bool = False,
    ) -> httpx.Response | None:
        try:
            response = await client.post(path, json=body)
        except (httpx.TimeoutException, httpx.TransportError):
            self.platform_reachable = False
            raise
        self.platform_reachable = True
        if allow_not_found and response.status_code == 404:
            return None
        if response.status_code in {401, 403, 400, 409, 422}:
            raise PermanentSyncError(f"Platform rejected {path} ({response.status_code})")
        if response.status_code in {408, 425, 429} or response.status_code >= 500:
            raise SyncError(f"Platform temporarily rejected {path} ({response.status_code})", self._retry_after(response))
        if response.status_code < 200 or response.status_code >= 300:
            raise PermanentSyncError(f"Platform rejected {path} ({response.status_code})")
        return response

    @staticmethod
    def _json_response(response: httpx.Response | None) -> dict[str, Any]:
        if response is None:
            return {}
        try:
            data = response.json()
        except (ValueError, json.JSONDecodeError) as error:
            raise PermanentSyncError("Platform returned invalid JSON") from error
        if not isinstance(data, dict):
            raise PermanentSyncError("Platform returned an invalid response object")
        return data

    @staticmethod
    def _json_bytes(body: dict[str, Any]) -> bytes:
        return json.dumps(body, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        value = response.headers.get("Retry-After")
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                retry_at = datetime.strptime(value, "%a, %d %b %Y %H:%M:%S GMT").replace(tzinfo=timezone.utc)
                return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except ValueError:
                return None

    async def _retry_batch(self, batch_id: str, error: str, retry_after: float | None) -> None:
        batch = self.repository.sync_batch(batch_id)
        retry_count = batch["retry_count"] if batch else 0
        delay = min(300.0, 5.0 * (2 ** min(retry_count, 6))) * random.uniform(0.75, 1.25)
        if retry_after is not None:
            delay = min(300.0, max(delay, retry_after))
        next_at = utc_iso(datetime.now(timezone.utc) + timedelta(seconds=delay))
        self.repository.mark_sync_retry(batch_id, next_at, error)

    def _set_progress(self, amount: int) -> None:
        self._transferring_bytes = max(0, amount)
        elapsed = time.monotonic() - self._upload_started if self._upload_started else 0
        self._upload_bps = self._transferring_bytes * 8 / elapsed if self._transferring_bytes and elapsed > 0 else None

    async def _run(self) -> None:
        while not self._stopping:
            current_network = network_status()
            reconnected = self._last_network_state == "disconnected" and current_network == "connected"
            self._last_network_state = current_network
            batch = self.repository.current_sync_batch() if self.settings.platform_base_url else None
            if batch:
                now = datetime.now(timezone.utc)
                retry_due = not batch["next_attempt_at"] or parse_utc(batch["next_attempt_at"]) <= now
                if batch["status"] in {"pending", "uploading"} or reconnected or (batch["status"] == "retry_waiting" and retry_due):
                    await self.run_due_once(force=True)
            else:
                await self.run_due_once()
            await asyncio.sleep(self.settings.sync_poll_seconds)
