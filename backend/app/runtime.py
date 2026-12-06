from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .runtime_lock import RuntimeLock
from .services.camera import CameraManager
from .services.live_monitor import LiveDriverMonitor
from .services.live_sync import LiveSync
from .services.inference import InferenceEngine, InferenceResult
from .services.recorder import VideoRecorder
from .services.sync import SyncManager
from .services.telemetry.simulator import Route, SimulatorSource
from .services.telemetry.scenarios import ScenarioEvents
from .services.telemetry.source import parse_utc, utc_iso, validate_observation
from .services.trips import TripManager
from .storage.database import Database
from .storage.repository import Repository


logger = logging.getLogger(__name__)


class Runtime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.boot_id = str(uuid.uuid4())
        self.sequence = 0
        self.lock = RuntimeLock(settings.data_dir)
        self.database = Database(settings.data_dir / "edge.db", Path(__file__).parent / "storage" / "schema.sql")
        self.repository = Repository(self.database, settings.ai_log_max_rows)
        self.sync = SyncManager(settings, self.repository)
        self.trips = TripManager(self.repository)
        self._sequence_lock = threading.Lock()
        self._messages_lock = threading.Lock()
        self._event_lock = threading.RLock()
        self._messages: deque[dict[str, Any]] = deque(maxlen=256)
        self._end_lock = asyncio.Lock()
        self.camera = CameraManager(settings, on_log=lambda level, message: self._store_ai_log(level, message, source="edge-camera"))
        self.inference = InferenceEngine(
            settings,
            on_result=self._on_inference_result,
            on_log=lambda level, message: self._store_ai_log(level, message, source="edge-dms"),
        )
        self.events = LiveDriverMonitor(self.repository, self.publish_message)
        self.live_sync = LiveSync(settings,self.repository)
        self.recorder = VideoRecorder(
            settings,
            self.camera,
            self.repository,
            on_log=lambda level, message, trip_uuid=None: self._store_ai_log(
                level, message, trip_uuid=trip_uuid, source="edge-recording",
            ),
        )
        self.route: Route | None = None
        self.simulator_task: asyncio.Task | None = None
        self.telemetry_source: SimulatorSource | None = None
        self.scenarios = ScenarioEvents(self.repository, self.publish_message)

    def start(self) -> None:
        self.lock.acquire()
        try:
            self.database.initialize()
            self.repository.recover_active_trips()
            self.events.recover()
            self.recorder.recover_open_segments()
            if self.settings.telemetry_mode == "simulator":
                self.route = Route.load(self.settings.route_file)
        except Exception:
            self.lock.release()
            raise

    async def run(self) -> None:
        self.sync.start()
        self.live_sync.task = asyncio.create_task(self.live_sync.run(),name="live-dms-sync")
        self.inference.initialize()
        self.camera.start()
        self.inference.start(self.camera)
        if self.settings.telemetry_mode == "simulator":
            self.simulator_task = asyncio.create_task(self._simulator_loop(), name="edge-telemetry-simulator")

    async def stop(self) -> None:
        try:
            if self.live_sync.task:
                self.live_sync.task.cancel()
                try:
                    await self.live_sync.task
                except asyncio.CancelledError:
                    pass
            await self.sync.stop()
            trip = self.repository.current_trip()
            if trip and trip["status"] in {"active", "finalizing"}:
                ended = datetime.now(timezone.utc)
                duration = self.trips.elapsed_seconds(trip)
                with self._event_lock:
                    self.repository.interrupt_trip(trip["trip_uuid"], duration, utc_iso(ended))
                    self.recorder.stop_trip(trip["trip_uuid"], ended)
                    self.events.finish_trip(trip["trip_uuid"], ended, interrupted=True)
            else:
                self.recorder.stop()
            await self._wait_for_recorder()
            self.inference.stop(timeout=10.0)
            self.camera.stop(timeout=3.0)
            if self.telemetry_source:
                self.telemetry_source.stop()
            if self.simulator_task:
                self.simulator_task.cancel()
                try:
                    await self.simulator_task
                except asyncio.CancelledError:
                    pass
        finally:
            if self.camera.worker_alive or self.inference.worker_alive or self.recorder.worker_alive:
                logger.error("Runtime workers did not stop; retaining the instance lock until process exit")
            else:
                self.lock.release()

    async def _wait_for_recorder(self, timeout: float = 25.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        while self.recorder.worker_alive and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.05)
        if self.recorder.worker_alive:
            self.recorder.force_stop()
            force_deadline = asyncio.get_running_loop().time() + 5
            while self.recorder.worker_alive and asyncio.get_running_loop().time() < force_deadline:
                await asyncio.sleep(0.05)

    def next_sequence(self) -> int:
        with self._sequence_lock:
            self.sequence += 1
            return self.sequence

    def publish_message(self, message_type: str, data: dict[str, Any]) -> None:
        with self._messages_lock:
            message = {
                "type": message_type, "boot_id": self.boot_id, "seq": self.next_sequence(),
                "ts": utc_iso(datetime.now(timezone.utc)), "data": data,
            }
            self._messages.append(message)

    def messages_since(self, sequence: int) -> list[dict[str, Any]]:
        with self._messages_lock:
            return [message for message in self._messages if message["seq"] > sequence]

    def latest_message_sequence(self) -> int:
        with self._messages_lock:
            return self._messages[-1]["seq"] if self._messages else 0

    def start_trip(self, request_id: str, driver_id: str, device_id: str, source: str) -> dict[str, Any]:
        trip = self.trips.start(request_id, driver_id, device_id, source)
        if trip["status"] == "active":
            self.recorder.start_trip(trip["trip_uuid"])
        self.publish_message("trip.changed", trip)
        return trip

    async def end_trip(self, request_id: str, trip_uuid: str) -> dict[str, Any]:
        async with self._end_lock:
            with self._event_lock:
                trip = self.trips.begin_finalization(request_id, trip_uuid)
                if trip["status"] == "completed":
                    return trip
                cutoff = parse_utc(trip["end_time"])
                self.recorder.stop_trip(trip_uuid, cutoff)
                self.events.finish_trip(trip_uuid, cutoff, interrupted=False)
            await self._wait_for_recorder()
            finalized = self.trips.mark_finalized(trip_uuid)
            self.events.queue_trip(finalized)
            if self.settings.platform_base_url:
                self.repository.set_next_sync_at(utc_iso(datetime.now(timezone.utc)))
            self.publish_message("trip.changed", finalized)
            return finalized

    def driver_snapshot(self, now=None):
        now = now or datetime.now(timezone.utc)
        driver = self.events.snapshot(now)
        if self.camera.status()["source"] == "simulator":
            driver.update(self.scenarios.fatigue_snapshot(driver["trip_uuid"], now))
        else:
            driver["fatigue_risk_source"] = "edge-dms"
        return driver

    def ai_status(self) -> dict[str, Any]:
        inference = self.inference.status()
        camera = self.camera.status()
        driver = self.driver_snapshot()
        return {
            **inference,
            **driver,
            "model_status": inference["model_status"],
            "camera_status": camera["status"],
            "camera_unavailable_reason": camera["unavailable_reason"],
            "camera_source": camera["source"],
            "camera_captured_fps": camera["captured_fps"],
            "camera_recording_dropped_frames": camera["recording_dropped_frames"],
            "live_sync":self.live_sync.status(),
            "recording": self.recorder.status(),
            "source": "edge-dms",
        }

    def health_status(self) -> dict[str, Any]:
        from .services.health import health_snapshot

        return health_snapshot(
            self.settings, self.camera.status(), self.inference.status(), self.recorder.status(),
            platform_reachable=self.sync.platform_reachable,
        )

    def _store_ai_log(
        self,
        level: str,
        message: str,
        trip_uuid: str | None = None,
        event_id: str | None = None,
        source: str = "edge-dms",
    ) -> None:
        log_id = str(uuid.uuid4())
        ts = utc_iso(datetime.now(timezone.utc))
        self.repository.insert_ai_log(log_id, ts, level, message, trip_uuid, event_id, source)
        self.publish_message("ai.log", {
            "log_id": log_id, "ts": ts, "level": level, "message": message,
            "trip_uuid": trip_uuid, "event_id": event_id, "source": source,
        })

    def _on_inference_result(self, result: InferenceResult) -> None:
        with self._event_lock:
            if self.camera.status()["source"] == "simulator":
                return  # Synthetic frames never become real driver detections.
            trip = self.repository.current_trip()
            trip_uuid = trip["trip_uuid"] if trip and trip["status"] == "active" else None
            self.events.process(result, trip_uuid)

    async def _simulator_loop(self) -> None:
        active_trip_uuid = None
        interval = self.settings.sample_interval_seconds
        while True:
            trip = self.repository.current_trip()
            if not trip or trip["status"] != "active":
                if self.telemetry_source:
                    self.telemetry_source.stop()
                    self.telemetry_source = None
                active_trip_uuid = None
                await asyncio.sleep(min(interval, 0.5))
                continue
            if trip["trip_uuid"] != active_trip_uuid:
                if self.telemetry_source:
                    self.telemetry_source.stop()
                active_trip_uuid = trip["trip_uuid"]
                self.telemetry_source = SimulatorSource(
                    self.route, interval, self.settings.stale_timeout_seconds, self.settings.max_speed_kmh,
                )
                self.telemetry_source.start()
            observation = self.telemetry_source.read_now()
            if observation is None:
                await asyncio.sleep(max(0.001, self.telemetry_source.seconds_until_next_sample()))
                continue
            try:
                validate_observation(observation)
                persisted = self.repository.record_sample(
                    str(uuid.uuid4()),
                    active_trip_uuid,
                    observation,
                    self.trips.elapsed_seconds(trip),
                    self.settings.stale_timeout_seconds,
                )
                if persisted and self.settings.simulation_events and trip["source"] == "simulator":
                    self.scenarios.process(
                        active_trip_uuid, self.trips.elapsed_seconds(trip), observation,
                        include_health=self.camera.status()["source"] == "simulator",
                    )
            except Exception:
                logger.exception("Simulator sample was not persisted")
