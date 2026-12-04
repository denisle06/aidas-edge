from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path

from .config import Settings
from .runtime_lock import RuntimeLock
from .services.telemetry.simulator import Route, SimulatorSource
from .services.telemetry.source import validate_observation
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
        self.repository = Repository(self.database)
        self.trips = TripManager(self.repository)
        self.route: Route | None = None
        self.simulator_task: asyncio.Task | None = None
        self.telemetry_source: SimulatorSource | None = None

    def start(self) -> None:
        self.lock.acquire()
        try:
            self.database.initialize()
            self.repository.recover_active_trips()
            if self.settings.telemetry_mode == "simulator":
                self.route = Route.load(self.settings.route_file)
        except Exception:
            self.lock.release()
            raise

    async def run(self) -> None:
        if self.settings.telemetry_mode == "simulator":
            self.simulator_task = asyncio.create_task(self._simulator_loop(), name="edge-telemetry-simulator")

    async def stop(self) -> None:
        try:
            if self.telemetry_source:
                self.telemetry_source.stop()
            if self.simulator_task:
                self.simulator_task.cancel()
                try:
                    await self.simulator_task
                except asyncio.CancelledError:
                    pass
        finally:
            self.lock.release()

    def next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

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
                self.repository.record_sample(
                    str(uuid.uuid4()),
                    active_trip_uuid,
                    observation,
                    self.trips.elapsed_seconds(trip),
                    self.settings.stale_timeout_seconds,
                )
            except Exception:
                logger.exception("Simulator sample was not persisted")
