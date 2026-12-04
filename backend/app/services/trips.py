from __future__ import annotations

import threading
import time
from typing import Any

from ..storage.repository import Repository


class TripManager:
    def __init__(self, repository: Repository):
        self.repository = repository
        self._lock = threading.RLock()
        self._started_at: dict[str, float] = {}

    def start(self, request_id: str, driver_id: str, device_id: str, source: str) -> dict[str, Any]:
        with self._lock:
            trip, created = self.repository.start_trip(request_id, driver_id, device_id, source)
            if trip["status"] == "active" and (created or trip["trip_uuid"] not in self._started_at):
                self._started_at[trip["trip_uuid"]] = time.monotonic()
            return trip

    def elapsed_seconds(self, trip: dict[str, Any]) -> float:
        with self._lock:
            started = self._started_at.get(trip["trip_uuid"])
            return max(trip["duration_seconds"], time.monotonic() - started) if started is not None else trip["duration_seconds"]

    def end(self, request_id: str, trip_uuid: str) -> dict[str, Any]:
        with self._lock:
            trip = self.repository.current_trip()
            elapsed = self.elapsed_seconds(trip) if trip and trip["trip_uuid"] == trip_uuid else None
            ended = self.repository.end_trip(request_id, trip_uuid, elapsed)
            self._started_at.pop(trip_uuid, None)
            return ended

    def begin_finalization(self, request_id: str, trip_uuid: str) -> dict[str, Any]:
        with self._lock:
            trip = self.repository.current_trip()
            elapsed = self.elapsed_seconds(trip) if trip and trip["trip_uuid"] == trip_uuid else None
            return self.repository.begin_trip_finalization(request_id, trip_uuid, elapsed)

    def mark_finalized(self, trip_uuid: str) -> dict[str, Any]:
        with self._lock:
            result = self.repository.complete_trip_finalization(trip_uuid)
            self._started_at.pop(trip_uuid, None)
            return result
