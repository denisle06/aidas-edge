from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol


@dataclass(frozen=True)
class TelemetryObservation:
    ts: datetime
    monotonic_time: float
    lat: float
    lon: float
    speed_kmh: float | None
    heading: float | None
    source: str


class TelemetrySource(Protocol):
    def start(self) -> None: ...
    def read(self, timeout_s: float) -> TelemetryObservation | None: ...
    def stop(self) -> None: ...


def validate_observation(observation: TelemetryObservation) -> None:
    if observation.ts.tzinfo is None:
        raise ValueError("Telemetry timestamps must include a timezone")
    if not math.isfinite(observation.lat) or not -90 <= observation.lat <= 90:
        raise ValueError("Latitude must be finite and between -90 and 90")
    if not math.isfinite(observation.lon) or not -180 <= observation.lon <= 180:
        raise ValueError("Longitude must be finite and between -180 and 180")
    if observation.speed_kmh is not None and (
        not math.isfinite(observation.speed_kmh) or observation.speed_kmh < 0
    ):
        raise ValueError("Speed must be finite and nonnegative")
    if observation.heading is not None and (
        not math.isfinite(observation.heading) or not 0 <= observation.heading < 360
    ):
        raise ValueError("Heading must be finite and in [0, 360)")
    if not observation.source:
        raise ValueError("Telemetry source is required")


def utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
