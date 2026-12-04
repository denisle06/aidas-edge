from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from .source import TelemetryObservation


EARTH_RADIUS_M = 6_371_000.0
PROFILE = ((0.0, 0.0), (20.0, 40.0), (60.0, 40.0), (75.0, 0.0), (90.0, 0.0), (110.0, 50.0), (120.0, 0.0))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_lon = math.radians(lon2 - lon1)
    y = math.sin(delta_lon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(delta_lon)
    return math.degrees(math.atan2(y, x)) % 360


def profile_speed(elapsed_seconds: float, max_speed_kmh: float = 60) -> float:
    t = elapsed_seconds % 120.0
    for (left_t, left_v), (right_t, right_v) in zip(PROFILE, PROFILE[1:]):
        if left_t <= t <= right_t:
            ratio = (t - left_t) / (right_t - left_t)
            return min(max_speed_kmh, left_v + ratio * (right_v - left_v))
    return 0.0


@dataclass
class Route:
    route_id: str
    label: str
    points: list[tuple[float, float]]
    segment_lengths: list[float]
    cumulative: list[float]
    total_length: float

    @classmethod
    def load(cls, path: Path) -> "Route":
        payload = json.loads(path.read_text())
        points = [(float(p["lat"]), float(p["lon"])) for p in payload["waypoints"]]
        if len(points) < 2 or all(point == points[0] for point in points[1:]):
            raise ValueError("Simulation route requires at least two distinct points")
        if points[-1] != points[0]:
            points.append(points[0])
        lengths = [haversine_m(*a, *b) for a, b in zip(points, points[1:])]
        cumulative = [0.0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        if cumulative[-1] <= 0:
            raise ValueError("Simulation route length must be positive")
        return cls(payload["route_id"], payload["label"], points, lengths, cumulative, cumulative[-1])

    def position(self, distance_m: float, stopped_heading: float) -> tuple[float, float, float]:
        distance = distance_m % self.total_length
        for index, length in enumerate(self.segment_lengths):
            if distance <= self.cumulative[index + 1]:
                fraction = (distance - self.cumulative[index]) / length if length else 0
                start, end = self.points[index], self.points[index + 1]
                lat = start[0] + fraction * (end[0] - start[0])
                lon = start[1] + fraction * (end[1] - start[1])
                heading = bearing_deg(*start, *end) if length else stopped_heading
                return lat, lon, heading
        return *self.points[0], stopped_heading


class SimulatorSession:
    def __init__(self, route: Route, max_speed_kmh: float):
        self.route = route
        self.max_speed_kmh = max_speed_kmh
        self.distance_m = 0.0
        self.previous_speed = 0.0
        self.heading = 0.0

    def observation(self, elapsed_seconds: float, elapsed_delta: float, monotonic_time: float | None = None) -> TelemetryObservation:
        speed = profile_speed(elapsed_seconds, self.max_speed_kmh)
        if elapsed_delta > 0:
            self.distance_m += ((self.previous_speed + speed) / 2) / 3.6 * elapsed_delta
        self.previous_speed = speed
        lat, lon, segment_heading = self.route.position(self.distance_m, self.heading)
        if speed > 0:
            self.heading = segment_heading
        return TelemetryObservation(
            ts=datetime.now(timezone.utc),
            monotonic_time=monotonic_time if monotonic_time is not None else time.monotonic(),
            lat=lat,
            lon=lon,
            speed_kmh=speed,
            heading=self.heading,
            source="simulator",
        )


class SimulatorSource:
    def __init__(self, route: Route, sample_interval_seconds: float, stale_timeout_seconds: float, max_speed_kmh: float):
        self.session = SimulatorSession(route, max_speed_kmh)
        self.interval = sample_interval_seconds
        self.stale_timeout = stale_timeout_seconds
        self.stop_event = threading.Event()
        self.started_at = 0.0
        self.last_sample_at = 0.0
        self.next_sample_at = 0.0
        self.first_sample = True

    def start(self) -> None:
        self.stop_event.clear()
        self.started_at = time.monotonic()
        self.last_sample_at = self.started_at
        self.next_sample_at = self.started_at
        self.first_sample = True

    def read(self, timeout_s: float) -> TelemetryObservation | None:
        deadline = time.monotonic() + max(0, timeout_s)
        while not self.stop_event.is_set():
            now = time.monotonic()
            wait_for_sample = self.seconds_until_next_sample(now)
            if wait_for_sample > 0:
                remaining = deadline - now
                if remaining <= 0 or self.stop_event.wait(min(wait_for_sample, remaining)):
                    return None
                continue
            return self._observation_at(now)
        return None

    def read_now(self) -> TelemetryObservation | None:
        """Return a due sample without blocking an async application loop."""
        if self.stop_event.is_set():
            return None
        now = time.monotonic()
        if self.seconds_until_next_sample(now) > 0:
            return None
        return self._observation_at(now)

    def seconds_until_next_sample(self, now: float | None = None) -> float:
        if self.first_sample:
            return 0.0
        return max(0.0, self.next_sample_at - (time.monotonic() if now is None else now))

    def _observation_at(self, now: float) -> TelemetryObservation:
        if self.first_sample:
            self.first_sample = False
            observation = self.session.observation(0, 0, now)
        else:
            delta = now - self.last_sample_at
            gap = delta > self.stale_timeout
            observation = self.session.observation(now - self.started_at, 0 if gap else delta, now)
            if gap:
                observation = replace(observation, speed_kmh=None)
        self.last_sample_at = now
        self.next_sample_at = now + self.interval
        return observation

    def stop(self) -> None:
        self.stop_event.set()
