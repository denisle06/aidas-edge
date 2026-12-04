from __future__ import annotations

import argparse
import hashlib
import json
import random
import uuid
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from ..config import load_settings
from ..runtime_lock import RuntimeLock
from ..services.telemetry.simulator import Route, SimulatorSession
from ..services.telemetry.source import utc_iso
from ..storage.database import Database
from ..storage.repository import ConflictError, Repository


TRIP_NAMESPACE = uuid.UUID("6b26d80e-8b43-4f37-a2d1-57bd9e41b2ad")
SLOTS_UTC = (time(8), time(15), time(11), time(18))


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed deterministic simulated historical trips into the Edge DB")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--trips-per-day", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--through-date", type=date.fromisoformat)
    parser.add_argument("--with-events", action="store_true")
    parser.add_argument("--config")
    args = parser.parse_args()
    if not 1 <= args.days <= 30:
        parser.error("--days must be between 1 and 30")
    if not 1 <= args.trips_per_day <= 4:
        parser.error("--trips-per-day must be between 1 and 4")
    today = datetime.now(timezone.utc).date()
    if args.through_date and args.through_date >= today:
        parser.error("--through-date must be before today (UTC)")
    return args


def _trip_records(settings, route: Route, day: date, slot: time, seed: int, with_events: bool):
    start = datetime.combine(day, slot, tzinfo=timezone.utc)
    identity = f"{settings.device_id}|{settings.driver_id}|{day.isoformat()}|{slot.isoformat()}|{seed}"
    trip_uuid = str(uuid.uuid5(TRIP_NAMESPACE, identity))
    duration_seed = int(hashlib.sha256(f"{seed}|{identity}".encode()).hexdigest()[:16], 16)
    duration_seconds = random.Random(duration_seed).randint(15, 60) * 60
    signature_data = {
        "identity": identity, "duration_seconds": duration_seconds, "route_id": route.route_id,
        "max_speed_kmh": settings.max_speed_kmh, "with_events": with_events,
    }
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    session = SimulatorSession(route, settings.max_speed_kmh)
    samples = []
    previous_speed = None
    for index in range(duration_seconds + 1):
        observation = session.observation(index, 0 if index == 0 else 1, float(index))
        ts = utc_iso(start + timedelta(seconds=index))
        speed = observation.speed_kmh
        accel_g = None if previous_speed is None else ((speed - previous_speed) / 3.6) / 9.80665
        samples.append({
            "sample_id": str(uuid.uuid5(uuid.UUID(trip_uuid), f"sample:{index}")),
            "ts": ts, "lat": observation.lat, "lon": observation.lon,
            "speed_kmh": speed, "heading": observation.heading, "accel_g": accel_g,
        })
        previous_speed = speed

    events = []
    if with_events:
        for index, fraction, subparam, detail, severity, event_duration in (
            (0, 0.33, "fatigue", "eyes_closed", 2, 4.0),
            (1, 0.68, "distraction", "distraction", 2, 3.0),
        ):
            sample_index = min(duration_seconds, int(duration_seconds * fraction))
            sample = samples[sample_index]
            event_start = start + timedelta(seconds=sample_index)
            event_end = min(start + timedelta(seconds=duration_seconds), event_start + timedelta(seconds=event_duration))
            events.append({
                "event_id": str(uuid.uuid5(uuid.UUID(trip_uuid), f"event:{index}")),
                "ts": utc_iso(event_start), "end_time": utc_iso(event_end), "param": "health",
                "subparam": subparam, "detail": detail, "severity": severity,
                "duration_seconds": (event_end - event_start).total_seconds(),
                "lat": sample["lat"], "lon": sample["lon"],
            })

    trip = {
        "trip_uuid": trip_uuid, "driver_id": settings.driver_id, "device_id": settings.device_id,
        "start_time": utc_iso(start), "end_time": utc_iso(start + timedelta(seconds=duration_seconds)),
        "duration_seconds": duration_seconds, "updated_at": utc_iso(datetime.now(timezone.utc)),
        "seed_signature": signature,
    }
    return trip, samples, events


def main() -> int:
    args = _args()
    settings = load_settings(args.config)
    through = args.through_date or (datetime.now(timezone.utc).date() - timedelta(days=1))
    start_day = through - timedelta(days=args.days - 1)
    route = Route.load(settings.route_file)
    lock = RuntimeLock(settings.data_dir)
    try:
        lock.acquire()
    except RuntimeError as error:
        raise SystemExit(str(error)) from error

    inserted_trips = skipped_trips = inserted_samples = inserted_events = skipped_samples = skipped_events = 0
    try:
        database = Database(settings.data_dir / "edge.db", Path(__file__).parents[1] / "storage" / "schema.sql")
        database.initialize()
        repository = Repository(database)
        day = start_day
        while day <= through:
            for slot in SLOTS_UTC[:args.trips_per_day]:
                trip, samples, events = _trip_records(settings, route, day, slot, args.seed, args.with_events)
                try:
                    inserted, sample_count, event_count = repository.insert_seeded_trip(trip, samples, events)
                except ConflictError as error:
                    raise SystemExit(str(error)) from error
                if inserted:
                    inserted_trips += 1
                    inserted_samples += sample_count
                    inserted_events += event_count
                else:
                    skipped_trips += 1
                    skipped_samples += sample_count
                    skipped_events += event_count
            day += timedelta(days=1)
    finally:
        lock.release()

    print(
        f"Inserted trips: {inserted_trips}; skipped trips: {skipped_trips}; "
        f"samples inserted/skipped: {inserted_samples}/{skipped_samples}; "
        f"events inserted/skipped: {inserted_events}/{skipped_events}; "
        f"window: {start_day.isoformat()} through {through.isoformat()} UTC"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
