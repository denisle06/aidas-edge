"""Synthetic driving incidents for exercising the platform ingestion contract.

These are scenario records, never camera detections or measured road hazards.
They are generated only for simulator trips and retain source='simulator'.
"""
import uuid
import random

from ..fatigue_score import risk_level, score_at, transition_score
from .source import utc_iso


SCENARIOS = (
    (5, "vehicle_control", "acceleration"),
    (10, "speed_management", "speeding"),
    (15, "vehicle_control", "deceleration"),
    (20, "road_sharing", "tailgating"),
    (25, "road_sharing", "lane_discipline"),
    (30, "road_sharing", "forward_collision_avoidance"),
    (35, "road_sharing", "vulnerable_road_user_collision_avoidance"),
    (40, "vehicle_control", "steering"),
    (45, "health", "fatigue"),
    (50, "health", "distraction"),
)

# Three extra yawns in the opening minute exercise the local high-risk alert.
OPENING_YAWNS = tuple((second, "health", "fatigue") for second in (9, 21, 33))

# Rates are events per 100 km, spanning the server's good/moderate thresholds.
# Speed/GPS/distance generation is independent and remains unchanged.
RATE_RANGES = {
    'speeding':(2,10),'tailgating':(1,6),
    'acceleration':(5,25),'deceleration':(5,25),
    'lane_discipline':(1,10),'forward_collision_avoidance':(.5,4),
    'vulnerable_road_user_collision_avoidance':(.2,2),'steering':(2,16),
}


class ScenarioEvents:
    def __init__(self, repository, publish):
        self.repository = repository
        self.publish = publish
        self._trip_uuid = None
        self._emitted = set()
        self._counts = {}
        self.target_rates = {}
        self._fatigue_state = None

    def fatigue_snapshot(self, trip_uuid, now):
        state = self._fatigue_state if self._trip_uuid == trip_uuid else None
        score = score_at(state, now.timestamp()) if state else None
        return {
            "fatigue_risk_score": score,
            "fatigue_risk_level": risk_level(score) if score is not None else "unknown",
            "fatigue_risk_source": "simulator",
        }

    def process(self, trip_uuid, elapsed, observation, include_health=True):
        if observation.source != "simulator" or observation.speed_kmh is None:
            return
        if trip_uuid != self._trip_uuid:
            self._trip_uuid, self._emitted = trip_uuid, set()
            self._fatigue_state = None
            rng = random.Random(int(uuid.UUID(trip_uuid)))
            self.target_rates = {name:rng.uniform(*bounds) for name,bounds in RATE_RANGES.items()}
            self._counts = {name:0 for name in RATE_RANGES}
            with self.repository.database.connection() as conn:
                for row in conn.execute("SELECT subparam,COUNT(*) AS n FROM events WHERE trip_uuid=? AND source='simulator' GROUP BY subparam",(trip_uuid,)):
                    if row['subparam'] in self._counts:
                        self._counts[row['subparam']] = row['n']
        trip = self.repository.get_trip(trip_uuid)
        distance = max(0,float(trip['distance_km'])) if trip else 0
        # Do not replay old incidents after a sampling gap or restart.
        cycle = int(elapsed // 60)
        simulated_state = "awake"
        scenarios = SCENARIOS + OPENING_YAWNS if cycle == 0 else SCENARIOS
        for offset, param, subparam in scenarios:
            if param == "health" and not include_health:
                continue
            slot = cycle * 60 + offset
            if param == 'health':
                if not slot <= elapsed < slot+3:
                    continue
                if subparam == "fatigue":
                    simulated_state = "fatigued"
                identity = (slot, subparam)
                if identity in self._emitted:
                    continue
            else:
                desired = int(distance*self.target_rates[subparam]/100)
                # Exercise every server metric once on a short demonstration drive.
                # Later incidents use distance, with the opening incidents counted.
                if cycle == 0 and offset <= elapsed < offset + 3 and distance > 0:
                    desired = max(desired, 1)
                if self._counts[subparam] >= desired:
                    continue
                identity = (self._counts[subparam],subparam)
            timestamp = utc_iso(observation.ts)
            event_id = str(uuid.uuid5(uuid.UUID(trip_uuid), f"bounded-simulation:{identity[0]}:{subparam}"))
            detail = {"fatigue": "yawning", "distraction": "distraction"}.get(
                subparam, f"simulated_{subparam}",
            )
            severity = 1 + (cycle + offset // 5) % 3
            event = {
                "event_id": event_id, "trip_uuid": trip_uuid,
                "ts": timestamp, "end_time": timestamp,
                "param": param, "subparam": subparam, "detail": detail,
                "severity": severity, "duration_seconds": 0,
                "confidence": None, "lat": observation.lat, "lon": observation.lon,
                "model_name": None, "model_version": None,
                "source": "simulator", "truncated": False,
            }
            self.repository.insert_event(event)
            self._emitted.add(identity)
            if subparam in self._counts:
                self._counts[subparam] += 1
            self.publish("ai.event", {
                **event, "type": f"{param}.{subparam}",
            })
        if not include_health:
            self._fatigue_state = None
        elif self._fatigue_state is None or self._fatigue_state["state"] != simulated_state:
            self._fatigue_state = {
                "score": transition_score(self._fatigue_state, simulated_state, observation.ts),
                "state": simulated_state,
                "state_since": utc_iso(observation.ts),
            }
