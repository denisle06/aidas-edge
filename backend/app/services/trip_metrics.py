"""Equivalent default threshold metrics to AiDAS TripSafetyScoreClassifier."""
from collections import Counter
from datetime import datetime

from .fatigue_score import score_at

# name: weight, threshold incidents/100 km, saturated penalty incidents/100 km.
DRIVING_RULES = {
    'speeding':(.20,5,20), 'tailgating':(.15,3,15),
    'acceleration':(.10,15,50), 'deceleration':(.10,15,50),
    'lane_discipline':(.10,5,20), 'forward_collision_avoidance':(.20,2,10),
    'vulnerable_road_user_collision_avoidance':(.10,1,5), 'steering':(.05,10,30),
}


def trip_metrics(repo, trip_uuid):
    trip = repo.get_trip(trip_uuid)
    if not trip:
        return None
    with repo.database.connection() as conn:
        events = [dict(row) for row in conn.execute('SELECT * FROM events WHERE trip_uuid=?',(trip_uuid,))]
        row = conn.execute('SELECT * FROM driver_monitor_state WHERE short_id=?',(trip['driver_id'],)).fetchone()
        monitor = dict(row) if row else None
    counts = Counter(event['subparam'] for event in events)
    distance = trip['distance_km']
    rates = {name:round(counts[name] * 100 / distance if distance > 0 else counts[name],2) for name in DRIVING_RULES}
    penalty = sum(min(weight*100,weight*100*max(0,rates[name]-threshold)/(maximum-threshold))
                  for name,(weight,threshold,maximum) in DRIVING_RULES.items())
    safety = round(max(0,100-penalty),2)
    health = [event for event in events if event['subparam'] in {'fatigue','distraction'}]
    fatigue = sum(event['subparam']=='fatigue' for event in health)
    yawns = sum(event['detail']=='yawning' for event in health)
    distractions = sum(event['subparam']=='distraction' for event in health)
    closure_seconds = sum(event['duration_seconds'] for event in health if event['detail']=='eyes_closed')
    duration = 0
    if trip['end_time']:
        start = datetime.fromisoformat(trip['start_time'].replace('Z','+00:00')).replace(microsecond=0)
        end = datetime.fromisoformat(trip['end_time'].replace('Z','+00:00')).replace(microsecond=0)
        duration = max(0,(end-start).total_seconds())
    perclos = round(closure_seconds/duration,4) if duration else None
    summary = round(min(100,12*fatigue+6*yawns+6*distractions+40*(perclos or 0)),2) if health else None
    return {
        'trip_uuid':trip_uuid,'short_id':trip['driver_id'],'trip_distance':round(distance,3),
        'event_counts':{name:counts[name] for name in DRIVING_RULES},**rates,
        'safety_score':safety,'safety_category':next(category for minimum,category in [(90,'Excellent'),(80,'Good'),(70,'Fair'),(60,'Poor'),(0,'Critical')] if safety>=minimum),
        'fatigue_risk_score':score_at(monitor) if monitor else None,
        'trip_fatigue_score':summary,'eye_closure_seconds':closure_seconds,'yawns':yawns,
        'distractions':distractions,'perclos':perclos,'source':trip['source'],
    }
