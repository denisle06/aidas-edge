"""Native Edge event recording and driver scoring over the Edge SQLite tables."""
import json
import threading
import time
import uuid
from datetime import datetime, timezone

from .fatigue_score import score_at, risk_level, transition_score
from .telemetry.source import utc_iso


class LiveDriverMonitor:
    def __init__(self, repository, publish):
        self.repository, self.publish = repository, publish
        self._lock = threading.RLock()
        self._episodes = {}
        self._candidates = {}
        self.last_result = None
        self.last_trip = None
        self._last_queued = {}

    def _observe_state(self, conn, driver, result):
        label, confidence = result.drowsiness_state, result.drowsiness_confidence or 0
        candidate = ('awake' if label=='eyes_open' else 'fatigued') if (
            label in {'eyes_open','eyes_closed'} and confidence >= .65
            or label=='yawn' and confidence >= .60
        ) else None
        if candidate is None:
            self._candidates.pop(driver,None)
            return
        moment = result.timestamp.timestamp()
        previous = self._candidates.get(driver)
        count = previous['count']+1 if previous and previous['state']==candidate and moment-previous['time']<=3 else 1
        self._candidates[driver] = {'state':candidate,'count':count,'time':moment}
        if count != 2:
            return
        row = conn.execute('SELECT * FROM driver_monitor_state WHERE short_id=?',(driver,)).fetchone()
        if row and row['state']==candidate:
            return
        risk = transition_score(dict(row) if row else None, candidate, result.timestamp)
        stamp = result.timestamp.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        conn.execute(
            """INSERT INTO driver_monitor_state VALUES (?,'edge-dms',?,?,?,?) ON CONFLICT(short_id)
            DO UPDATE SET source=excluded.source,state=excluded.state,score=excluded.score,
            state_since=excluded.state_since,updated_at=excluded.updated_at""",
            (driver,candidate,risk,stamp,stamp),
        )
        conn.execute("INSERT INTO driver_fatigue_score_history(short_id,score,state,source,recorded_at) VALUES (?,?,?,'edge-dms',?)",(driver,risk,candidate,stamp))
        return True

    @staticmethod
    def _detections(result):
        found = set()
        confidence = result.drowsiness_confidence or 0
        if result.drowsiness_state=='eyes_closed' and confidence>=.65:
            found.add(('fatigue','eyes_closed'))
        elif result.drowsiness_state=='yawn' and confidence>=.60:
            found.add(('fatigue','yawning'))
        for detection in result.detections:
            if detection.pipeline=='behavior' and detection.confidence>=.40 and detection.class_name in {'phone','cigarette','drinking','eating','seatbelt'}:
                found.add(('distraction',detection.class_name))
        return found

    @staticmethod
    def _close(conn, episode, ended, interrupted=False):
        conn.execute('UPDATE events SET duration_seconds=?,end_time=?,finalized=1,truncated=? WHERE event_id=?',
                     (round(max(0,(ended-episode['start']).total_seconds()),2),utc_iso(ended),int(interrupted),episode['id']))

    def process(self, result, trip_uuid):
        trip = self.repository.get_trip(trip_uuid) if trip_uuid else None
        if not trip or trip['status']!='active':
            return
        messages = []
        with self._lock, self.repository.database.transaction() as conn:
            self._observe_state(conn,trip['driver_id'],result)
            detections = self._detections(result)
            tracks = self._episodes.setdefault(trip_uuid,{})
            closed = False
            for key,episode in list(tracks.items()):
                gap = (result.timestamp-episode['last']).total_seconds()>6
                if key not in detections or gap:
                    self._close(conn,episode,episode['last'] if gap else result.timestamp)
                    del tracks[key]
                    closed = True
            for subparam,detail in detections:
                key = (subparam,detail)
                if key not in tracks:
                    event_id = str(uuid.uuid4())
                    severity = 3 if detail=='eyes_closed' else 2
                    conn.execute("""INSERT INTO events(event_id,trip_uuid,ts,param,subparam,detail,severity,duration_seconds,
                                 model_name,model_version,source,finalized) VALUES (?,?,?,'health',?,?,?,0,'aidas-dms-onnx','1','edge-dms',0)""",
                                 (event_id,trip_uuid,utc_iso(result.timestamp),subparam,detail,severity))
                    tracks[key] = {'id':event_id,'start':result.timestamp,'last':result.timestamp}
                    messages.append({'event_id':event_id,'trip_uuid':trip_uuid,'driver_id':trip['driver_id'],
                                     'ts':utc_iso(result.timestamp),'type':f'health.{subparam}','detail':detail,
                                     'severity':severity,'duration_seconds':0,'source':'edge-dms','segment_id':None})
                tracks[key]['last'] = result.timestamp
            self.last_result, self.last_trip = result, trip_uuid
            if messages or closed or time.monotonic()-self._last_queued.get(trip_uuid,0)>=1:
                self._queue(conn,trip)
                self._last_queued[trip_uuid] = time.monotonic()
        for message in messages:
            self.publish('ai.event',message)

    def _queue(self, conn, trip):
        events = [dict(row) for row in conn.execute("SELECT * FROM events WHERE trip_uuid=? AND source='edge-dms' ORDER BY ts DESC LIMIT 500",(trip['trip_uuid'],))]
        now = datetime.now(timezone.utc)
        payload = {
            'device_id':trip['device_id'],'trip':{
                'trip_uuid':trip['trip_uuid'],'short_id':trip['driver_id'],'revision':trip['revision'],
                'start_time':trip['start_time'],'end_time':trip['end_time'],'distance_km':trip['distance_km'],
                'source':trip['source'],'duration_seconds':trip['duration_seconds'],'origin':trip['origin'],'status':trip['status'],
            },'events':events,
        }
        conn.execute("""INSERT INTO live_dms_outbox(trip_uuid,revision,payload,updated_at) VALUES (?,1,?,?)
                     ON CONFLICT(trip_uuid) DO UPDATE SET revision=revision+1,payload=excluded.payload,updated_at=excluded.updated_at""",
                     (trip['trip_uuid'],json.dumps(payload,allow_nan=False),utc_iso(now)))

    def queue_trip(self, trip):
        with self._lock, self.repository.database.transaction() as conn:
            self._queue(conn,trip)

    def finish_trip(self, trip_uuid, ended_at, interrupted):
        trip = self.repository.get_trip(trip_uuid)
        if not trip:
            return
        with self._lock, self.repository.database.transaction() as conn:
            self._candidates.pop(trip['driver_id'], None)
            for episode in self._episodes.pop(trip_uuid,{}).values():
                self._close(conn,episode,episode['last'],interrupted)
            self._queue(conn,trip)

    def recover(self):
        with self.repository.database.transaction() as conn:
            rows = conn.execute("SELECT DISTINCT t.trip_uuid FROM trips t JOIN events e USING(trip_uuid) WHERE t.status!='active' AND e.finalized=0").fetchall()
            for row in rows:
                conn.execute('UPDATE events SET finalized=1,truncated=1 WHERE trip_uuid=? AND finalized=0',(row['trip_uuid'],))
        for row in rows:
            self.queue_trip(self.repository.get_trip(row['trip_uuid']))

    def snapshot(self, now=None):
        trip = self.repository.current_trip()
        driver = trip['driver_id'] if trip else None
        with self.repository.database.connection() as conn:
            row = conn.execute('SELECT * FROM driver_monitor_state WHERE short_id=?',(driver,)).fetchone() if driver else None
        state = dict(row) if row else None
        now = now or datetime.now(timezone.utc)
        fresh = self.last_result and trip and self.last_trip==trip['trip_uuid'] and 0<=(now-self.last_result.timestamp).total_seconds()<=2
        score = score_at(state,now.timestamp()) if state else None
        status = ('attentive' if state['state']=='awake' else 'dangerous') if fresh and state else 'unknown'
        return {'driver_id':driver,'trip_uuid':trip['trip_uuid'] if trip else None,'driver_status':status,
                'fatigue_risk_score':score,'fatigue_risk_level':risk_level(score) if score is not None else 'unknown',
                'confidence':self.last_result.drowsiness_confidence if fresh else None,'updated_at':utc_iso(now),'source':'edge-dms'}
