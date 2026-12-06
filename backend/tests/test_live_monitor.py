from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.services.inference import Detection, InferenceResult
from app.services.live_monitor import LiveDriverMonitor
from app.storage.database import Database
from app.storage.repository import Repository


def context(tmp_path):
    db = Database(tmp_path / 'edge.db',Path(__file__).parents[1] / 'app/storage/schema.sql')
    db.initialize()
    repo = Repository(db)
    trip,_ = repo.start_trip('start','D001','edge-001','simulator')
    messages = []
    return repo,trip,LiveDriverMonitor(repo,lambda kind,data: messages.append((kind,data))),messages


def inference(at,label,confidence=.9):
    return InferenceResult(1,at,[Detection(0,label,confidence,[0,0,10,10],pipeline='drowsiness')],1,
                           drowsiness_state=label,drowsiness_confidence=confidence,drowsiness_face_detected=True)


def test_events_immediate_score_matches_server_and_recovery(tmp_path):
    repo,trip,monitor,messages = context(tmp_path)
    at = datetime.now(timezone.utc).replace(microsecond=0)
    monitor.process(inference(at,'eyes_closed'),trip['trip_uuid'])
    events = repo.list_events(trip['trip_uuid'],50,None)['items']
    assert len(events) == 1 and events[0]['detail'] == 'eyes_closed'
    assert len([item for item in messages if item[0]=='ai.event']) == 1
    assert monitor.snapshot(at)['fatigue_risk_score'] is None
    monitor.process(inference(at+timedelta(seconds=1),'eyes_closed'),trip['trip_uuid'])
    assert monitor.snapshot(at+timedelta(seconds=1))['fatigue_risk_score'] == 12
    monitor.process(inference(at+timedelta(seconds=2),'eyes_open'),trip['trip_uuid'])
    monitor.process(inference(at+timedelta(seconds=3),'eyes_open'),trip['trip_uuid'])
    assert monitor.snapshot(at+timedelta(seconds=33))['fatigue_risk_score'] == 7
    assert monitor.snapshot(at+timedelta(seconds=93))['fatigue_risk_score'] == 0
    assert len(repo.list_events(trip['trip_uuid'],50,None)['items']) == 1


def test_open_events_not_in_immutable_batch_and_live_outbox_is_durable(tmp_path):
    import json
    repo,trip,monitor,_ = context(tmp_path)
    at = datetime.now(timezone.utc)
    monitor.process(inference(at,'yawn'),trip['trip_uuid'])
    with repo.database.connection() as conn:
        row = conn.execute('SELECT * FROM live_dms_outbox').fetchone()
        body = json.loads(row['payload'])
        assert body['events'][0]['detail'] == 'yawning'
        assert body['events'][0]['finalized'] == 0
        assert {'state', 'history', 'fatigue_risk_score', 'scored_at'}.isdisjoint(body)
    monitor.finish_trip(trip['trip_uuid'],at+timedelta(seconds=1),False)
    with repo.database.connection() as conn:
        assert conn.execute("SELECT finalized FROM events").fetchone()[0] == 1


def test_unknown_faces_do_not_create_score_or_events(tmp_path):
    repo,trip,monitor,_ = context(tmp_path)
    monitor.process(inference(datetime.now(timezone.utc),'unknown',0),trip['trip_uuid'])
    assert monitor.snapshot()['fatigue_risk_score'] is None
    assert repo.list_events(trip['trip_uuid'],50,None)['items'] == []


def test_high_fatigue_recovers_locally_without_exporting_score(tmp_path):
    import json
    repo, trip, monitor, _ = context(tmp_path)
    at = datetime.now(timezone.utc).replace(microsecond=0)
    for seconds in range(0, 16, 4):
        for offset, label in enumerate(('eyes_closed', 'eyes_closed', 'eyes_open', 'eyes_open')):
            now = at + timedelta(seconds=seconds + offset)
            monitor.process(inference(now, label), trip['trip_uuid'])
    assert monitor.snapshot(now)['fatigue_risk_score'] == 48
    assert monitor.snapshot(now)['fatigue_risk_level'] == 'high'
    assert monitor.snapshot(now + timedelta(seconds=60))['fatigue_risk_level'] == 'moderate'
    with repo.database.connection() as conn:
        payload = json.loads(conn.execute('SELECT payload FROM live_dms_outbox').fetchone()[0])
        assert len(payload['events']) == 4
        assert {'state', 'history', 'fatigue_risk_score', 'scored_at'}.isdisjoint(payload)
