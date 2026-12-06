from dataclasses import replace
from datetime import datetime,timezone

import cv2
import httpx
import numpy as np
import pytest

from app import main
from app.config import load_settings
from app.runtime import Runtime
from app.services.inference import InferenceResult


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.mark.anyio
async def test_browser_capture_immediate_driver_events_and_final_snapshot(tmp_path,monkeypatch):
    settings = replace(load_settings(),data_dir=tmp_path,platform_base_url=None)
    runtime = Runtime(settings)
    runtime.start()
    monkeypatch.setattr(main.app.state,'runtime',runtime,raising=False)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),base_url='http://test') as api:
            started = await api.post('/api/trips/start',json={'request_id':'camera-start','driver_id':'D001'})
            assert started.status_code == 200
            trip_id = started.json()['trip_uuid']
            assert (await api.post('/api/camera/browser/start')).status_code == 200
            _,jpeg = cv2.imencode('.jpg',np.zeros((360,640,3),dtype=np.uint8))
            frame = await api.post('/api/camera/browser/frame',content=jpeg.tobytes(),headers={'Content-Type':'image/jpeg'})
            assert frame.status_code == 200
            assert runtime.camera.status()['source'] == 'browser-camera'
            runtime._on_inference_result(InferenceResult(1,datetime.now(timezone.utc),[],1,drowsiness_state='yawn',drowsiness_confidence=.9))
            logs = (await api.get('/api/ai/events',params={'trip_uuid':trip_id})).json()['items']
            assert len(logs)==1 and logs[0]['message']=='yawning' and logs[0]['driver_id']=='D001'
            ended = await api.post('/api/trips/end',json={'trip_uuid':trip_id,'request_id':'camera-end'})
            assert ended.status_code == 200 and ended.json()['status']=='completed'
            with runtime.database.connection() as conn:
                import json
                payload = json.loads(conn.execute('SELECT payload FROM live_dms_outbox').fetchone()[0])
                assert payload['trip']['status']=='completed'
                assert payload['trip']['short_id']=='D001'
                assert payload['events'][0]['finalized']==1
            metrics = (await api.get(f'/api/trips/{trip_id}/metrics')).json()
            assert metrics['yawns']==1
    finally:
        await runtime.stop()
