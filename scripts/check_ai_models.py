"""Load the supplied ONNX weights and smoke-test both pipelines on a blank frame."""
import sys
from pathlib import Path
from datetime import datetime, timezone
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'backend'))
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from app.config import load_settings
from app.services.inference import InferenceEngine
from app.services.camera import Frame

engine = InferenceEngine(load_settings())
status = engine.initialize()
assert status['model_status'] == 'available', status
result = engine.process(Frame(1,datetime.now(timezone.utc),time.monotonic(),np.zeros((360,640,3),dtype=np.uint8)))
assert result is not None and result.drowsiness_state == 'unknown'
for pipeline in ('behavior','drowsiness'):
    print(pipeline,status[pipeline + '_model_status'],status[pipeline + '_provider'])
print('Blank frame processed; missing face remained Unknown. This does not test detection accuracy.')
