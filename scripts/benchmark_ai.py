"""Compare CPU thread settings with both real models and a synthetic face crop.

The fixed crop measures compute time; it does not measure detection accuracy.
"""
import sys
import time
from dataclasses import replace
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path.cwd()))
import numpy as np
from app.config import load_settings
from app.services.inference import InferenceEngine
from app.services.camera import Frame


class FixedFace:
    def setInputSize(self,size):
        pass

    def detect(self,frame):
        face = np.zeros((1,15),dtype=np.float32)
        face[0,:4] = [160,50,220,250]
        face[0,-1] = .99
        return 1,face


for threads in (1,2,4):
    engine = InferenceEngine(replace(load_settings(),inference_threads=threads),face_detector_factory=lambda *_:FixedFace())
    assert engine.initialize()['model_status']=='available'
    engine._camera = SimpleNamespace(_browser_mode=True)
    image = np.zeros((360,640,3),dtype=np.uint8)
    samples=[]
    for index in range(14):
        started=time.perf_counter()
        result=engine.process(Frame(index,datetime.now(timezone.utc),time.monotonic(),image))
        if index>=4:
            samples.append((time.perf_counter()-started)*1000)
    mean=sum(samples)/len(samples)
    print(f'threads={threads}: both models {mean:.1f} ms/frame, compute ceiling {1000/mean:.1f} FPS',flush=True)
