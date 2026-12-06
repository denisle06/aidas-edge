"""Explicitly labeled test footage for the existing FFmpeg/S3 video path."""
import time
from datetime import datetime, timezone

import cv2
import numpy as np


class SyntheticCapture:
    def __init__(self, width=640, height=480, fps=30):
        self.width, self.height, self.fps = width, height, fps
        self.closed = False
        self.sequence = 0
        self.next_frame = time.monotonic()

    def isOpened(self):
        return not self.closed

    def set(self, prop, value):
        fields = {cv2.CAP_PROP_FRAME_WIDTH: "width", cv2.CAP_PROP_FRAME_HEIGHT: "height", cv2.CAP_PROP_FPS: "fps"}
        if prop in fields:
            setattr(self, fields[prop], int(value))
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: self.width,
            cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            cv2.CAP_PROP_FPS: self.fps,
        }.get(prop, 0)

    def read(self):
        if self.closed:
            return False, None
        time.sleep(max(0, self.next_frame - time.monotonic()))
        self.next_frame = max(self.next_frame + 1 / self.fps, time.monotonic())
        self.sequence += 1
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        image[:] = (35, 25, 20)
        lines = [
            "SIMULATED VIDEO - NO REAL CAMERA",
            "Recording / upload pipeline test",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            f"Frame {self.sequence}",
        ]
        for index, line in enumerate(lines):
            cv2.putText(image, line, (15, 40 + index * 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 1)
        cv2.circle(image, (20 + (self.sequence * 3) % max(1, self.width - 40), self.height - 50), 12, (80, 200, 80), -1)
        return True, image

    def release(self):
        self.closed = True
