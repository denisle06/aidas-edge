from __future__ import annotations

import importlib
import logging
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    sequence: int
    captured_at: datetime
    monotonic_time: float
    pixels: Any
    jpeg: bytes | None = None


class CameraManager:
    """Owns the only capture handle and publishes bounded frame views."""

    def __init__(
        self,
        settings: Any,
        capture_factory: Callable[[int | str], Any] | None = None,
        jpeg_encoder: Callable[[Any], bytes | None] | None = None,
        on_log: Callable[[str, str], None] | None = None,
    ):
        self.settings = settings
        self._using_default_factory = capture_factory is None
        self.capture_factory = capture_factory or self._open_capture
        self.jpeg_encoder = jpeg_encoder or self._encode_jpeg
        self.on_log = on_log
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: Frame | None = None
        self._recording_queue: queue.Queue[Frame] | None = None
        self._sequence = 0
        self._status = "stopped"
        self._reason: str | None = None
        self._dropped_frames = 0
        self._recent_frames: deque[float] = deque(maxlen=60)
        self._source_opened_at: float | None = None
        self._negotiated: dict[str, float | None] = {"width": None, "height": None, "fps": None}
        self._last_logged_unavailable_reason: str | None = None
        self._browser_mode = False

    def enable_browser(self):
        self.stop()
        if self.worker_alive:
            raise ValueError("Physical camera is still stopping; retry enabling browser camera")
        self._browser_mode = True
        self._stop.clear()
        self._set_status("connecting")

    def submit_browser_frame(self, pixels, jpeg):
        if not self._browser_mode:
            raise ValueError("Enable the browser camera before sending frames")
        with self._condition:
            self._sequence += 1
            now = time.monotonic()
            frame = Frame(self._sequence,datetime.now(timezone.utc),now,pixels,jpeg)
            self._latest = frame
            self._recent_frames.append(now)
            self._negotiated = {"width":float(pixels.shape[1]),"height":float(pixels.shape[0]),"fps":20.0}
            recording_queue = self._recording_queue
            self._condition.notify_all()
        self._set_status("available")
        if recording_queue is not None:
            try:
                recording_queue.put_nowait(frame)
            except queue.Full:
                self._dropped_frames += 1
        return frame.sequence

    def _open_capture(self, source: int | str):
        if source == "simulator":
            from .synthetic_camera import SyntheticCapture
            return SyntheticCapture(self.settings.camera_width, self.settings.camera_height, self.settings.camera_fps)
        cv2 = importlib.import_module("cv2")
        return cv2.VideoCapture(source)

    @staticmethod
    def _encode_jpeg(pixels: Any) -> bytes | None:
        cv2 = importlib.import_module("cv2")
        encoded, buffer = cv2.imencode(".jpg", pixels)
        return buffer.tobytes() if encoded else None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._set_status("connecting")
        self._thread = threading.Thread(target=self._capture_loop, name="edge-camera", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread:
            self._thread.join(timeout=max(0.0, timeout))
        if self._thread and self._thread.is_alive():
            self._set_status("unavailable", "capture_shutdown_timeout")
        elif self._status != "unavailable":
            self._set_status("stopped")

    @property
    def worker_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def set_recording_queue(self, recording_queue: queue.Queue[Frame] | None) -> None:
        with self._condition:
            self._recording_queue = recording_queue

    def latest_frame(self) -> Frame | None:
        with self._condition:
            return self._latest

    def wait_for_frame(self, after_sequence: int = 0, timeout: float = 1.0) -> Frame | None:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while not self._stop.is_set():
                if self._latest and self._latest.sequence > after_sequence:
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return None

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._condition:
            status, reason = self._status, self._reason
            latest = self._latest
            recent = list(self._recent_frames)
            dropped = self._dropped_frames
            negotiated = dict(self._negotiated)
        stale_after = getattr(self.settings, "camera_stale_timeout_seconds", 3.0)
        if latest and now - latest.monotonic_time > stale_after and status == "available":
            status, reason = "unavailable", "frame_stale"
        fps = None
        if len(recent) >= 2 and recent[-1] > recent[0]:
            fps = (len(recent) - 1) / (recent[-1] - recent[0])
        return {
            "status": status,
            "unavailable_reason": reason,
            "source": self._source_kind(),
            "frame_sequence": latest.sequence if latest else None,
            "captured_fps": fps,
            "recording_dropped_frames": dropped,
            "negotiated_width": negotiated["width"],
            "negotiated_height": negotiated["height"],
            "negotiated_fps": negotiated["fps"],
        }

    def _source_kind(self) -> str:
        if self._browser_mode:
            return "browser-camera"
        source = self.settings.camera_source
        if source == "simulator":
            return "simulator"
        if isinstance(source, int) or (isinstance(source, str) and source.startswith("/dev/video")):
            return "camera"
        return "replay"

    def _set_status(self, status: str, reason: str | None = None) -> None:
        changed = False
        with self._condition:
            changed = (self._status, self._reason) != (status, reason)
            self._status, self._reason = status, reason
            self._condition.notify_all()
        if not changed or not self.on_log:
            return
        if status == "available":
            self._last_logged_unavailable_reason = None
            self.on_log("INFO", "Camera available")
        elif status == "unavailable" and reason != self._last_logged_unavailable_reason:
            self._last_logged_unavailable_reason = reason
            self.on_log("WARNING", f"Camera unavailable: {reason or 'unknown'}")

    def _capture_loop(self) -> None:
        is_file = isinstance(self.settings.camera_source, str) and Path(self.settings.camera_source).suffix != ""
        if is_file and not Path(self.settings.camera_source).is_file():
            self._set_status("unavailable", "source_file_missing")
            return
        cv2 = None
        try:
            cv2 = importlib.import_module("cv2")
        except ImportError:
            if self._using_default_factory:
                self._set_status("unavailable", "opencv_unavailable")
                return

        while not self._stop.is_set():
            capture = None
            try:
                looping_file = is_file and getattr(self.settings, "camera_loop_file", False)
                if not (looping_file and self.latest_frame()):
                    self._set_status("connecting")
                capture = self.capture_factory(self.settings.camera_source)
                if not capture.isOpened():
                    capture.release()
                    capture = None
                    self._set_status("unavailable", "source_open_failed")
                    if is_file and not getattr(self.settings, "camera_loop_file", False):
                        return
                    if self._stop.wait(max(0.01, self.settings.camera_reconnect_seconds)):
                        return
                    continue
                properties = {
                    "width": getattr(cv2, "CAP_PROP_FRAME_WIDTH", 3) if cv2 else 3,
                    "height": getattr(cv2, "CAP_PROP_FRAME_HEIGHT", 4) if cv2 else 4,
                    "fps": getattr(cv2, "CAP_PROP_FPS", 5) if cv2 else 5,
                }
                if hasattr(capture, "set"):
                    capture.set(properties["width"], self.settings.camera_width)
                    capture.set(properties["height"], self.settings.camera_height)
                    capture.set(properties["fps"], self.settings.camera_fps)
                negotiated = {
                    name: capture.get(prop) if hasattr(capture, "get") else None
                    for name, prop in properties.items()
                }
                self._negotiated = {
                    name: float(value) if value is not None and math.isfinite(float(value)) and float(value) > 0 else None
                    for name, value in negotiated.items()
                }
                fps_prop = getattr(cv2, "CAP_PROP_FPS", 5) if cv2 else 5
                source_fps = float(capture.get(fps_prop) or 0)
                if not 1 <= source_fps <= 120:
                    source_fps = float(self.settings.camera_fps)
                self._set_status("connecting")
                next_due = time.monotonic()
                while not self._stop.is_set():
                    started = time.monotonic()
                    ok, pixels = capture.read()
                    if not ok or pixels is None:
                        if not looping_file:
                            self._set_status("unavailable", "source_eof" if is_file else "capture_failed")
                        break
                    captured_monotonic = time.monotonic()
                    captured_at = datetime.now(timezone.utc)
                    jpeg = None
                    try:
                        jpeg = self.jpeg_encoder(pixels)
                    except Exception:
                        logger.debug("Camera preview JPEG encoding failed", exc_info=True)
                    with self._condition:
                        self._sequence += 1
                        frame = Frame(self._sequence, captured_at, captured_monotonic, pixels, jpeg)
                        self._latest = frame
                        self._recent_frames.append(captured_monotonic)
                        recording_queue = self._recording_queue
                        self._condition.notify_all()
                    self._set_status("available")
                    if recording_queue is not None:
                        try:
                            recording_queue.put_nowait(frame)
                        except queue.Full:
                            with self._condition:
                                self._dropped_frames += 1
                    if is_file:
                        next_due += 1.0 / source_fps
                        if self._stop.wait(max(0, next_due - time.monotonic())):
                            break
                    elif time.monotonic() - started > 1.0:
                        logger.warning("Camera read exceeded one second")
                if self._stop.is_set():
                    break
                if is_file and not getattr(self.settings, "camera_loop_file", False):
                    break
            except Exception as error:
                logger.exception("Camera capture failed")
                self._set_status("unavailable", f"capture_error:{type(error).__name__}")
                if self.on_log:
                    self.on_log("ERROR", f"Camera capture failed: {type(error).__name__}")
            finally:
                if capture is not None:
                    try:
                        capture.release()
                    except Exception:
                        logger.debug("Camera release failed", exc_info=True)
            if not self._stop.is_set():
                if not (is_file and getattr(self.settings, "camera_loop_file", False)):
                    self._stop.wait(max(0.01, self.settings.camera_reconnect_seconds))
        if self._status not in {"unavailable"}:
            self._set_status("stopped")
