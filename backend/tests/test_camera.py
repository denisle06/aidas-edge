from __future__ import annotations

import queue
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace

from app.services.camera import CameraManager


class Pixels:
    shape = (2, 2, 3)

    def __init__(self, value: int):
        self.value = value

    def tobytes(self):
        return bytes([self.value]) * 12


class FileCapture:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = 0

    def isOpened(self):
        return True

    def read(self):
        try:
            return True, next(self.frames)
        except StopIteration:
            return False, None

    def get(self, _property):
        return 30

    def release(self):
        self.released += 1


def camera_settings(source="fixture"):
    return SimpleNamespace(
        camera_source=source, camera_width=2, camera_height=2, camera_fps=30,
        camera_reconnect_seconds=0.01, camera_loop_file=False,
        camera_recording_queue_size=1, camera_stale_timeout_seconds=1,
    )


def test_camera_has_one_capture_owner_latest_frame_and_bounded_recording_queue():
    capture = FileCapture([Pixels(index) for index in range(20)])
    calls = []
    manager = CameraManager(
        camera_settings(), capture_factory=lambda source: (calls.append(source) or capture),
        jpeg_encoder=lambda _pixels: b"jpeg",
    )
    recording = queue.Queue(maxsize=1)
    manager.set_recording_queue(recording)
    manager.start()
    deadline = time.monotonic() + 1
    while manager.latest_frame() is None and time.monotonic() < deadline:
        time.sleep(0.005)
    manager.stop()

    assert calls == ["fixture"]
    assert capture.released == 1
    assert manager.latest_frame().sequence == 20
    assert recording.maxsize == 1
    assert manager.status()["recording_dropped_frames"] > 0
    assert manager.latest_frame().captured_at.tzinfo == timezone.utc


def test_camera_reports_unavailable_source_without_claiming_a_frame():
    unavailable = SimpleNamespace(
        isOpened=lambda: False,
        release=lambda: None,
    )
    manager = CameraManager(
        camera_settings("/tmp/missing-test-video.mp4"),
        capture_factory=lambda _source: unavailable,
    )
    manager.start()
    deadline = time.monotonic() + 1
    while manager.status()["status"] == "connecting" and time.monotonic() < deadline:
        time.sleep(0.005)
    status = manager.status()
    manager.stop()

    assert status["status"] == "unavailable"
    assert status["unavailable_reason"] == "source_file_missing"
    assert manager.latest_frame() is None


def test_linux_video_device_path_is_treated_as_camera_source():
    calls = []

    class StreamingCamera(FileCapture):
        def read(self):
            return (False, None) if self.released else (True, Pixels(1))

    capture = StreamingCamera([])
    manager = CameraManager(
        camera_settings("/dev/video0"),
        capture_factory=lambda source: (calls.append(source) or capture),
        jpeg_encoder=lambda _pixels: b"jpeg",
    )
    manager.start()
    deadline = time.monotonic() + 1
    while manager.latest_frame() is None and time.monotonic() < deadline:
        time.sleep(0.005)
    status = manager.status()
    manager.stop()

    assert calls == ["/dev/video0"]
    assert status["source"] == "camera"
    assert status["frame_sequence"] is not None


def test_camera_stop_joins_capture_worker_after_bounded_read():
    stopped = threading.Event()

    class BlockingCapture(FileCapture):
        def read(self):
            stopped.wait(0.1)
            return False, None

        def release(self):
            super().release()
            stopped.set()

    capture = BlockingCapture([])
    opened = threading.Event()

    def factory(_source):
        opened.set()
        return capture

    manager = CameraManager(camera_settings(), capture_factory=factory)
    manager.start()
    assert opened.wait(1)
    manager.stop(timeout=1)
    assert capture.released == 1
    assert manager.worker_alive is False


def test_camera_reopens_disconnected_source_without_overlapping_capture_owners():
    opened = threading.Event()
    active = 0
    max_active = 0
    calls = 0

    class Capture:
        def __init__(self, has_frame):
            self.has_frame = has_frame
            self.released = False

        def isOpened(self):
            return True

        def get(self, _property):
            return 30

        def read(self):
            nonlocal opened
            if self.has_frame:
                self.has_frame = False
                opened.set()
                return True, Pixels(1)
            time.sleep(0.02)
            return False, None

        def release(self):
            nonlocal active
            if not self.released:
                self.released = True
                active -= 1

    def factory(_source):
        nonlocal active, max_active, calls
        calls += 1
        active += 1
        max_active = max(max_active, active)
        return Capture(has_frame=(calls > 1))

    settings = camera_settings("webcam")
    settings.camera_reconnect_seconds = 0.01
    manager = CameraManager(settings, capture_factory=factory, jpeg_encoder=lambda _pixels: b"jpeg")
    manager.start()
    assert opened.wait(1)
    deadline = time.monotonic() + 1
    while calls < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    manager.stop()

    assert calls >= 2
    assert max_active == 1


def test_looped_video_source_remains_available_across_end_of_file(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"test source marker")
    settings = camera_settings(str(source))
    settings.camera_loop_file = True
    calls = 0
    logs = []

    def factory(_source):
        nonlocal calls
        calls += 1
        return FileCapture([Pixels(calls)])

    manager = CameraManager(
        settings, capture_factory=factory, jpeg_encoder=lambda _pixels: b"jpeg",
        on_log=lambda level, message: logs.append((level, message)),
    )
    manager.start()
    deadline = time.monotonic() + 1
    while calls < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    status = manager.status()
    manager.stop()

    assert calls >= 2
    assert status["status"] == "available"
    assert not any("source_eof" in message for _level, message in logs)
