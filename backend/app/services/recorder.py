from __future__ import annotations

import hashlib
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..storage.repository import Repository
from .camera import CameraManager, Frame
from .telemetry.source import utc_iso


logger = logging.getLogger(__name__)


@dataclass
class _Segment:
    segment_id: str
    trip_uuid: str
    started_at: datetime
    started_monotonic: float
    partial_path: Path
    final_path: Path
    process: Any
    last_frame_at: datetime


class VideoRecorder:
    def __init__(
        self,
        settings: Any,
        camera: CameraManager,
        repository: Repository,
        process_factory: Callable[..., Any] = subprocess.Popen,
        free_bytes: Callable[[Path], int] | None = None,
        on_log: Callable[[str, str, str | None], None] | None = None,
    ):
        self.settings = settings
        self.camera = camera
        self.repository = repository
        self.process_factory = process_factory
        self.free_bytes = free_bytes or (lambda path: shutil.disk_usage(path).free)
        self.on_log = on_log
        self.root = settings.data_dir / "videos"
        self._queue: queue.Queue[Frame] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._trip_uuid: str | None = None
        self._status = "idle"
        self._error: str | None = None
        self._segments_finalized = 0
        self._current: _Segment | None = None
        self._cutoff_at: datetime | None = None

    def start_trip(self, trip_uuid: str) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                if self._trip_uuid == trip_uuid:
                    return
                raise RuntimeError("A video recording is already active for another trip")
            self.root.mkdir(parents=True, exist_ok=True)
            self._queue = queue.Queue(maxsize=self.settings.camera_recording_queue_size)
            self._trip_uuid = trip_uuid
            self._status = "waiting_for_frames"
            self._error = None
            self._segments_finalized = 0
            self._cutoff_at = None
            self._stop.clear()
            self.camera.set_recording_queue(self._queue)
            self._thread = threading.Thread(target=self._record_loop, name="edge-video-recorder", daemon=True)
            self._thread.start()
        self._log("INFO", "Video recording started", trip_uuid)

    def stop_trip(self, trip_uuid: str | None = None, cutoff_at: datetime | None = None) -> None:
        with self._lock:
            if self._trip_uuid is None or (trip_uuid and self._trip_uuid != trip_uuid):
                return
            self.camera.set_recording_queue(None)
            self._status = "finalizing"
            self._cutoff_at = cutoff_at
            self._stop.set()
            recording_trip = self._trip_uuid
        self._log("INFO", "Video recording finalizing", recording_trip)

    def stop(self) -> None:
        self.stop_trip()

    def force_stop(self) -> None:
        self.camera.set_recording_queue(None)
        self._stop.set()
        segment = self._current
        if segment is not None:
            try:
                segment.process.kill()
            except Exception:
                pass

    @property
    def worker_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self._status,
                "trip_uuid": self._trip_uuid,
                "segments_finalized": self._segments_finalized,
                "error": self._error,
            }

    def _record_loop(self) -> None:
        trip_uuid = self._trip_uuid
        assert trip_uuid is not None and self._queue is not None
        failed = False
        last_disk_check = 0.0
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    frame = self._queue.get(timeout=0.1)
                except queue.Empty:
                    camera_status = self.camera.status().get("status")
                    if camera_status != "available":
                        with self._lock:
                            self._status = "degraded" if self._current else "waiting_for_camera"
                    continue
                if self._cutoff_at and frame.captured_at > self._cutoff_at:
                    continue
                if self._current and frame.monotonic_time - self._current.started_monotonic >= self.settings.recording_segment_seconds:
                    self._finish_segment()
                if self._current is None:
                    self._current = self._open_segment(trip_uuid, frame)
                if self._current is None:
                    failed = True
                    break
                if time.monotonic() - last_disk_check >= 1:
                    if self.free_bytes(self.root) <= self.settings.recording_disk_reserve_bytes:
                        raise OSError("insufficient_disk_space")
                    last_disk_check = time.monotonic()
                self._current.process.stdin.write(frame.pixels.tobytes())
                self._current.last_frame_at = frame.captured_at
                with self._lock:
                    self._status = "recording"
            self._finish_segment()
            failed = failed or self._error is not None
        except Exception as error:
            failed = True
            self._error = "insufficient_disk_space" if str(error) == "insufficient_disk_space" else f"recording_failed:{type(error).__name__}"
            logger.exception("Video recording failed")
            self._log("ERROR", f"Video recording failed: {self._error}", trip_uuid)
            self._fail_segment()
        finally:
            self.camera.set_recording_queue(None)
            with self._lock:
                self._status = "error" if failed else "idle"
                self._trip_uuid = None
                self._queue = None
                self._current = None

    def _open_segment(self, trip_uuid: str, frame: Frame) -> _Segment | None:
        segment_id = str(uuid.uuid4())
        partial = self.root / f"{segment_id}.partial.mp4"
        final = self.root / f"{segment_id}.mp4"
        try:
            if self.free_bytes(self.root) <= self.settings.recording_disk_reserve_bytes:
                raise OSError("insufficient_disk_space")
            source = self.camera.status()["source"]
            self.repository.create_video_segment(
                segment_id, trip_uuid, utc_iso(frame.captured_at), str(partial), source,
            )
            height, width = frame.pixels.shape[:2]
            camera_fps = self.camera.status().get("negotiated_fps")
            if not camera_fps or not 1 <= float(camera_fps) <= 120:
                camera_fps = self.settings.camera_fps
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}",
                "-r", str(camera_fps), "-i", "pipe:0", "-an",
                "-c:v", "libx264", "-b:v", str(self.settings.recording_bitrate_bps),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial),
            ]
            process = self.process_factory(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return _Segment(
                segment_id, trip_uuid, frame.captured_at, frame.monotonic_time,
                partial, final, process, frame.captured_at,
            )
        except Exception as error:
            self.repository.mark_video_segment_corrupt(
                segment_id, utc_iso(frame.captured_at), str(partial),
                partial.stat().st_size if partial.exists() else 0,
            )
            self._error = "insufficient_disk_space" if str(error) == "insufficient_disk_space" else f"recording_start_failed:{type(error).__name__}"
            self._log("ERROR", f"Video segment could not start: {self._error}", trip_uuid)
            return None

    def _finish_segment(self) -> None:
        segment, self._current = self._current, None
        if segment is None:
            return
        try:
            if segment.process.stdin:
                segment.process.stdin.close()
            return_code = segment.process.wait(timeout=20)
            if return_code != 0 or not segment.partial_path.is_file() or segment.partial_path.stat().st_size <= 0:
                raise RuntimeError("ffmpeg_finalize_failed")
            os.replace(segment.partial_path, segment.final_path)
            size_bytes = segment.final_path.stat().st_size
            checksum = hashlib.sha256()
            with segment.final_path.open("rb") as video_file:
                for block in iter(lambda: video_file.read(1024 * 1024), b""):
                    checksum.update(block)
            self.repository.finalize_video_segment(
                segment.segment_id, utc_iso(segment.last_frame_at), str(segment.final_path), size_bytes, checksum.hexdigest(),
            )
            with self._lock:
                self._segments_finalized += 1
            self._log("INFO", "Video segment finalized", segment.trip_uuid)
        except Exception as error:
            if not segment.final_path.exists():
                size = segment.partial_path.stat().st_size if segment.partial_path.exists() else 0
                self.repository.fail_video_segment(
                    segment.segment_id, utc_iso(segment.last_frame_at), str(segment.partial_path), size,
                )
            self._error = f"recording_finalize_failed:{type(error).__name__}"
            self._log("ERROR", f"Video segment finalization failed: {type(error).__name__}", segment.trip_uuid)

    def _fail_segment(self) -> None:
        segment, self._current = self._current, None
        if segment is None:
            return
        try:
            if segment.process.stdin and not segment.process.stdin.closed:
                segment.process.stdin.close()
            segment.process.wait(timeout=5)
        except Exception:
            try:
                segment.process.kill()
            except Exception:
                pass
        size = segment.partial_path.stat().st_size if segment.partial_path.exists() else 0
        self.repository.fail_video_segment(
            segment.segment_id, utc_iso(segment.last_frame_at), str(segment.partial_path), size,
        )

    def recover_open_segments(self) -> int:
        recovered = 0
        for row in self.repository.open_video_segments():
            partial = Path(row["file_path"])
            final = partial.with_name(partial.name.removesuffix(".partial.mp4") + ".mp4")
            if final.is_file():
                stat = final.stat()
                ended_at = utc_iso(datetime.fromtimestamp(stat.st_mtime, timezone.utc))
                digest = hashlib.sha256()
                with final.open("rb") as video_file:
                    for block in iter(lambda: video_file.read(1024 * 1024), b""):
                        digest.update(block)
                self.repository.finalize_video_segment(
                    row["segment_id"], ended_at, str(final), stat.st_size, digest.hexdigest(),
                )
            else:
                path = partial if partial.exists() else final
                ended = partial.stat().st_mtime if partial.exists() else time.time()
                self.repository.mark_video_segment_corrupt(
                    row["segment_id"], utc_iso(datetime.fromtimestamp(ended, timezone.utc)),
                    str(path), partial.stat().st_size if partial.exists() else 0,
                )
            recovered += 1
        return recovered

    def _log(self, level: str, message: str, trip_uuid: str | None) -> None:
        if self.on_log:
            self.on_log(level, message, trip_uuid)
