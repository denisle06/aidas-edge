from __future__ import annotations

import queue
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from app.services.camera import Frame
from app.services.recorder import VideoRecorder
from app.storage.database import Database
from app.storage.repository import Repository


class Pixels:
    shape = (2, 2, 3)

    def tobytes(self):
        return b"\x01" * 12


class FakeCamera:
    def __init__(self):
        self.recording_queue = None

    def set_recording_queue(self, recording_queue):
        self.recording_queue = recording_queue

    def status(self):
        return {"source": "replay"}

    def send(self, frame):
        self.recording_queue.put_nowait(frame)


class FakeStdin:
    def __init__(self, path):
        self.path = Path(path)
        self.data = bytearray()
        self.closed = False

    def write(self, payload):
        self.data.extend(payload)

    def close(self):
        if not self.closed:
            self.path.write_bytes(self.data)
            self.closed = True


class FakeProcess:
    def __init__(self, command, **_kwargs):
        self.stdin = FakeStdin(command[-1])

    def wait(self, timeout=None):
        self.stdin.close()
        return 0


def make_context(tmp_path, free_bytes=lambda _path: 100_000):
    database = Database(tmp_path / "edge.db", Path(__file__).parents[1] / "app/storage/schema.sql")
    database.initialize()
    repository = Repository(database)
    trip, _ = repository.start_trip("video-trip", "driver", "device", "simulator")
    camera = FakeCamera()
    settings = SimpleNamespace(
        data_dir=tmp_path, camera_recording_queue_size=8, camera_fps=10,
        recording_segment_seconds=2, recording_bitrate_bps=100_000,
        recording_disk_reserve_bytes=0,
    )
    recorder = VideoRecorder(settings, camera, repository, FakeProcess, free_bytes)
    return recorder, camera, repository, trip["trip_uuid"]


def wait_for_recorder(recorder):
    deadline = time.monotonic() + 3
    while recorder.worker_alive and time.monotonic() < deadline:
        time.sleep(0.01)
    assert recorder.worker_alive is False


def test_recorder_rotates_bounded_trip_scoped_segments_and_persists_metadata(tmp_path):
    recorder, camera, repository, trip_uuid = make_context(tmp_path)
    start = datetime.now(timezone.utc)
    recorder.start_trip(trip_uuid)
    for index in range(5):
        camera.send(Frame(index + 1, start + timedelta(seconds=index), float(index), Pixels(), None))
    recorder.stop_trip(trip_uuid, start + timedelta(seconds=4))
    wait_for_recorder(recorder)

    segments = repository.list_videos(trip_uuid)["segments"]
    assert len(segments) == 3
    assert all(segment["availability"] == "available" for segment in segments)
    with repository.database.connection() as connection:
        rows = connection.execute(
            "SELECT * FROM video_segments WHERE trip_uuid=? ORDER BY start_time", (trip_uuid,),
        ).fetchall()
    assert all(row["recording_state"] == "finalized" and row["sha256"] for row in rows)
    assert all(Path(row["file_path"]).suffix == ".mp4" for row in rows)
    assert recorder.status()["status"] == "idle"


def test_recorder_stops_cleanly_when_disk_reserve_is_reached(tmp_path):
    recorder, camera, repository, trip_uuid = make_context(tmp_path, free_bytes=lambda _path: 0)
    start = datetime.now(timezone.utc)
    recorder.start_trip(trip_uuid)
    camera.send(Frame(1, start, 1.0, Pixels(), None))
    deadline = time.monotonic() + 2
    while recorder.worker_alive and time.monotonic() < deadline:
        time.sleep(0.01)

    assert recorder.status()["status"] == "error"
    assert recorder.status()["error"] == "insufficient_disk_space"
    assert repository.list_videos(trip_uuid)["segments"] == []
    assert camera.recording_queue is None


def test_restart_reconciles_renamed_files_and_preserves_unfinalized_partials(tmp_path):
    recorder, _camera, repository, trip_uuid = make_context(tmp_path)
    video_root = tmp_path / "videos"
    video_root.mkdir(exist_ok=True)
    start = "2026-01-01T00:00:00Z"

    renamed_partial = video_root / "recovered.partial.mp4"
    renamed_final = video_root / "recovered.mp4"
    renamed_final.write_bytes(b"final file recovered after rename")
    repository.create_video_segment("renamed", trip_uuid, start, str(renamed_partial), "replay")

    incomplete = video_root / "incomplete.partial.mp4"
    incomplete.write_bytes(b"partial file retained")
    repository.create_video_segment("incomplete", trip_uuid, start, str(incomplete), "replay")
    assert recorder.recover_open_segments() == 2

    assert repository.get_video("renamed")["recording_state"] == "finalized"
    assert repository.get_video("renamed")["file_path"] == str(renamed_final)
    assert repository.get_video("incomplete")["recording_state"] == "corrupt"
    assert incomplete.is_file()
