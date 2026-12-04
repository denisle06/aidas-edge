from __future__ import annotations

import asyncio

import pytest
from app.config import PROJECT_ROOT, Settings
from app.runtime import Runtime
from app.runtime_lock import RuntimeLock


def make_settings(tmp_path, route_file):
    return Settings(
        project_root=PROJECT_ROOT, data_dir=tmp_path / "runtime", route_file=route_file,
        device_id="edge-test", driver_id="D-test", telemetry_mode="simulator",
        sample_interval_seconds=0.03, stale_timeout_seconds=0.09, max_speed_kmh=60,
        platform_base_url=None, api_key_env="AIDAS_DEVICE_API_KEY", camera_source=str(tmp_path / "camera-not-present.mp4"),
        camera_width=640, camera_height=480, camera_fps=30, model_path=None,
        model_class_map={}, server_host="127.0.0.1", server_port=8000,
    )


def test_runtime_shutdown_persists_trip_and_releases_lock(tmp_path, route_file):
    settings = make_settings(tmp_path, route_file)
    runtime = Runtime(settings)

    async def run_runtime():
        runtime.start()
        await runtime.run()
        trip = runtime.start_trip("shutdown-start", "D-test", "edge-test", "simulator")
        await asyncio.sleep(0.08)
        await runtime.stop()
        assert runtime.simulator_task.done()
        assert runtime.recorder.worker_alive is False
        assert runtime.camera.worker_alive is False
        assert runtime.inference.worker_alive is False
        return trip["trip_uuid"]

    trip_uuid = asyncio.run(run_runtime())
    check_lock = RuntimeLock(settings.data_dir)
    check_lock.acquire()
    check_lock.release()

    recovered = Runtime(settings)
    recovered.start()
    assert recovered.repository.get_trip(trip_uuid)["status"] == "interrupted"
    asyncio.run(recovered.stop())


def test_shutdown_releases_lock_if_simulator_task_failed(tmp_path, route_file):
    settings = make_settings(tmp_path, route_file)
    runtime = Runtime(settings)
    runtime.start()

    async def fail_simulator():
        raise RuntimeError("simulator failed")

    async def shutdown():
        runtime.simulator_task = asyncio.create_task(fail_simulator())
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="simulator failed"):
            await runtime.stop()

    asyncio.run(shutdown())
    check_lock = RuntimeLock(settings.data_dir)
    check_lock.acquire()
    check_lock.release()


def test_runtime_retries_video_recording_on_the_next_trip_after_an_error(tmp_path, route_file):
    runtime = Runtime(make_settings(tmp_path, route_file))
    runtime.start()
    started = []
    runtime.recorder.status = lambda: {"status": "error"}
    runtime.recorder.start_trip = lambda trip_uuid: started.append(trip_uuid)
    trip = runtime.start_trip("recording-retry", "D-test", "edge-test", "simulator")

    assert started == [trip["trip_uuid"]]
    asyncio.run(runtime.stop())


def test_runtime_initializes_inference_before_starting_camera_workers(tmp_path, route_file, monkeypatch):
    runtime = Runtime(make_settings(tmp_path, route_file))
    order = []

    monkeypatch.setattr(runtime.sync, "start", lambda: order.append("sync"))

    async def stop_sync():
        return None

    monkeypatch.setattr(runtime.sync, "stop", stop_sync)
    monkeypatch.setattr(runtime.inference, "initialize", lambda: order.append("inference_initialize"))
    monkeypatch.setattr(runtime.camera, "start", lambda: order.append("camera_start"))
    monkeypatch.setattr(runtime.inference, "start", lambda _camera: order.append("inference_start"))

    async def run_runtime():
        runtime.start()
        await runtime.run()
        await runtime.stop()

    asyncio.run(run_runtime())

    assert order.index("inference_initialize") < order.index("camera_start")
