from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.websockets import WebSocketDisconnect

from app import main
from app.config import PROJECT_ROOT, Settings
from app.services.camera import Frame


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_settings(tmp_path):
    return Settings(
        project_root=PROJECT_ROOT, data_dir=tmp_path / "runtime",
        route_file=PROJECT_ROOT / "backend/app/fixtures/routes/default.json",
        device_id="edge-test", driver_id="D-test", telemetry_mode="simulator",
        sample_interval_seconds=0.03, stale_timeout_seconds=0.09, max_speed_kmh=60,
        platform_base_url=None, api_key_env="AIDAS_DEVICE_API_KEY", camera_source=str(tmp_path / "camera-not-present.mp4"),
        camera_width=640, camera_height=480, camera_fps=30, model_path=None,
        model_class_map={}, server_host="127.0.0.1", server_port=8000,
    )


@pytest.mark.anyio
async def test_rest_contracts_and_error_envelopes(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "settings", make_settings(tmp_path))
    async with main.app.router.lifespan_context(main.app):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            dashboard = (await client.get("/api/dashboard")).json()
            assert {"trip_uuid", "trip_status", "driver_id", "speed_kmh", "duration_seconds", "distance_km", "driver_status", "source", "updated_at"} <= dashboard.keys()
            assert dashboard["speed_kmh"] is None
            assert dashboard["driver_status"] == "unknown"
            ai = (await client.get("/api/ai/status")).json()
            frontend_ai_fields = {
                "status", "model_name", "model_version", "model_status", "unavailable_reason",
                "driver_status", "confidence", "inference_fps", "latency_ms",
                "behavior_model_name", "behavior_model_status", "behavior_unavailable_reason",
                "behavior_provider", "behavior_inference_fps", "behavior_latency_ms", "behavior_detections",
                "drowsiness_model_name", "face_detector_name", "drowsiness_model_status",
                "drowsiness_unavailable_reason", "drowsiness_provider", "drowsiness_state",
                "drowsiness_confidence", "drowsiness_face_detected", "drowsiness_face_bbox",
                "drowsiness_inference_fps", "drowsiness_latency_ms", "drowsiness_detections",
                "camera_status", "camera_unavailable_reason", "camera_captured_fps", "updated_at", "source",
            }
            assert frontend_ai_fields <= ai.keys()
            assert ai["behavior_detections"] == [] and ai["drowsiness_detections"] == []
            assert ai["camera_status"] in {"connecting", "unavailable"}
            if ai["camera_status"] == "unavailable":
                assert ai["camera_unavailable_reason"] in {"source_file_missing", "opencv_unavailable", "source_open_failed"}
            assert ai["model_status"] == "not_configured"
            assert ai["unavailable_reason"] == "model_weights_not_configured"
            assert ai["detections"] == []
            logs = (await client.get("/api/ai/logs")).json()["items"]
            assert any("YOLO26n unavailable" in row["message"] for row in logs)
            sync = (await client.get("/api/sync/status")).json()
            assert sync["status"] == "not_configured"
            assert {"active_batch_id", "total_bytes", "acknowledged_bytes", "transferring_bytes", "upload_bps", "pending_count", "last_successful_sync_at", "next_scheduled_at", "platform_reachable"} <= sync.keys()
            batches = (await client.get("/api/sync/batches")).json()
            assert batches == {"items": [], "next_cursor": None}
            health = (await client.get("/api/system/health")).json()
            assert health["gps_status"] == "simulated"
            assert {"network_status", "platform_reachable", "camera_status", "gps_status", "telemetry_source", "updated_at"} <= health.keys()
            assert health["ai_status"] == "unavailable"
            for metric in ("cpu_percent", "gpu_percent", "ram_percent", "disk_percent", "temperature_c"):
                assert health[metric] is None or isinstance(health[metric], (int, float))
            assert (await client.get("/api/camera/stream")).status_code == 503

            body = {"request_id": "start-1"}
            first = (await client.post("/api/trips/start", json=body)).json()
            replay = (await client.post("/api/trips/start", json=body)).json()
            assert replay["trip_uuid"] == first["trip_uuid"]
            conflict = await client.post("/api/trips/start", json={"request_id": "start-2"})
            assert conflict.status_code == 409
            assert conflict.json()["error"]["code"] == "conflict"

            ended = await client.post("/api/trips/end", json={"request_id": "end-1", "trip_uuid": first["trip_uuid"]})
            assert ended.status_code == 200
            assert ended.json()["status"] == "completed"
            assert (await client.get(f"/api/trips/{first['trip_uuid']}")).json()["source"] == "simulator"
            assert (await client.get("/api/trips?limit=0")).status_code == 422


@pytest.mark.anyio
async def test_mjpeg_uses_only_detection_overlay_for_the_matching_frame(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "settings", make_settings(tmp_path))
    async with main.app.router.lifespan_context(main.app):
        runtime = main.app.state.runtime
        frame = Frame(12, datetime.now(timezone.utc), 1.0, object(), b"raw-jpeg")
        runtime.camera.latest_frame = lambda: frame
        status_calls = 0

        def camera_status():
            nonlocal status_calls
            status_calls += 1
            return {"status": "available" if status_calls <= 2 else "unavailable"}

        runtime.camera.status = camera_status
        runtime.inference.latest_result = lambda: SimpleNamespace(frame_sequence=12, preview_jpeg=b"matched-overlay")
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            response = await client.get("/api/camera/stream")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("multipart/x-mixed-replace; boundary=frame")
            assert b"--frame" in response.content
            assert b"matched-overlay" in response.content
            assert b"raw-jpeg" not in response.content


@pytest.mark.anyio
async def test_video_playback_supports_byte_ranges_and_rejects_unsatisfiable_ranges(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "settings", make_settings(tmp_path))
    async with main.app.router.lifespan_context(main.app):
        runtime = main.app.state.runtime
        trip, _ = runtime.repository.start_trip("range-trip", "driver", "device", "simulator")
        video_root = runtime.settings.data_dir / "videos"
        video_root.mkdir(parents=True, exist_ok=True)
        video_path = video_root / "range.mp4"
        video_path.write_bytes(b"0123456789")
        runtime.repository.create_video_segment(
            "range-segment", trip["trip_uuid"], "2026-01-01T00:00:00Z", str(video_path), "replay",
        )
        runtime.repository.finalize_video_segment(
            "range-segment", "2026-01-01T00:00:01Z", str(video_path), 10, "test-sha256",
        )
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            partial = await client.get("/api/videos/range-segment", headers={"Range": "bytes=2-5"})
            assert partial.status_code == 206
            assert partial.headers["content-range"] == "bytes 2-5/10"
            assert partial.content == b"2345"
            invalid = await client.get("/api/videos/range-segment", headers={"Range": "bytes=20-30"})
            assert invalid.status_code == 416


class ClosingWebSocket:
    def __init__(self, runtime, close_after):
        self.app = SimpleNamespace(state=SimpleNamespace(runtime=runtime))
        self.close_after = close_after
        self.messages = []

    async def accept(self):
        pass

    async def send_json(self, message):
        self.messages.append(message)
        if len(self.messages) >= self.close_after:
            raise WebSocketDisconnect(code=1000)


class PublishingWebSocket(ClosingWebSocket):
    def __init__(self, runtime, close_after):
        super().__init__(runtime, close_after)
        self.published = False

    async def send_json(self, message):
        await super().send_json(message)
        if message["type"] == "dashboard.update" and not self.published:
            self.published = True
            self.app.state.runtime.publish_message("ai.log", {
                "log_id": "ws-log", "ts": message["ts"], "level": "WARNING",
                "message": "fixture websocket update",
            })
            self.app.state.runtime.publish_message("driver.alert", {
                "driver_status": "warning", "severity": 2, "message": "fixture alert",
            })
            self.app.state.runtime.publish_message("ai.event", {"event_id": "ws-event"})


@pytest.mark.anyio
async def test_websocket_emits_versioned_snapshots(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "settings", make_settings(tmp_path))
    async with main.app.router.lifespan_context(main.app):
        runtime = main.app.state.runtime
        runtime.trips.start("ws-start", "D-test", "edge-test", "simulator")
        websocket = ClosingWebSocket(runtime, close_after=5)
        await main.live_updates(websocket)

        dashboard = websocket.messages[0]
        assert dashboard["type"] == "dashboard.update"
        assert {"boot_id", "seq", "ts", "data"} <= dashboard.keys()
        assert dashboard["data"]["trip_status"] == "active"
        assert [message["seq"] for message in websocket.messages] == sorted(message["seq"] for message in websocket.messages)
        assert {message["type"] for message in websocket.messages} >= {
            "dashboard.update", "ai.status", "trip.changed", "sync.update", "health.update",
        }
        sync = next(message["data"] for message in websocket.messages if message["type"] == "sync.update")
        health = next(message["data"] for message in websocket.messages if message["type"] == "health.update")
        assert {"status", "total_bytes", "acknowledged_bytes", "transferring_bytes", "platform_reachable"} <= sync.keys()
        assert {"network_status", "platform_reachable", "gps_status", "updated_at"} <= health.keys()


@pytest.mark.anyio
async def test_websocket_delivers_ai_log_event_and_driver_alert_on_same_connection(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "settings", make_settings(tmp_path))
    async with main.app.router.lifespan_context(main.app):
        websocket = PublishingWebSocket(main.app.state.runtime, close_after=9)
        await main.live_updates(websocket)
        assert {message["type"] for message in websocket.messages} >= {
            "ai.log", "ai.event", "driver.alert", "ai.status",
        }
        sequences = [message["seq"] for message in websocket.messages]
        assert sequences == sorted(sequences)


@pytest.mark.anyio
async def test_frontend_serves_assets_and_spa_routes(monkeypatch, tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id='root'>shell</div>")
    (dist / "assets/app.js").write_text("bundle")
    monkeypatch.setattr(main, "FRONTEND_DIST", dist)
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        assert "shell" in (await client.get("/")).text
        assert "shell" in (await client.get("/trips/abc")).text
        assert (await client.get("/assets/app.js")).text == "bundle"
        assert (await client.get("/api/missing")).status_code == 404
        assert (await client.get("/assets/missing.js")).status_code == 404
