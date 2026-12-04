from __future__ import annotations

from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.websockets import WebSocketDisconnect

from app import main
from app.config import PROJECT_ROOT, Settings


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_settings(tmp_path):
    return Settings(
        project_root=PROJECT_ROOT, data_dir=tmp_path / "runtime",
        route_file=PROJECT_ROOT / "backend/app/fixtures/routes/default.json",
        device_id="edge-test", driver_id="D-test", telemetry_mode="simulator",
        sample_interval_seconds=0.03, stale_timeout_seconds=0.09, max_speed_kmh=60,
        platform_base_url=None, api_key_env="AIDAS_DEVICE_API_KEY", camera_source=0,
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
            assert ai["camera_status"] == "unavailable"
            assert ai["camera_unavailable_reason"] == "camera_capture_not_implemented"
            assert ai["model_status"] == "not_configured"
            assert ai["unavailable_reason"] == "model_weights_not_configured"
            assert (await client.get("/api/sync/status")).json()["status"] == "not_configured"
            assert (await client.get("/api/system/health")).json()["gps_status"] == "simulated"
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
