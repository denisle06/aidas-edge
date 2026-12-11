from __future__ import annotations

import asyncio
import time
import logging
from mimetypes import guess_type
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .config import load_settings
from .runtime import Runtime
from .services.telemetry.source import parse_utc, utc_iso
from .storage.repository import ConflictError


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = load_settings()
FRONTEND_DIST = settings.project_root / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = Runtime(settings)
    runtime.start()
    app.state.runtime = runtime
    await runtime.run()
    try:
        yield
    finally:
        await runtime.stop()


app = FastAPI(title="AiDAS Edge API", version="0.1.0", lifespan=lifespan)


class StartTripRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    driver_id: str | None = Field(default=None, min_length=1, max_length=128)


class EndTripRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    trip_uuid: str = Field(min_length=1, max_length=64)


def _runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def _error_code(status_code: int) -> str:
    return {400: "bad_request", 404: "not_found", 409: "conflict", 410: "gone", 422: "validation_error", 503: "unavailable"}.get(status_code, "request_error")


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, error: HTTPException):
    detail = error.detail if isinstance(error.detail, str) else "Request failed"
    return JSONResponse(status_code=error.status_code, content={"error": {"code": _error_code(error.status_code), "message": detail}})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": {"code": "validation_error", "message": "Request validation failed", "details": jsonable_encoder(error.errors())}})


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, error: ValueError):
    return JSONResponse(status_code=400, content={"error": {"code": "bad_request", "message": str(error)}})


def dashboard_snapshot(runtime: Runtime) -> dict[str, Any]:
    trip = runtime.repository.current_trip()
    now = datetime.now(timezone.utc)
    speed = None
    if trip and trip["status"] == "active":
        sample = runtime.repository.latest_sample(trip["trip_uuid"])
        if sample and sample["speed_kmh"] is not None:
            age = (now - parse_utc(sample["ts"])).total_seconds()
            if 0 <= age <= runtime.settings.stale_timeout_seconds:
                speed = sample["speed_kmh"]
    driver = runtime.driver_snapshot(now)
    return {
        "trip_uuid": trip["trip_uuid"] if trip else None,
        "trip_status": trip["status"] if trip else "idle",
        "driver_id": trip["driver_id"] if trip else runtime.settings.driver_id,
        "speed_kmh": speed,
        "duration_seconds": trip["duration_seconds"] if trip else 0,
        "distance_km": trip["distance_km"] if trip else 0,
        "driver_status": driver["driver_status"],
        "fatigue_risk_score": driver["fatigue_risk_score"],
        "fatigue_risk_level": driver["fatigue_risk_level"],
        "fatigue_risk_source": driver["fatigue_risk_source"],
        "source": trip["source"] if trip else runtime.settings.telemetry_mode,
        "updated_at": utc_iso(now),
    }


def ai_snapshot(runtime: Runtime) -> dict[str, Any]:
    return runtime.ai_status()


def health_snapshot(runtime: Runtime) -> dict[str, Any]:
    return {**runtime.health_status(), "updated_at": utc_iso(datetime.now(timezone.utc))}


def sync_snapshot(runtime: Runtime) -> dict[str, Any]:
    return runtime.sync.snapshot()


@app.get("/api/dashboard")
async def get_dashboard(request: Request):
    return dashboard_snapshot(_runtime(request))


@app.get("/api/ai/status")
async def get_ai_status(request: Request):
    return ai_snapshot(_runtime(request))


@app.get("/api/ai/logs")
async def get_ai_logs(request: Request, limit: int = Query(default=50, ge=1, le=200), cursor: str | None = None):
    return _runtime(request).repository.list_ai_logs(limit, cursor)


@app.get("/api/ai/events")
async def get_ai_events(request: Request, trip_uuid: str | None = None, limit: int = Query(default=50,ge=1,le=200), cursor: str | None = None):
    repo = _runtime(request).repository
    trip = repo.get_trip(trip_uuid) if trip_uuid else repo.current_trip()
    if not trip:
        return {"items":[],"next_cursor":None}
    page = repo.list_events(trip["trip_uuid"],limit,cursor)
    page["items"] = [{
        "log_id":row["event_id"],"event_id":row["event_id"],"trip_uuid":trip["trip_uuid"],
        "driver_id":trip["driver_id"],"ts":row["ts"],"level":"ERROR" if row["severity"] == 3 else "WARNING",
        "message":row["detail"] or row["type"],"source":row["source"],
    } for row in page["items"] if row["type"].startswith("health.") and row["source"] == "edge-dms"]
    return page


@app.get("/api/camera/stream")
async def get_camera_stream(request: Request):
    runtime = _runtime(request)
    if runtime.camera.status()["status"] != "available":
        raise HTTPException(status_code=503, detail="Camera capture is unavailable")

    async def frames():
        sequence = 0
        result_sequence = 0
        last_result_at = 0.0
        interval = 1 / runtime.settings.camera_preview_fps
        while runtime.camera.status()["status"] == "available":
            jpeg = None
            now = time.monotonic()
            result = runtime.inference.latest_result()
            # Prefer the newest annotated inference frame. On slow (CPU) devices inference lags the camera,
            # so the result rarely matches the very latest frame; showing it anyway keeps the boxes visible.
            if result and result.preview_jpeg and result.frame_sequence > result_sequence:
                jpeg, result_sequence, last_result_at = result.preview_jpeg, result.frame_sequence, now
                sequence = max(sequence, result.frame_sequence)
            elif now - last_result_at > 1.0:
                frame = runtime.camera.latest_frame()  # no recent inference: plain camera preview
                if frame and frame.sequence > sequence:
                    jpeg, sequence = frame.jpeg, frame.sequence
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(interval)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


@app.post("/api/trips/start")
async def start_trip(body: StartTripRequest, request: Request):
    runtime = _runtime(request)
    if runtime.settings.telemetry_mode != "simulator":
        raise HTTPException(status_code=503, detail=f"Telemetry source {runtime.settings.telemetry_mode!r} is not available")
    try:
        return runtime.start_trip(
            body.request_id, body.driver_id or runtime.settings.driver_id,
            runtime.settings.device_id, runtime.settings.telemetry_mode,
        )
    except ConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/api/drivers")
async def drivers(request: Request):
    runtime = _runtime(request)
    remote = []
    if runtime.settings.platform_base_url:
        try:
            async with runtime.live_sync.client() as client:
                response = await client.get("/acquisition/drivers")
                response.raise_for_status()
                remote = response.json()
        except Exception:
            pass
    with runtime.database.connection() as conn:
        local = [row[0] for row in conn.execute("SELECT DISTINCT driver_id FROM trips")]
    remote_ids = [row if isinstance(row,str) else row["short_id"] for row in remote if isinstance(row,str) or (isinstance(row,dict) and isinstance(row.get("short_id"),str))] if isinstance(remote,list) else []
    identifiers = {runtime.settings.driver_id,*local,*remote_ids}
    return [{"short_id":driver} for driver in sorted(identifiers)]


@app.post("/api/camera/browser/start")
async def browser_start(request: Request):
    runtime = _runtime(request)
    await asyncio.to_thread(runtime.camera.enable_browser)
    return {"enabled":True}


@app.post("/api/camera/browser/frame")
async def browser_frame(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "image/jpeg":
        raise HTTPException(415,"Expected image/jpeg")
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > 1024 * 1024:
            raise HTTPException(413,"Frame exceeds 1 MiB")
    import cv2
    import numpy as np
    pixels = await asyncio.to_thread(cv2.imdecode,np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
    if pixels is None or pixels.shape[0] * pixels.shape[1] > 1280 * 720:
        raise HTTPException(400,"Use a JPEG frame no larger than 1280x720")
    runtime = _runtime(request)
    sequence = runtime.camera.submit_browser_frame(pixels,bytes(data))
    return {"frame_sequence":sequence}


@app.post("/api/trips/end")
async def end_trip(body: EndTripRequest, request: Request):
    try:
        return await _runtime(request).end_trip(body.request_id, body.trip_uuid)
    except ConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/api/trips/current")
async def get_current_trip(request: Request):
    return _runtime(request).repository.current_trip()


@app.get("/api/trips")
async def get_trips(request: Request, limit: int = Query(default=50, ge=1, le=200), cursor: str | None = None):
    return _runtime(request).repository.list_trips(limit, cursor)


@app.get("/api/trips/{trip_uuid}/route")
async def get_trip_route(trip_uuid: str, request: Request):
    result = _runtime(request).repository.list_route(trip_uuid)
    if result is None:
        raise HTTPException(status_code=404, detail="Trip not found")
    return result


@app.get("/api/trips/{trip_uuid}/metrics")
async def get_trip_metrics(trip_uuid: str, request: Request):
    from .services.trip_metrics import trip_metrics
    result = trip_metrics(_runtime(request).repository,trip_uuid)
    if result is None:
        raise HTTPException(404,"Trip not found")
    return result


@app.get("/api/trips/{trip_uuid}/events")
async def get_trip_events(trip_uuid: str, request: Request, limit: int = Query(default=50, ge=1, le=200), cursor: str | None = None):
    result = _runtime(request).repository.list_events(trip_uuid, limit, cursor)
    if result is None:
        raise HTTPException(status_code=404, detail="Trip not found")
    return result


@app.get("/api/trips/{trip_uuid}/videos")
async def get_trip_videos(trip_uuid: str, request: Request):
    result = _runtime(request).repository.list_videos(trip_uuid)
    if result is None:
        raise HTTPException(status_code=404, detail="Trip not found")
    return result


@app.get("/api/trips/{trip_uuid}")
async def get_trip(trip_uuid: str, request: Request):
    result = _runtime(request).repository.get_trip(trip_uuid)
    if result is None:
        raise HTTPException(status_code=404, detail="Trip not found")
    return result


@app.get("/api/videos/{segment_id}")
async def get_video(segment_id: str, request: Request):
    runtime = _runtime(request)
    segment = runtime.repository.get_video(segment_id)
    if segment is None:
        raise HTTPException(status_code=404, detail="Video segment not found")
    if segment["local_deleted_at"]:
        raise HTTPException(status_code=410, detail="Video segment has expired")
    video_path = Path(segment["file_path"]).resolve()
    videos_root = (runtime.settings.data_dir / "videos").resolve()
    if not video_path.is_relative_to(videos_root) or not video_path.is_file() or segment["recording_state"] != "finalized":
        raise HTTPException(status_code=410, detail="Video segment is unavailable")
    return FileResponse(video_path, media_type=segment["mime_type"], filename=None, content_disposition_type="inline")


@app.get("/api/sync/status")
async def get_sync_status(request: Request):
    return sync_snapshot(_runtime(request))


@app.get("/api/sync/batches")
async def get_sync_batches(request: Request, limit: int = Query(default=50, ge=1, le=200), cursor: str | None = None):
    return _runtime(request).repository.list_batches(limit, cursor)


@app.get("/api/system/health")
async def get_system_health(request: Request):
    return health_snapshot(_runtime(request))


@app.get("/{path:path}")
async def get_frontend(path: str):
    index = FRONTEND_DIST / "index.html"
    if path == "api" or path.startswith("api/") or not index.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    root = FRONTEND_DIST.resolve()
    asset = (root / path).resolve()
    if path and asset.is_relative_to(root) and asset.is_file():
        return Response(asset.read_bytes(), media_type=guess_type(asset.name)[0] or "application/octet-stream")
    if Path(path).suffix:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(index.read_bytes(), media_type="text/html")


@app.websocket("/ws/live")
async def live_updates(websocket: WebSocket):
    await websocket.accept()
    runtime: Runtime = websocket.app.state.runtime
    last_event_sequence = runtime.latest_message_sequence()
    last_health_sent = 0.0
    last_dashboard_sent = 0.0
    try:
        while True:
            changes = runtime.messages_since(last_event_sequence)
            for message in changes:
                outgoing = {**message, "seq": runtime.next_sequence()}
                await asyncio.wait_for(websocket.send_json(outgoing), timeout=2)
                last_event_sequence = max(last_event_sequence, message["seq"])
            now = asyncio.get_running_loop().time()
            dashboard_due = now-last_dashboard_sent >= .5
            snapshots = [("dashboard.update",dashboard_snapshot(runtime))] if dashboard_due else []
            snapshots.append(("ai.status",ai_snapshot(runtime)))
            if dashboard_due:
                snapshots.append(("trip.changed",runtime.repository.current_trip()))
                last_dashboard_sent = now
            if now - last_health_sent >= 1:
                snapshots.extend((("sync.update", sync_snapshot(runtime)), ("health.update", health_snapshot(runtime))))
                last_health_sent = now
            for message_type, data in snapshots:
                await asyncio.wait_for(websocket.send_json({
                    "type": message_type, "boot_id": runtime.boot_id, "seq": runtime.next_sequence(),
                    "ts": utc_iso(datetime.now(timezone.utc)), "data": data,
                }), timeout=2)
            await asyncio.sleep(0.1)
    except (WebSocketDisconnect, asyncio.TimeoutError):
        logger.debug("Live WebSocket closed")
