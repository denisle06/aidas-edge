from __future__ import annotations

import os
import ipaddress
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    route_file: Path
    device_id: str
    driver_id: str
    telemetry_mode: str
    sample_interval_seconds: float
    stale_timeout_seconds: float
    max_speed_kmh: float
    platform_base_url: str | None
    api_key_env: str
    camera_source: int | str
    camera_width: int
    camera_height: int
    camera_fps: int
    model_path: Path | None  # Legacy settings compatibility; the ONNX runtime does not load .pt files.
    model_class_map: dict[str, Any]
    server_host: str
    server_port: int
    behavior_model_path: Path | None = None
    drowsiness_model_path: Path | None = None
    face_detector_model_path: Path | None = None
    eye_state_model_path: Path | None = None
    inference_provider: str = "cpu"
    inference_threads: int = 1
    behavior_confidence_threshold: float = 0.25
    behavior_nms_iou_threshold: float = 0.7
    yunet_score_threshold: float = 0.6
    eye_closed_threshold: float = 0.87
    camera_reconnect_seconds: float = 1.0
    camera_loop_file: bool = False
    camera_preview_fps: float = 10.0
    camera_recording_queue_size: int = 8
    recording_segment_seconds: int = 60
    recording_bitrate_bps: int = 2_000_000
    recording_disk_reserve_bytes: int = 0
    ai_device: str = "auto"
    ai_stale_timeout_seconds: float = 2.0
    ai_model_version: str | None = None
    ai_log_max_rows: int = 5_000
    sync_interval_seconds: float = 1800.0
    sync_chunk_rows: int = 500
    sync_chunk_bytes: int = 1_048_576
    sync_poll_seconds: float = 5.0
    simulation_events: bool = True


def _resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def load_settings(config_path: str | Path | None = None) -> Settings:
    root = PROJECT_ROOT
    selected = Path(config_path or os.getenv("AIDAS_CONFIG", root / "config.yaml"))
    if not selected.is_absolute():
        selected = root / selected
    raw: dict[str, Any] = yaml.safe_load(selected.read_text()) if selected.exists() else {}
    raw = raw or {}
    telemetry = raw.get("telemetry", {})
    simulation = raw.get("simulation", {})
    sync = raw.get("sync", {})
    camera = raw.get("camera", {})
    recording = raw.get("recording", {})
    ai = raw.get("ai", {})
    server = raw.get("server", {})

    mode = os.getenv("AIDAS_TELEMETRY_MODE", telemetry.get("mode", "simulator"))
    if mode not in {"simulator", "replay", "gps"}:
        raise ValueError("telemetry.mode must be simulator, replay, or gps")
    interval = float(telemetry.get("sample_interval_seconds", 1))
    stale_timeout = float(telemetry.get("stale_timeout_seconds", interval * 3))
    max_speed = float(simulation.get("max_speed_kmh", 60))
    port = int(server.get("port", 8000))
    if (
        not all(math.isfinite(value) for value in (interval, stale_timeout, max_speed))
        or interval <= 0 or stale_timeout < interval or max_speed <= 0 or not 1 <= port <= 65535
    ):
        raise ValueError("Invalid telemetry, speed, or server configuration")

    data_dir = _resolve_path(os.getenv("AIDAS_DATA_DIR", raw.get("data_dir", "data/runtime")), root)
    behavior_model_value = os.getenv("AIDAS_BEHAVIOR_MODEL_PATH", ai.get("behavior_model_path", "models/B_best.onnx"))
    drowsiness_model_value = os.getenv(
        "AIDAS_DROWSINESS_MODEL_PATH", ai.get("drowsiness_model_path", "models/drowsiness_2stage/drowsiness_efficientnet_b0.onnx"),
    )
    face_model_value = os.getenv(
        "AIDAS_FACE_DETECTOR_MODEL_PATH", ai.get("face_detector_model_path", "models/face_detector/face_detection_yunet_2023mar.onnx"),
    )
    eye_state_model_value = os.getenv(
        "AIDAS_EYE_STATE_MODEL_PATH", ai.get("eye_state_model_path", "models/eye_state/eye_state_mobilenetv3s.onnx"),
    )
    source_value: Any = os.getenv("AIDAS_CAMERA_SOURCE", camera.get("source", 0))
    if isinstance(source_value, str) and source_value.isdecimal():
        source_value = int(source_value)
    elif isinstance(source_value, str) and source_value != "simulator" and not Path(source_value).is_absolute():
        source_value = str(_resolve_path(source_value, root))
    legacy_device = os.getenv("AIDAS_AI_DEVICE", ai.get("device", "auto"))
    provider_fallback = legacy_device if "device" in ai or "AIDAS_AI_DEVICE" in os.environ else "cpu"
    provider = os.getenv("AIDAS_AI_PROVIDER", ai.get("provider", provider_fallback))
    inference_threads = int(os.getenv("AIDAS_INFERENCE_THREADS", ai.get("inference_threads", 1)))
    behavior_confidence = float(os.getenv("AIDAS_BEHAVIOR_CONFIDENCE_THRESHOLD", ai.get("behavior_confidence_threshold", 0.25)))
    behavior_iou = float(os.getenv("AIDAS_BEHAVIOR_NMS_IOU_THRESHOLD", ai.get("behavior_nms_iou_threshold", 0.7)))
    yunet_threshold = float(os.getenv("AIDAS_YUNET_SCORE_THRESHOLD", ai.get("yunet_score_threshold", 0.6)))
    eye_closed_threshold = float(os.getenv("AIDAS_EYE_CLOSED_THRESHOLD", ai.get("eye_closed_threshold", 0.87)))
    preview_fps = float(os.getenv("AIDAS_CAMERA_PREVIEW_FPS", camera.get("preview_fps", 10)))
    camera_reconnect = float(os.getenv("AIDAS_CAMERA_RECONNECT_SECONDS", camera.get("reconnect_seconds", 1)))
    recording_segment = int(os.getenv("AIDAS_RECORDING_SEGMENT_SECONDS", recording.get("segment_seconds", 60)))
    recording_bitrate = int(os.getenv("AIDAS_RECORDING_BITRATE_BPS", recording.get("bitrate_bps", 2_000_000)))
    recording_reserve = int(os.getenv("AIDAS_DISK_RESERVE_BYTES", recording.get("disk_reserve_bytes", 0)))
    camera_queue_size = int(os.getenv("AIDAS_CAMERA_RECORDING_QUEUE_SIZE", camera.get("recording_queue_size", 8)))
    ai_stale_timeout = float(os.getenv("AIDAS_AI_STALE_TIMEOUT_SECONDS", ai.get("stale_timeout_seconds", 2)))
    ai_log_max_rows = int(ai.get("log_max_rows", 5_000))
    sync_interval = float(os.getenv("AIDAS_SYNC_INTERVAL_SECONDS", sync.get("interval_seconds", 1800)))
    sync_chunk_rows = int(os.getenv("AIDAS_SYNC_CHUNK_ROWS", sync.get("chunk_rows", 500)))
    sync_chunk_bytes = int(os.getenv("AIDAS_SYNC_CHUNK_BYTES", sync.get("chunk_bytes", 1_048_576)))
    sync_poll_seconds = float(os.getenv("AIDAS_SYNC_POLL_SECONDS", sync.get("poll_seconds", 5)))
    simulated_events = os.getenv("AIDAS_SIMULATION_EVENTS", str(simulation.get("events", True))).lower()
    if simulated_events not in {"true", "false", "1", "0"}:
        raise ValueError("AIDAS_SIMULATION_EVENTS must be true or false")
    camera_width = int(camera.get("width", 640))
    camera_height = int(camera.get("height", 480))
    camera_fps = int(camera.get("fps", 30))
    class_map = ai.get("class_map", {})
    if not isinstance(class_map, dict):
        raise ValueError("ai.class_map must be an object")
    if isinstance(source_value, bool) or not isinstance(source_value, (int, str)):
        raise ValueError("camera.source must be a device index or path")
    loop_value = os.getenv("AIDAS_CAMERA_LOOP_FILE", str(camera.get("loop_file", False)))
    if loop_value.lower() not in {"true", "false", "1", "0"}:
        raise ValueError("AIDAS_CAMERA_LOOP_FILE must be true or false")
    if (
        provider not in {"cpu", "auto", "cuda", "tensorrt"}
        or legacy_device not in {"auto", "cpu", "cuda"}
        or not 1 <= inference_threads <= 32
        or not all(math.isfinite(value) and 0 <= value <= 1 for value in (behavior_confidence, behavior_iou, yunet_threshold, eye_closed_threshold))
        or not all(math.isfinite(value) and value > 0 for value in (preview_fps, camera_reconnect, ai_stale_timeout))
        or preview_fps > 15
        or recording_segment < 1
        or recording_bitrate < 1
        or recording_reserve < 0
        or camera_queue_size < 1
        or ai_log_max_rows < 1
        or not math.isfinite(sync_interval) or sync_interval <= 0
        or sync_chunk_rows < 1 or sync_chunk_rows > 500
        or sync_chunk_bytes < 1024 or sync_chunk_bytes > 1_048_576
        or not math.isfinite(sync_poll_seconds) or sync_poll_seconds <= 0
        or camera_width < 1
        or camera_height < 1
        or not 1 <= camera_fps <= 120
    ):
        raise ValueError("Invalid camera, recording, or AI provider/threshold configuration")
    server_host = os.getenv("AIDAS_HOST", server.get("host", "127.0.0.1"))
    try:
        loopback = ipaddress.ip_address(server_host).is_loopback
    except ValueError:
        loopback = server_host == "localhost"
    container_bind = os.getenv("AIDAS_CONTAINER") == "1" and server_host == "0.0.0.0"
    if not loopback and not container_bind:
        raise ValueError("Only loopback binding is available until API authentication is configured")

    return Settings(
        project_root=root,
        data_dir=data_dir,
        route_file=_resolve_path(simulation.get("route_file", "backend/app/fixtures/routes/default.json"), root),
        device_id=os.getenv("AIDAS_DEVICE_ID", raw.get("device_id", "edge-001")),
        driver_id=os.getenv("AIDAS_DRIVER_ID", raw.get("driver_id", "D001")),
        telemetry_mode=mode,
        sample_interval_seconds=interval,
        stale_timeout_seconds=stale_timeout,
        max_speed_kmh=max_speed,
        platform_base_url=os.getenv("AIDAS_PLATFORM_BASE_URL", sync.get("platform_base_url")) or None,
        api_key_env=sync.get("api_key_env", "AIDAS_DEVICE_API_KEY"),
        camera_source=source_value,
        camera_width=camera_width,
        camera_height=camera_height,
        camera_fps=camera_fps,
        model_path=None,
        model_class_map=class_map,
        server_host=server_host,
        server_port=port,
        behavior_model_path=_resolve_path(behavior_model_value, root) if behavior_model_value else None,
        drowsiness_model_path=_resolve_path(drowsiness_model_value, root) if drowsiness_model_value else None,
        face_detector_model_path=_resolve_path(face_model_value, root) if face_model_value else None,
        eye_state_model_path=_resolve_path(eye_state_model_value, root) if eye_state_model_value else None,
        inference_provider=provider,
        inference_threads=inference_threads,
        behavior_confidence_threshold=behavior_confidence,
        behavior_nms_iou_threshold=behavior_iou,
        yunet_score_threshold=yunet_threshold,
        eye_closed_threshold=eye_closed_threshold,
        camera_reconnect_seconds=camera_reconnect,
        camera_loop_file=loop_value.lower() in {"true", "1"},
        camera_preview_fps=preview_fps,
        camera_recording_queue_size=camera_queue_size,
        recording_segment_seconds=recording_segment,
        recording_bitrate_bps=recording_bitrate,
        recording_disk_reserve_bytes=recording_reserve,
        ai_device=legacy_device,
        ai_stale_timeout_seconds=ai_stale_timeout,
        ai_model_version=ai.get("model_version"),
        ai_log_max_rows=ai_log_max_rows,
        sync_interval_seconds=sync_interval,
        sync_chunk_rows=sync_chunk_rows,
        sync_chunk_bytes=sync_chunk_bytes,
        sync_poll_seconds=sync_poll_seconds,
        simulation_events=simulated_events in {"true", "1"},
    )
