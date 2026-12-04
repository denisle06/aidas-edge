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
    model_path: Path | None
    model_class_map: dict[str, str]
    server_host: str
    server_port: int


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
    model_value = os.getenv("AIDAS_MODEL_PATH", ai.get("model_path"))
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
        camera_source=camera.get("source", 0),
        camera_width=int(camera.get("width", 640)),
        camera_height=int(camera.get("height", 480)),
        camera_fps=int(camera.get("fps", 30)),
        model_path=_resolve_path(model_value, root) if model_value else None,
        model_class_map=dict(ai.get("class_map", {})),
        server_host=server_host,
        server_port=port,
    )
