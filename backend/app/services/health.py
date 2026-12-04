from __future__ import annotations

import importlib
import shutil
from pathlib import Path
from typing import Any


def _system_metrics() -> tuple[float | None, float | None, float | None, float | None]:
    try:
        psutil = importlib.import_module("psutil")
        cpu = psutil.cpu_percent(interval=0.1)
        ram = psutil.virtual_memory().percent
        temperature = None
        try:
            sensors = psutil.sensors_temperatures()
            values = [reading.current for readings in sensors.values() for reading in readings if reading.current is not None and reading.current > 0]
            if values:
                temperature = max(values)
        except (AttributeError, OSError, NotImplementedError):
            pass
    except (ImportError, OSError, NotImplementedError):
        cpu = ram = temperature = None
    gpu = None
    try:
        nvml = importlib.import_module("pynvml")
        nvml.nvmlInit()
        try:
            device = nvml.nvmlDeviceGetHandleByIndex(0)
            gpu = float(nvml.nvmlDeviceGetUtilizationRates(device).gpu)
            if temperature is None:
                temperature = float(nvml.nvmlDeviceGetTemperature(device, nvml.NVML_TEMPERATURE_GPU))
        finally:
            nvml.nvmlShutdown()
    except Exception:
        pass
    if temperature is None:
        for candidate in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                value = float(candidate.read_text().strip())
                value = value / 1000 if value > 1000 else value
                if value > 0:
                    temperature = value
                    break
            except (OSError, ValueError):
                continue
    return cpu, gpu, ram, temperature


def network_status() -> str:
    try:
        psutil = importlib.import_module("psutil")
        stats = psutil.net_if_stats()
        addresses = psutil.net_if_addrs()
        for name, status in stats.items():
            if name == "lo" or not status.isup:
                continue
            for address in addresses.get(name, []):
                value = getattr(address, "address", "").split("%", 1)[0]
                if value and value not in {"127.0.0.1", "::1"}:
                    return "connected"
        return "disconnected"
    except (ImportError, AttributeError, OSError, NotImplementedError):
        return "unknown"


def health_snapshot(
    settings: Any,
    camera: dict[str, Any],
    ai: dict[str, Any],
    recording: dict[str, Any],
    platform_reachable: bool = False,
) -> dict[str, Any]:
    cpu, gpu, ram, temperature = _system_metrics()
    try:
        disk = shutil.disk_usage(settings.data_dir)
        disk_percent = disk.used / disk.total * 100 if disk.total else None
    except OSError:
        disk_percent = None
    return {
        "cpu_percent": cpu,
        "gpu_percent": gpu,
        "ram_percent": ram,
        "disk_percent": disk_percent,
        "temperature_c": temperature,
        "network_status": network_status(),
        "platform_reachable": platform_reachable,
        "camera_status": camera.get("status", "unavailable"),
        "ai_status": ai.get("status", "unavailable"),
        "gps_status": "simulated" if settings.telemetry_mode == "simulator" else "unavailable",
        "telemetry_source": settings.telemetry_mode,
        "recording_status": recording.get("status", "idle"),
    }
