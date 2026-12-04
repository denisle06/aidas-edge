from __future__ import annotations

from types import SimpleNamespace

from app.services import health


def test_health_reports_measured_cpu_ram_and_null_unsupported_gpu(monkeypatch, tmp_path):
    psutil = SimpleNamespace(
        cpu_percent=lambda interval: 17.5,
        virtual_memory=lambda: SimpleNamespace(percent=42.0),
        sensors_temperatures=lambda: {},
    )

    def import_module(name):
        if name == "psutil":
            return psutil
        raise ImportError(name)

    monkeypatch.setattr(health.importlib, "import_module", import_module)
    settings = SimpleNamespace(data_dir=tmp_path, telemetry_mode="simulator")
    result = health.health_snapshot(
        settings, {"status": "unavailable"}, {"status": "unavailable"}, {"status": "idle"},
    )

    assert result["cpu_percent"] == 17.5
    assert result["ram_percent"] == 42.0
    assert result["gpu_percent"] is None
    assert result["camera_status"] == "unavailable"
    assert result["ai_status"] == "unavailable"
    assert result["gps_status"] == "simulated"
    assert result["recording_status"] == "idle"


def test_health_reads_supported_nvml_utilization_and_temperature(monkeypatch, tmp_path):
    psutil = SimpleNamespace(
        cpu_percent=lambda interval: 9.0,
        virtual_memory=lambda: SimpleNamespace(percent=31.0),
        sensors_temperatures=lambda: {},
    )
    nvml = SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: "gpu0",
        nvmlDeviceGetUtilizationRates=lambda device: SimpleNamespace(gpu=63),
        nvmlDeviceGetTemperature=lambda device, sensor: 58,
    )

    def import_module(name):
        return psutil if name == "psutil" else nvml

    monkeypatch.setattr(health.importlib, "import_module", import_module)
    result = health.health_snapshot(
        SimpleNamespace(data_dir=tmp_path, telemetry_mode="gps"),
        {"status": "available"}, {"status": "available"}, {"status": "recording"},
    )

    assert result["gpu_percent"] == 63
    assert result["temperature_c"] == 58
    assert result["gps_status"] == "unavailable"
