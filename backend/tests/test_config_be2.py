from __future__ import annotations

from pathlib import Path

import pytest

from app.config import load_settings


def write_config(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(content)
    return path


def test_camera_ai_and_recording_defaults_are_simulation_safe(tmp_path):
    config = write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\n")
    settings = load_settings(config)

    assert settings.telemetry_mode == "simulator"
    assert settings.camera_source == 0
    assert settings.model_path is None
    assert settings.model_class_map == {}
    assert settings.ai_device == "auto"
    assert settings.recording_segment_seconds == 60
    assert settings.recording_bitrate_bps == 2_000_000
    assert settings.recording_disk_reserve_bytes == 0


def test_configurable_file_source_and_recording_values_are_loaded(monkeypatch, tmp_path):
    source = tmp_path / "test-source.mp4"
    config = write_config(tmp_path, f"""data_dir: {tmp_path / 'runtime'}
camera:
  source: {source}
  loop_file: true
  preview_fps: 12
recording:
  segment_seconds: 7
  bitrate_bps: 800000
  disk_reserve_bytes: 4096
ai:
  device: cpu
""")
    monkeypatch.delenv("AIDAS_CAMERA_SOURCE", raising=False)
    settings = load_settings(config)

    assert settings.camera_source == str(source)
    assert settings.camera_loop_file is True
    assert settings.camera_preview_fps == 12
    assert settings.recording_segment_seconds == 7
    assert settings.recording_bitrate_bps == 800_000
    assert settings.recording_disk_reserve_bytes == 4096
    assert settings.ai_device == "cpu"


@pytest.mark.parametrize("camera_yaml", ["preview_fps: 16", "preview_fps: 0"])
def test_invalid_preview_rate_is_rejected(tmp_path, camera_yaml):
    config = write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\ncamera:\n  {camera_yaml}\n")
    with pytest.raises(ValueError, match="camera, recording, or AI"):
        load_settings(config)


def test_invalid_ai_device_and_loop_override_are_rejected(monkeypatch, tmp_path):
    config = write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\nai:\n  device: tpu\n")
    with pytest.raises(ValueError, match="camera, recording, or AI"):
        load_settings(config)

    monkeypatch.setenv("AIDAS_CAMERA_LOOP_FILE", "sometimes")
    with pytest.raises(ValueError, match="AIDAS_CAMERA_LOOP_FILE"):
        load_settings(write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\n"))
