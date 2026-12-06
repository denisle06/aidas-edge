from __future__ import annotations

from pathlib import Path

import pytest

from app.config import PROJECT_ROOT, load_settings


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
    assert settings.inference_provider == "cpu"
    assert settings.behavior_model_path == PROJECT_ROOT / "models/B_best.onnx"
    assert settings.drowsiness_model_path == PROJECT_ROOT / "models/drowsiness_2stage/drowsiness_efficientnet_b0.onnx"
    assert settings.face_detector_model_path == PROJECT_ROOT / "models/face_detector/face_detection_yunet_2023mar.onnx"
    assert settings.recording_segment_seconds == 60
    assert settings.recording_bitrate_bps == 2_000_000
    assert settings.recording_disk_reserve_bytes == 0


def test_default_event_map_is_empty_until_model_policy_is_validated(monkeypatch):
    for name in (
        "AIDAS_CONFIG", "AIDAS_BEHAVIOR_MODEL_PATH", "AIDAS_DROWSINESS_MODEL_PATH",
        "AIDAS_FACE_DETECTOR_MODEL_PATH", "AIDAS_AI_PROVIDER", "AIDAS_AI_DEVICE",
    ):
        monkeypatch.delenv(name, raising=False)
    mapping = load_settings(PROJECT_ROOT / "config.yaml").model_class_map

    assert mapping == {}


def test_legacy_yaml_ai_device_selects_the_inference_provider_when_provider_is_absent(monkeypatch, tmp_path):
    config = write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\nai:\n  device: cuda\n")
    monkeypatch.delenv("AIDAS_AI_PROVIDER", raising=False)
    monkeypatch.delenv("AIDAS_AI_DEVICE", raising=False)

    settings = load_settings(config)

    assert settings.ai_device == "cuda"
    assert settings.inference_provider == "cuda"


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


def test_onnx_provider_and_model_path_overrides_are_loaded(monkeypatch, tmp_path):
    config = write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\n")
    for name in ("AIDAS_BEHAVIOR_MODEL_PATH", "AIDAS_DROWSINESS_MODEL_PATH", "AIDAS_FACE_DETECTOR_MODEL_PATH", "AIDAS_AI_PROVIDER", "AIDAS_INFERENCE_THREADS"):
        monkeypatch.delenv(name, raising=False)
    behavior = tmp_path / "custom-behavior.onnx"
    monkeypatch.setenv("AIDAS_BEHAVIOR_MODEL_PATH", str(behavior))
    monkeypatch.setenv("AIDAS_AI_PROVIDER", "tensorrt")

    settings = load_settings(config)

    assert settings.behavior_model_path == behavior
    assert settings.inference_provider == "tensorrt"
    assert settings.inference_threads == 1
    assert settings.behavior_confidence_threshold == 0.25


def test_yaml_provider_is_used_when_environment_overrides_are_absent(monkeypatch, tmp_path):
    config = write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\nai:\n  provider: cuda\n")
    monkeypatch.delenv("AIDAS_AI_PROVIDER", raising=False)
    monkeypatch.delenv("AIDAS_AI_DEVICE", raising=False)

    settings = load_settings(config)

    assert settings.inference_provider == "cuda"


def test_invalid_provider_and_threshold_are_rejected(tmp_path):
    invalid_provider = write_config(tmp_path, f"data_dir: {tmp_path / 'runtime'}\nai:\n  provider: npu\n")
    with pytest.raises(ValueError, match="AI provider"):
        load_settings(invalid_provider)

    invalid_threshold = write_config(
        tmp_path, f"data_dir: {tmp_path / 'runtime'}\nai:\n  behavior_confidence_threshold: 1.5\n",
    )
    with pytest.raises(ValueError, match="threshold"):
        load_settings(invalid_threshold)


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
