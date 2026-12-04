from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, cast

import numpy as np
import pytest

from app.services import inference
from app.services.camera import Frame
from app.services.inference import InferenceEngine


class FakeSession:
    def __init__(self, path):
        self.path = path
        self.fallback_disabled = False
        if path.name == "B_best.onnx":
            self._inputs = [SimpleNamespace(name="images", shape=[1, 3, 640, 640], type="tensor(float)")]
            self._outputs = [SimpleNamespace(name="output0", shape=[1, 9, 8400], type="tensor(float)")]
        else:
            self._inputs = [SimpleNamespace(name="input", shape=["batch", 3, 224, 224], type="tensor(float)")]
            self._outputs = [SimpleNamespace(name="logits", shape=["batch", 3], type="tensor(float)")]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def disable_fallback(self):
        self.fallback_disabled = True

    def run(self, _names, _inputs):
        if self.path.name == "B_best.onnx":
            output = np.zeros((1, 9, 8400), dtype=np.float32)
            output[0, :4, 0] = (320, 320, 100, 200)
            output[0, 4, 0] = 0.9
            return [output]
        return [np.array([[0.0, 4.0, 0.0]], dtype=np.float32)]


class FakeFaceDetector:
    def __init__(self, faces):
        self.faces = faces

    def setInputSize(self, _size):
        pass

    def detect(self, _frame):
        return 1 if self.faces is not None else 0, self.faces


def _contract_helper(name: str) -> Callable[..., Any]:
    helper = getattr(inference, name, None)
    assert callable(helper), f"ONNX model contract helper {name} is not implemented"
    return cast(Callable[..., Any], helper)


def test_behavior_preprocessing_is_rgb_letterboxed_640_nchw_float():
    preprocess = _contract_helper("preprocess_behavior_frame")
    frame = np.empty((480, 640, 3), dtype=np.uint8)
    frame[:] = (10, 20, 30)  # asymmetric BGR values detect accidental channel swaps

    tensor, scale, padding = preprocess(frame)

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert scale == 1.0
    assert padding == (0, 80)
    np.testing.assert_allclose(tensor[0, :, 100, 100], np.array([30, 20, 10]) / 255, rtol=0, atol=1e-6)
    np.testing.assert_allclose(tensor[0, :, 0, 0], np.full(3, 114 / 255), rtol=0, atol=1e-6)


def test_behavior_output_decoder_uses_five_class_order_and_removes_letterbox_padding():
    decode = _contract_helper("decode_behavior_output")
    output = np.zeros((1, 9, 8400), dtype=np.float32)
    output[0, :4, 0] = (320, 320, 100, 200)
    output[0, 4, 0] = 0.9
    output[0, :4, 1] = (560, 320, 80, 100)
    output[0, 8, 1] = 0.8
    output[0, :4, 2] = (320, 320, 100, 200)  # same-class overlap should be suppressed by NMS
    output[0, 4, 2] = 0.7
    output[0, :4, 3] = (120, 120, 20, 20)
    output[0, 4, 3] = 0.2  # below the configured confidence threshold

    detections = decode(output, (480, 640), confidence_threshold=0.25, nms_iou_threshold=0.7)

    assert [(d.class_id, d.class_name) for d in detections] == [(0, "phone"), (4, "seatbelt")]
    assert [d.confidence for d in detections] == pytest.approx([0.9, 0.8])
    assert detections[0].bbox == pytest.approx([270, 140, 370, 340])
    assert detections[1].bbox == pytest.approx([520, 190, 600, 290])


def test_behavior_decoder_keeps_overlapping_different_classes():
    decode = _contract_helper("decode_behavior_output")
    output = np.zeros((1, 9, 8400), dtype=np.float32)
    output[0, :4, 0] = (320, 320, 100, 200)
    output[0, 4, 0] = 0.9
    output[0, :4, 1] = (320, 320, 100, 200)
    output[0, 5, 1] = 0.85

    detections = decode(output, (480, 640), confidence_threshold=0.25, nms_iou_threshold=0.7)

    assert [d.class_name for d in detections] == ["phone", "cigarette"]
    assert [d.confidence for d in detections] == pytest.approx([0.9, 0.85])


def test_behavior_output_decoder_rejects_unexpected_output_shape():
    decode = _contract_helper("decode_behavior_output")
    with pytest.raises(ValueError, match="shape"):
        decode(np.zeros((1, 8, 8400), dtype=np.float32), (480, 640))


def test_face_crop_margin_and_drowsiness_preprocessing_match_model_contract():
    bounds = _contract_helper("face_crop_bounds")
    preprocess = _contract_helper("preprocess_drowsiness_face")
    frame = np.empty((100, 200, 3), dtype=np.uint8)
    frame[:] = (10, 128, 250)

    assert bounds((100, 200), (50, 30, 100, 80)) == (50, 30, 101, 80)
    tensor = preprocess(frame)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    expected_rgb = np.array([
        (250 / 255 - 0.485) / 0.229,
        (128 / 255 - 0.456) / 0.224,
        (10 / 255 - 0.406) / 0.225,
    ], dtype=np.float32)
    np.testing.assert_allclose(tensor[0, :, 112, 112], expected_rgb, rtol=0, atol=1e-5)


def test_inference_engine_reports_the_two_onnx_pipelines_independently(tmp_path):
    behavior = tmp_path / "B_best.onnx"
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    behavior.write_bytes(b"synthetic test placeholder")
    drowsiness.write_bytes(b"synthetic test placeholder")
    yunet.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_device="cpu", ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=drowsiness,
        face_detector_model_path=yunet, inference_provider="cpu",
        camera_width=640, camera_height=480, ai_stale_timeout_seconds=2,
        data_dir=tmp_path / "runtime",
    )

    engine = InferenceEngine(
        settings,
        session_factory=lambda path, _providers, _cache, _threads: FakeSession(path),
        face_detector_factory=lambda *_args: FakeFaceDetector(np.array([[50, 30, 50, 50, 0.95]], dtype=np.float32)),
    )
    status = engine.initialize()

    assert status["behavior_model_status"] == "available"
    assert status["drowsiness_model_status"] == "available"
    assert status["behavior_provider"] == "CPUExecutionProvider"
    assert status["drowsiness_provider"] == "CPUExecutionProvider"


def test_two_pipelines_emit_independent_timestamped_detections_and_status(tmp_path):
    behavior = tmp_path / "B_best.onnx"
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    for path in (behavior, drowsiness, yunet):
        path.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=drowsiness,
        face_detector_model_path=yunet, inference_provider="cpu", inference_threads=1,
        behavior_confidence_threshold=0.25, behavior_nms_iou_threshold=0.7,
        yunet_score_threshold=0.6, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )
    engine = InferenceEngine(
        settings,
        session_factory=lambda path, _providers, _cache, _threads: FakeSession(path),
        face_detector_factory=lambda *_args: FakeFaceDetector(np.array([[50, 30, 50, 50, 0.95]], dtype=np.float32)),
    )
    engine.initialize()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    captured = datetime.now(timezone.utc)
    result = engine.process(Frame(8, captured, 1.0, frame))

    assert result is not None and result.timestamp == captured
    assert {(row.pipeline, row.class_name) for row in result.detections} == {
        ("behavior", "phone"), ("drowsiness", "eyes_closed"),
    }
    status = engine.status()
    assert status["model_status"] == "available"
    assert status["behavior_model_status"] == status["drowsiness_model_status"] == "available"
    assert status["drowsiness_state"] == "eyes_closed"
    assert status["drowsiness_face_detected"] is True


def test_drowsiness_fps_history_append_uses_status_lock(tmp_path):
    behavior = tmp_path / "B_best.onnx"
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    for path in (behavior, drowsiness, yunet):
        path.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=drowsiness,
        face_detector_model_path=yunet, inference_provider="cpu", inference_threads=1,
        behavior_confidence_threshold=0.25, behavior_nms_iou_threshold=0.7,
        yunet_score_threshold=0.6, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )
    engine = InferenceEngine(
        settings,
        session_factory=lambda path, _providers, _cache, _threads: FakeSession(path),
        face_detector_factory=lambda *_args: FakeFaceDetector(np.array([[50, 30, 50, 50, 0.95]], dtype=np.float32)),
    )
    engine.initialize()

    class TrackingLock:
        def __init__(self):
            self.lock = threading.Lock()
            self.owner: int | None = None

        def __enter__(self):
            self.lock.acquire()
            self.owner = threading.get_ident()
            return self

        def __exit__(self, _exc_type, _exc_value, _traceback):
            self.owner = None
            self.lock.release()

        def held_by_current_thread(self):
            return self.owner == threading.get_ident()

    tracking_lock = TrackingLock()
    setattr(engine, "_lock", tracking_lock)

    class LockCheckingDeque(deque):
        def __init__(self, lock):
            super().__init__(maxlen=60)
            self.lock = lock

        def append(self, value):
            assert self.lock.held_by_current_thread()
            super().append(value)

    engine._drowsiness_calls = LockCheckingDeque(tracking_lock)
    result = engine.process(Frame(31, datetime.now(timezone.utc), 3.1, np.zeros((480, 640, 3), dtype=np.uint8)))

    assert result is not None
    status = engine.status()
    assert status["drowsiness_model_status"] == "available"
    assert len(engine._drowsiness_calls) == 1


def test_missing_face_is_unknown_and_does_not_stop_behavior_pipeline(tmp_path):
    behavior = tmp_path / "B_best.onnx"
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    for path in (behavior, drowsiness, yunet):
        path.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=drowsiness,
        face_detector_model_path=yunet, inference_provider="cpu", inference_threads=1,
        behavior_confidence_threshold=0.25, behavior_nms_iou_threshold=0.7,
        yunet_score_threshold=0.6, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )
    engine = InferenceEngine(
        settings,
        session_factory=lambda path, _providers, _cache, _threads: FakeSession(path),
        face_detector_factory=lambda *_args: FakeFaceDetector(None),
    )
    engine.initialize()
    result = engine.process(Frame(9, datetime.now(timezone.utc), 2.0, np.zeros((480, 640, 3), dtype=np.uint8)))

    assert result is not None
    assert result.drowsiness_state == "unknown"
    assert result.drowsiness_confidence is None
    assert result.drowsiness_face_detected is False
    assert {item.pipeline for item in result.detections} == {"behavior"}


@pytest.mark.parametrize(("provider", "reason"), [
    ("cuda", "cuda_provider_not_selected"),
    ("tensorrt", "tensorrt_provider_not_selected"),
])
def test_explicit_accelerator_request_rejects_cpu_only_session(tmp_path, provider, reason):
    behavior = tmp_path / "B_best.onnx"
    behavior.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=None, face_detector_model_path=None,
        inference_provider=provider, inference_threads=1, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )
    engine = InferenceEngine(settings, session_factory=lambda path, *_args: FakeSession(path))

    status = engine.initialize()

    assert status["behavior_model_status"] == "error"
    assert status["behavior_unavailable_reason"] == reason
    assert status["behavior_provider"] is None


def test_explicit_accelerator_session_disables_automatic_fallback(tmp_path):
    behavior = tmp_path / "B_best.onnx"
    behavior.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=None, face_detector_model_path=None,
        inference_provider="cuda", inference_threads=1, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )

    class CudaSession(FakeSession):
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    session = CudaSession(behavior)
    engine = InferenceEngine(settings, session_factory=lambda _path, *_args: session)

    status = engine.initialize()

    assert status["behavior_model_status"] == "available"
    assert status["behavior_provider"] == "CUDAExecutionProvider"
    assert session.fallback_disabled is True


def test_explicit_provider_selection_fails_closed_and_uses_device_local_tensorrt_cache(tmp_path):
    plan = inference._provider_plan("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"], tmp_path / "cpu-cache")
    assert plan == ["CPUExecutionProvider"]
    with pytest.raises(inference.ExecutionProviderUnavailable, match="cuda_provider_unavailable"):
        inference._provider_plan("cuda", ["CPUExecutionProvider"], tmp_path / "cuda-cache")
    unavailable_cache = tmp_path / "unavailable-tensorrt-cache"
    with pytest.raises(inference.ExecutionProviderUnavailable, match="tensorrt_provider_unavailable"):
        inference._provider_plan("tensorrt", ["CPUExecutionProvider"], unavailable_cache)
    assert not unavailable_cache.exists()

    cache = tmp_path / "runtime" / "onnxruntime-cache"
    plan = inference._provider_plan(
        "tensorrt", ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"], cache,
    )
    assert plan[0][0] == "TensorrtExecutionProvider"
    assert plan[0][1]["trt_engine_cache_enable"] is True
    assert plan[0][1]["trt_engine_cache_path"] == str(cache)
    assert plan[1:] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert cache.is_dir()


def test_log_callback_failure_does_not_abort_pipeline_initialization(tmp_path, caplog):
    behavior = tmp_path / "B_best.onnx"
    behavior.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=None, face_detector_model_path=None,
        inference_provider="cpu", data_dir=tmp_path / "runtime",
    )

    def fail_log(_level, _message):
        raise OSError("log persistence unavailable")

    engine = InferenceEngine(
        settings, session_factory=lambda path, *_args: FakeSession(path), on_log=fail_log,
    )

    status = engine.initialize()

    assert status["behavior_model_status"] == "available"
    assert "Inference log callback failed" in caplog.text


def test_result_callback_failure_does_not_escape_or_disable_pipeline(tmp_path, caplog):
    behavior = tmp_path / "B_best.onnx"
    behavior.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=None, face_detector_model_path=None,
        inference_provider="cpu", camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )
    callback_calls = 0

    def fail_result(_result):
        nonlocal callback_calls
        callback_calls += 1
        raise OSError("event persistence unavailable")

    engine = InferenceEngine(
        settings, session_factory=lambda path, *_args: FakeSession(path), on_result=fail_result,
    )
    engine.initialize()
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)

    first = engine.process(Frame(10, datetime.now(timezone.utc), 1.0, pixels))
    second = engine.process(Frame(11, datetime.now(timezone.utc), 1.1, pixels))

    assert first is not None and second is not None
    assert callback_calls == 2
    assert engine.latest_result() == second
    assert engine.status()["behavior_model_status"] == "available"
    assert sum("Inference result callback failed" in record.message for record in caplog.records) == 1


def test_annotation_failure_uses_original_frame_jpeg(monkeypatch):
    frame = Frame(7, datetime.now(timezone.utc), 1.0, np.zeros((8, 8, 3), dtype=np.uint8), b"original-jpeg")

    def fail_import(_name):
        raise OSError("synthetic OpenCV failure")

    monkeypatch.setattr(inference.importlib, "import_module", fail_import)

    assert InferenceEngine._annotate(frame, [inference.Detection(0, "phone", 0.9, [1, 1, 4, 4])]) == b"original-jpeg"


def test_missing_behavior_weights_do_not_block_drowsiness_pipeline(tmp_path):
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    drowsiness.write_bytes(b"synthetic test placeholder")
    yunet.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=tmp_path / "missing-behavior.onnx",
        drowsiness_model_path=drowsiness, face_detector_model_path=yunet,
        inference_provider="cpu", inference_threads=1, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )
    engine = InferenceEngine(
        settings,
        session_factory=lambda path, *_args: FakeSession(path),
        face_detector_factory=lambda *_args: FakeFaceDetector(None),
    )

    status = engine.initialize()

    assert status["behavior_model_status"] == "missing"
    assert status["drowsiness_model_status"] == "available"
    assert status["model_status"] == "partial"


def test_all_missing_model_weights_report_missing_and_return_no_result(tmp_path):
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    yunet.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=tmp_path / "missing-behavior.onnx",
        drowsiness_model_path=tmp_path / "missing-drowsiness.onnx",
        face_detector_model_path=yunet, inference_provider="cpu", inference_threads=1,
        camera_width=640, camera_height=480, ai_stale_timeout_seconds=2,
        data_dir=tmp_path / "runtime",
    )
    callbacks = []
    engine = InferenceEngine(settings, on_result=callbacks.append)

    status = engine.initialize()
    result = engine.process(Frame(19, datetime.now(timezone.utc), 1.9, np.zeros((480, 640, 3), dtype=np.uint8)))

    assert status["behavior_model_status"] == "missing"
    assert status["drowsiness_model_status"] == "missing"
    assert status["behavior_unavailable_reason"] == "model_weights_missing"
    assert status["drowsiness_unavailable_reason"] == "drowsiness_weights_missing"
    assert status["model_status"] == "missing"
    assert result is None
    assert callbacks == []


def test_behavior_session_initialization_error_is_isolated_from_drowsiness(tmp_path):
    behavior = tmp_path / "B_best.onnx"
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    for path in (behavior, drowsiness, yunet):
        path.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=drowsiness,
        face_detector_model_path=yunet, inference_provider="cpu", inference_threads=1,
        camera_width=640, camera_height=480, ai_stale_timeout_seconds=2,
        data_dir=tmp_path / "runtime",
    )

    def session_factory(path, *_args):
        if path.name == "B_best.onnx":
            raise inference.ExecutionProviderUnavailable("cuda_provider_unavailable")
        return FakeSession(path)

    engine = InferenceEngine(
        settings, session_factory=session_factory,
        face_detector_factory=lambda *_args: FakeFaceDetector(None),
    )

    status = engine.initialize()

    assert status["behavior_model_status"] == "error"
    assert status["behavior_unavailable_reason"] == "cuda_provider_unavailable"
    assert status["drowsiness_model_status"] == "available"
    assert status["model_status"] == "partial"


def test_inference_worker_continues_after_unexpected_process_error(monkeypatch, caplog):
    engine = InferenceEngine(SimpleNamespace())
    frames = [
        Frame(1, datetime.now(timezone.utc), 1.0, np.zeros((2, 2, 3), dtype=np.uint8)),
        Frame(2, datetime.now(timezone.utc), 2.0, np.zeros((2, 2, 3), dtype=np.uint8)),
    ]

    class TwoFrameCamera:
        def __init__(self):
            self.calls = 0

        def wait_for_frame(self, _sequence, timeout):
            self.calls += 1
            if self.calls == 1:
                return frames[0]
            if self.calls == 2:
                engine._stop.set()
                return frames[1]
            return None

    calls = []

    def fail_first_frame(frame):
        calls.append(frame.sequence)
        if frame.sequence == 1:
            raise RuntimeError("synthetic result construction failure")

    monkeypatch.setattr(engine, "process", fail_first_frame)
    engine._camera = cast(Any, TwoFrameCamera())
    engine._stop.clear()

    engine._inference_loop()

    assert calls == [1, 2]
    assert "Inference frame processing failed (RuntimeError)" in caplog.text


def test_behavior_runtime_error_fail_stops_only_affected_pipeline(tmp_path):
    behavior = tmp_path / "B_best.onnx"
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    for path in (behavior, drowsiness, yunet):
        path.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=drowsiness,
        face_detector_model_path=yunet, inference_provider="cpu", inference_threads=1,
        behavior_confidence_threshold=0.25, behavior_nms_iou_threshold=0.7,
        yunet_score_threshold=0.6, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )

    class FailsAfterWarmup(FakeSession):
        def __init__(self, path):
            super().__init__(path)
            self.calls = 0

        def run(self, names, inputs):
            if self.path.name == "B_best.onnx":
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("synthetic execution failure")
            return super().run(names, inputs)

    sessions = {}

    def session_factory(path, *_args):
        session = FailsAfterWarmup(path)
        sessions[path.name] = session
        return session

    engine = InferenceEngine(
        settings,
        session_factory=session_factory,
        face_detector_factory=lambda *_args: FakeFaceDetector(None),
    )
    engine.initialize()
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)

    first = engine.process(Frame(20, datetime.now(timezone.utc), 2.0, pixels))
    second = engine.process(Frame(21, datetime.now(timezone.utc), 2.1, pixels))

    assert first is not None and first.detections == [] and first.drowsiness_face_detected is False
    assert second is not None and second.detections == [] and second.drowsiness_face_detected is False
    status = engine.status()
    assert sessions["B_best.onnx"].calls == 2  # initialization warmup plus one failing frame; no automatic retry
    assert status["behavior_model_status"] == "error"
    assert status["drowsiness_model_status"] == "available"
    assert status["model_status"] == "partial"
