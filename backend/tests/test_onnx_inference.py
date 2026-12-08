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


# ---------------------------------------------------------------------------
# Eye-crop open/closed classifier
# ---------------------------------------------------------------------------

def _yunet_row(right_eye, left_eye, box=(50, 30, 150, 150), score=0.95):
    x, y, w, h = box
    return np.array([
        x, y, w, h, *right_eye, *left_eye,
        (right_eye[0] + left_eye[0]) / 2, (right_eye[1] + left_eye[1]) / 2 + 20,
        right_eye[0] + 5, right_eye[1] + 45, left_eye[0] - 5, left_eye[1] + 45, score,
    ], dtype=np.float32)


class FakeEyeSession:
    """Eye-state session: p(closed) per crop chosen by the test; records the input batch."""

    def __init__(self, closed=(0.9, 0.8), shape=("batch", 3, 64, 64), outputs=("batch", 2), fail=False):
        self._inputs = [SimpleNamespace(name="input", shape=list(shape), type="tensor(float)")]
        self._outputs = [SimpleNamespace(name="logits", shape=list(outputs), type="tensor(float)")]
        self.closed = closed
        self.fail = fail
        self.batches: list[Any] = []

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _names, inputs):
        batch = next(iter(inputs.values()))
        self.batches.append(batch)
        if self.fail and len(self.batches) > 1:  # warm-up succeeds, runtime fails
            raise RuntimeError("synthetic eye-session failure")
        p = np.resize(np.asarray(self.closed, dtype=np.float64), batch.shape[0])
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return [np.stack([np.zeros_like(p), np.log(p / (1 - p))], axis=1).astype(np.float32)]


class FaceLogitsSession(FakeSession):
    def __init__(self, path, logits):
        super().__init__(path)
        self.logits = logits

    def run(self, names, inputs):
        if self.path.name == "B_best.onnx":
            return super().run(names, inputs)
        return [np.array([self.logits], dtype=np.float32)]


def _eye_engine(tmp_path, eye_session=None, face_logits=(4.0, 0.0, 0.0), faces=None, eye_file=True):
    behavior = tmp_path / "B_best.onnx"
    drowsiness = tmp_path / "drowsiness_efficientnet_b0.onnx"
    yunet = tmp_path / "face_detection_yunet_2023mar.onnx"
    eye = tmp_path / "eye_state_mobilenetv3s.onnx"
    for path in (behavior, drowsiness, yunet):
        path.write_bytes(b"synthetic test placeholder")
    if eye_file:
        eye.write_bytes(b"synthetic test placeholder")
    settings = SimpleNamespace(
        model_path=None, model_class_map={}, ai_model_version=None,
        behavior_model_path=behavior, drowsiness_model_path=drowsiness,
        face_detector_model_path=yunet, eye_state_model_path=eye, eye_closed_threshold=0.5, inference_provider="cpu",
        inference_threads=1, behavior_confidence_threshold=0.25, behavior_nms_iou_threshold=0.7,
        yunet_score_threshold=0.6, camera_width=640, camera_height=480,
        ai_stale_timeout_seconds=2, data_dir=tmp_path / "runtime",
    )
    eye_session = eye_session or FakeEyeSession()

    def factory(path, _providers, _cache, _threads):
        if path.name == eye.name:
            return eye_session
        return FaceLogitsSession(path, list(face_logits))

    if faces is None:
        faces = np.array([_yunet_row((100, 80), (160, 80))])
    engine = InferenceEngine(
        settings, session_factory=factory,
        face_detector_factory=lambda *_args: FakeFaceDetector(faces),
    )
    engine.initialize()
    return engine, eye_session


def test_eye_crops_level_face_geometry_order_and_mirror():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[78:83, 98:103] = 200    # right-eye blob (image left)
    frame[78:83, 158:163] = 90    # left-eye blob (image right)
    frame[79:82, 168:171] = 255   # marker on the outer side of the left eye
    crops, boxes = inference.eye_crops(frame, _yunet_row((100, 80), (160, 80)))

    assert [crop.shape for crop in crops] == [(64, 64), (64, 64)]
    assert [crop.dtype for crop in crops] == [np.uint8, np.uint8]
    assert crops[0][32, 32] == 200 and crops[1][32, 32] == 90  # right eye first, then left
    marker_x = np.flatnonzero((crops[1] > 240).any(axis=0))
    assert marker_x.size and marker_x.mean() < 32  # outer side of the left eye is mirrored to the crop's left
    # side = 0.6 x inter-eye distance (60 px) = 36 px, centred on each eye, axis-aligned when level
    assert boxes[0] == pytest.approx([82, 62, 118, 98])
    assert boxes[1] == pytest.approx([142, 62, 178, 98])
    assert boxes[0][2] <= boxes[1][0]  # right eye box lies left of the left eye box in the image


def test_eye_crop_rotation_levels_eye_line_and_box_bounds_the_rotated_square():
    frame = np.zeros((240, 320), dtype=np.uint8)
    right, left = (100.0, 100.0), (160.0, 130.0)  # tilted head
    frame[95:106, 95:106] = 200
    crops, boxes = inference.eye_crops(frame, _yunet_row(right, left))

    assert crops[0][32, 32] == 200
    distance = float(np.hypot(60, 30))
    side = 0.6 * distance
    angle = np.arctan2(30, 60)
    extent = side * (abs(np.cos(angle)) + abs(np.sin(angle)))  # axis-aligned bound of a rotated square
    for box, centre in zip(boxes, (right, left)):
        assert box[2] - box[0] == pytest.approx(extent, rel=1e-4)
        assert box[3] - box[1] == pytest.approx(extent, rel=1e-4)
        assert (box[0] + box[2]) / 2 == pytest.approx(centre[0])
        assert (box[1] + box[3]) / 2 == pytest.approx(centre[1])
    # the eye line is level in the crop: a line drawn between the eyes stays on the crop's middle row
    line = np.zeros((240, 320), dtype=np.uint8)
    cv2 = pytest.importorskip("cv2")
    cv2.line(line, (100, 100), (160, 130), 255, 1)
    crop_line, _ = inference.eye_crops(line, _yunet_row(right, left))
    rows = np.nonzero(crop_line[0][:, 40:] > 64)[0]
    assert rows.size and abs(rows.mean() - 31.5) < 2


def test_eye_boxes_are_clamped_to_the_frame():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    _crops, boxes = inference.eye_crops(frame, _yunet_row((4, 3), (150, 118), box=(0, 0, 160, 120)))
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 <= x2 <= 160
        assert 0 <= y1 <= y2 <= 120


def test_eye_crops_reject_degenerate_landmarks():
    with pytest.raises(ValueError):
        inference.eye_crops(np.zeros((50, 50), dtype=np.uint8), _yunet_row((20, 20), (20, 20)))


def test_eye_preprocessing_is_gray_copied_to_three_imagenet_channels():
    crop = np.full((64, 64), 128, dtype=np.uint8)
    tensor = inference.preprocess_eye_crops([crop, crop])
    assert tensor.shape == (2, 3, 64, 64) and tensor.dtype == np.float32
    expected = (128 / 255 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(tensor[1, :, 10, 10], expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize(("closed", "state", "confidence"), [
    ((0.9, 0.7), "eyes_closed", 0.8),
    ((0.6, 0.4), "eyes_closed", 0.5),   # mean exactly at threshold counts as closed
    ((0.9, 0.05), "eyes_open", 0.525),  # one closed eye alone is not enough
    ((0.1, 0.2), "eyes_open", 0.85),
])
def test_eye_decision_uses_mean_closed_probability_of_both_eyes(closed, state, confidence):
    assert inference.decide_eye_state(closed, 0.5) == (state, pytest.approx(confidence))


def test_eye_closed_threshold_is_configurable(tmp_path):
    # mean p(closed) 0.8: open at 0.87, closed at 0.5
    engine, _ = _eye_engine(tmp_path, FakeEyeSession(closed=(0.9, 0.7)))
    engine.settings.eye_closed_threshold = 0.87
    result = engine.process(Frame(8, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))
    assert result is not None and result.drowsiness_state == "eyes_open"
    assert result.drowsiness_confidence == pytest.approx(0.2)
    assert [d.class_name for d in result.detections if d.pipeline == "drowsiness"] == ["eyes_open", "eyes_open"]
    engine.settings.eye_closed_threshold = 0.5
    result = engine.process(Frame(9, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))
    assert result is not None and result.drowsiness_state == "eyes_closed"


def test_eye_closed_threshold_setting_reads_config_and_env(tmp_path, monkeypatch):
    from app.config import load_settings
    config = tmp_path / "config.yaml"
    config.write_text("ai:\n  eye_closed_threshold: 0.7\n", encoding="utf-8")
    monkeypatch.delenv("AIDAS_EYE_CLOSED_THRESHOLD", raising=False)
    assert load_settings(config).eye_closed_threshold == pytest.approx(0.7)
    monkeypatch.setenv("AIDAS_EYE_CLOSED_THRESHOLD", "0.9")
    assert load_settings(config).eye_closed_threshold == pytest.approx(0.9)
    monkeypatch.setenv("AIDAS_EYE_CLOSED_THRESHOLD", "1.5")
    with pytest.raises(ValueError):
        load_settings(config)


def test_eye_model_sets_state_and_emits_one_box_per_eye(tmp_path):
    engine, eye_session = _eye_engine(tmp_path, FakeEyeSession(closed=(0.9, 0.7)), face_logits=(4.0, 0.0, 0.0))
    status = engine.status()
    assert status["eye_state_model_status"] == "available"
    result = engine.process(Frame(1, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))

    assert result is not None
    assert result.drowsiness_state == "eyes_closed"  # face classifier said eyes_open; eye model wins
    assert result.drowsiness_confidence == pytest.approx(0.8)
    assert result.drowsiness_face_bbox == pytest.approx([50, 30, 200, 180])
    eyes = [d for d in result.detections if d.pipeline == "drowsiness"]
    assert [d.class_name for d in eyes] == ["eyes_closed", "eyes_closed"]
    assert [d.confidence for d in eyes] == pytest.approx([0.9, 0.7])
    assert eyes[0].bbox == pytest.approx([82, 62, 118, 98])
    assert eyes[1].bbox == pytest.approx([142, 62, 178, 98])
    assert eye_session.batches[-1].shape == (2, 3, 64, 64)  # both eyes in one batch
    assert len(engine.status()["drowsiness_detections"]) == 2


def test_face_classifier_yawn_overrides_eye_model_with_one_face_box(tmp_path):
    engine, eye_session = _eye_engine(tmp_path, face_logits=(0.0, 0.0, 5.0))
    runs_before = len(eye_session.batches)
    result = engine.process(Frame(2, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))

    assert result is not None and result.drowsiness_state == "yawn"
    eyes = [d for d in result.detections if d.pipeline == "drowsiness"]
    assert len(eyes) == 1 and eyes[0].class_name == "yawn"
    assert eyes[0].bbox == pytest.approx([50, 30, 200, 180])
    assert len(eye_session.batches) == runs_before


def test_missing_eye_model_keeps_face_classifier_behaviour(tmp_path):
    engine, _ = _eye_engine(tmp_path, face_logits=(0.0, 4.0, 0.0), eye_file=False)
    assert engine.status()["eye_state_model_status"] == "missing"
    result = engine.process(Frame(3, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))

    assert result is not None and result.drowsiness_state == "eyes_closed"
    eyes = [d for d in result.detections if d.pipeline == "drowsiness"]
    assert len(eyes) == 1 and eyes[0].model_name == "EfficientNet-B0"
    assert eyes[0].bbox == pytest.approx([50, 30, 200, 180])


def test_eye_model_contract_mismatch_falls_back_to_face_classifier(tmp_path):
    engine, _ = _eye_engine(tmp_path, FakeEyeSession(shape=("batch", 3, 224, 224)), face_logits=(4.0, 0.0, 0.0))
    status = engine.status()
    assert status["eye_state_model_status"] == "error"
    assert status["eye_state_unavailable_reason"] == "eye_state_input_contract_mismatch"
    assert status["drowsiness_model_status"] == "available"
    result = engine.process(Frame(4, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))
    assert result is not None and result.drowsiness_state == "eyes_open"


def test_eye_runtime_failure_falls_back_without_stopping_drowsiness(tmp_path):
    engine, _ = _eye_engine(tmp_path, FakeEyeSession(fail=True), face_logits=(4.0, 0.0, 0.0))
    result = engine.process(Frame(5, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))

    assert result is not None and result.drowsiness_state == "eyes_open"
    status = engine.status()
    assert status["eye_state_model_status"] == "error"
    assert status["drowsiness_model_status"] == "available"


def test_face_without_landmarks_falls_back_to_face_classifier(tmp_path):
    faces = np.array([[50, 30, 50, 50, 0.95]], dtype=np.float32)
    engine, _ = _eye_engine(tmp_path, face_logits=(0.0, 4.0, 0.0), faces=faces)
    result = engine.process(Frame(6, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))
    assert result is not None and result.drowsiness_state == "eyes_closed"
    assert len([d for d in result.detections if d.pipeline == "drowsiness"]) == 1


def test_server_overlay_draws_two_small_eye_boxes():
    cv2 = pytest.importorskip("cv2")
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = Frame(7, datetime.now(timezone.utc), 1.0, pixels)
    eyes = [
        inference.Detection(1, "eyes_closed", 0.9, [282, 202, 318, 238], "drowsiness", inference.EYE_STATE_MODEL_NAME),
        inference.Detection(1, "eyes_closed", 0.8, [342, 202, 378, 238], "drowsiness", inference.EYE_STATE_MODEL_NAME),
    ]
    jpeg = InferenceEngine._annotate(frame, eyes)
    assert jpeg is not None
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    drawn = image.max(axis=2) > 60
    for x1, y1, x2, y2 in ([282, 202, 318, 238], [342, 202, 378, 238]):
        assert drawn[y1, (x1 + x2) // 2] and drawn[y2, (x1 + x2) // 2]  # box edges
        assert not drawn[(y1 + y2) // 2, (x1 + x2) // 2]               # eye itself not covered
    assert drawn[190:200, 282:330].any()   # first label above the first box
    assert drawn[242:256, 342:390].any()   # second label below the second box


def test_eye_closed_threshold_defaults_to_0_70(tmp_path):
    from app.config import load_settings
    config = tmp_path / "config.yaml"
    config.write_text("ai: {}\n", encoding="utf-8")
    assert load_settings(config).eye_closed_threshold == pytest.approx(0.70)
    engine, _ = _eye_engine(tmp_path, FakeEyeSession(closed=(0.8, 0.62)))  # mean 0.71
    del engine.settings.eye_closed_threshold  # engine falls back to the module default
    result = engine.process(Frame(10, datetime.now(timezone.utc), 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))
    assert result is not None and result.drowsiness_state == "eyes_closed"
