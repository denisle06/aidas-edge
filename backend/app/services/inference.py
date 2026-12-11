from __future__ import annotations

import importlib
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .camera import CameraManager, Frame


logger = logging.getLogger(__name__)

BEHAVIOR_CLASSES = ("phone", "cigarette", "drinking", "eating", "seatbelt")
DROWSINESS_CLASSES = ("eyes_open", "eyes_closed", "yawn")
YUNET_MARGIN = (0.001, 0.008, 0.027, 0.006)  # left, top, right, bottom
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
EYE_CROP_SIZE = 64
EYE_CROP_SIDE_FRACTION = 0.6  # square side as a fraction of the inter-eye distance
EYE_CLOSED_THRESHOLD = 0.70  # chosen on validation (RT-BENE ~85% closed recall, ~7% false-closed)
EYE_STATE_MODEL_NAME = "MobileNetV3-S eye"


class ModelContractError(ValueError):
    pass


class ExecutionProviderUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]
    pipeline: str = "behavior"
    model_name: str = "YOLO26n"
    model_version: str | None = None


@dataclass(frozen=True)
class InferenceResult:
    frame_sequence: int
    timestamp: datetime
    detections: list[Detection]
    latency_ms: float
    source: str = "edge-dms"
    preview_jpeg: bytes | None = None
    drowsiness_state: str = "unknown"
    drowsiness_confidence: float | None = None
    drowsiness_face_detected: bool | None = None
    drowsiness_face_bbox: list[float] | None = None
    behavior_latency_ms: float | None = None
    drowsiness_latency_ms: float | None = None


def preprocess_behavior_frame(frame: Any, size: int = 640) -> tuple[Any, float, tuple[int, int]]:
    """Match the supplied B_best contract: BGR, 114 letterbox, RGB /255, NCHW."""
    np = importlib.import_module("numpy")
    cv2 = importlib.import_module("cv2")
    if getattr(frame, "ndim", None) != 3 or frame.shape[2] != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError("behavior input must be a non-empty BGR image with three channels")
    height, width = frame.shape[:2]
    scale = size / max(height, width)
    resized_width, resized_height = round(width * scale), round(height * scale)
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - resized_width) // 2, (size - resized_height) // 2
    canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    return tensor, scale, (pad_x, pad_y)


def decode_behavior_output(
    output: Any,
    frame_shape: tuple[int, ...],
    confidence_threshold: float = 0.25,
    nms_iou_threshold: float = 0.7,
) -> list[Detection]:
    """Decode the fixed [1,9,8400] non-end-to-end B_best output to source-frame boxes."""
    np = importlib.import_module("numpy")
    cv2 = importlib.import_module("cv2")
    values = np.asarray(output)
    if values.shape != (1, 9, 8400):
        raise ValueError(f"behavior output shape must be [1,9,8400], got {values.shape}")
    if len(frame_shape) < 2 or frame_shape[0] < 1 or frame_shape[1] < 1:
        raise ValueError("frame_shape must contain positive height and width")
    if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if not math.isfinite(nms_iou_threshold) or not 0 <= nms_iou_threshold <= 1:
        raise ValueError("nms_iou_threshold must be between 0 and 1")

    height, width = frame_shape[:2]
    scale = 640 / max(height, width)
    resized_width, resized_height = round(width * scale), round(height * scale)
    pad_x, pad_y = (640 - resized_width) // 2, (640 - resized_height) // 2
    candidates = values[0].T
    scores = candidates[:, 4:]
    finite_rows = np.isfinite(candidates).all(axis=1)
    class_ids = scores.argmax(axis=1)
    confidence = scores[np.arange(len(scores)), class_ids]
    selected = finite_rows & np.isfinite(confidence) & (confidence >= confidence_threshold)
    if not selected.any():
        return []
    selected_rows = candidates[selected]
    selected_classes = class_ids[selected]
    selected_scores = confidence[selected]
    centers_x, centers_y, box_widths, box_heights = selected_rows[:, :4].T
    boxes = np.stack((centers_x - box_widths / 2, centers_y - box_heights / 2, box_widths, box_heights), axis=1)
    # Suppress duplicate boxes only within a class; overlapping detections from
    # different behavior classes are independent model outputs.
    kept_indices: list[int] = []
    for class_id in np.unique(selected_classes):
        class_indices = np.flatnonzero(selected_classes == class_id)
        class_nms = cv2.dnn.NMSBoxes(
            boxes[class_indices].tolist(), selected_scores[class_indices].astype(float).tolist(),
            confidence_threshold, nms_iou_threshold,
        )
        if class_nms is None or len(class_nms) == 0:
            continue
        kept_indices.extend(
            int(class_indices[int(item)]) for item in np.asarray(class_nms).reshape(-1)
        )
    if not kept_indices:
        return []
    kept_indices.sort(key=lambda index: (-float(selected_scores[index]), index))
    detections: list[Detection] = []
    for index in kept_indices:
        x, y, box_width, box_height = boxes[index]
        x1 = min(float(width), max(0.0, (float(x) - pad_x) / scale))
        y1 = min(float(height), max(0.0, (float(y) - pad_y) / scale))
        x2 = min(float(width), max(0.0, (float(x + box_width) - pad_x) / scale))
        y2 = min(float(height), max(0.0, (float(y + box_height) - pad_y) / scale))
        if x2 <= x1 or y2 <= y1:
            continue
        class_id = int(selected_classes[index])
        detections.append(Detection(
            class_id, BEHAVIOR_CLASSES[class_id], float(selected_scores[index]),
            [x1, y1, x2, y2], "behavior", "YOLO26n",
        ))
    return detections


def face_crop_bounds(frame_shape: tuple[int, ...], bbox: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Apply the supplied YuNet crop margins and clip to the original frame."""
    if len(frame_shape) < 2 or frame_shape[0] < 1 or frame_shape[1] < 1:
        raise ValueError("frame_shape must contain positive height and width")
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise ValueError("face bbox must be finite and have positive area")
    left, top, right, bottom = YUNET_MARGIN
    box_width, box_height = x2 - x1, y2 - y1
    crop_x1 = max(0, round(x1 - box_width * left))
    crop_y1 = max(0, round(y1 - box_height * top))
    crop_x2 = min(width, round(x2 + box_width * right))
    crop_y2 = min(height, round(y2 + box_height * bottom))
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        raise ValueError("face bbox is outside the frame")
    return crop_x1, crop_y1, crop_x2, crop_y2


def preprocess_drowsiness_face(crop: Any) -> Any:
    """Match the supplied EfficientNet contract: RGB, 256 black-pad, 224 center crop, ImageNet norm."""
    np = importlib.import_module("numpy")
    cv2 = importlib.import_module("cv2")
    if getattr(crop, "ndim", None) != 3 or crop.shape[2] != 3 or crop.shape[0] < 1 or crop.shape[1] < 1:
        raise ValueError("drowsiness crop must be a non-empty BGR image with three channels")
    height, width = crop.shape[:2]
    scale = 256 / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    offset_y, offset_x = (256 - resized_height) // 2, (256 - resized_width) // 2
    canvas[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized
    center = canvas[16:240, 16:240]
    rgb = cv2.cvtColor(center, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.asarray(IMAGE_MEAN, dtype=np.float32)
    std = np.asarray(IMAGE_STD, dtype=np.float32)
    normalized = (rgb - mean) / std
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def eye_crop_transforms(
    face_row: Any, size: int = EYE_CROP_SIZE, side_fraction: float = EYE_CROP_SIDE_FRACTION,
) -> list[tuple[Any, Any]]:
    """Affine maps (frame -> size x size crop) and frame-space square corners for (right eye, left eye).

    YuNet row: x, y, w, h, right eye (4,5), left eye (6,7), ... The face is rotated about the eye
    midpoint so the eye line is level; each crop is a square of side ``side_fraction`` x the
    inter-eye distance centred on the eye; the left eye is mirrored horizontally.
    """
    np = importlib.import_module("numpy")
    row = np.asarray(face_row, dtype=np.float64).reshape(-1)
    if row.shape[0] < 8 or not np.isfinite(row[4:8]).all():
        raise ValueError("face row must contain finite YuNet eye landmarks")
    right, left = row[4:6], row[6:8]
    distance = float(np.hypot(*(left - right)))
    if distance < 2.0:
        raise ValueError("eye landmarks are too close together")
    angle = math.atan2(float(left[1] - right[1]), float(left[0] - right[0]))
    cos, sin = math.cos(-angle), math.sin(-angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    middle = (right + left) / 2.0
    side = side_fraction * distance
    scale = size / side
    half = side / 2.0
    square = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    transforms = []
    for eye, mirror in ((right, False), (left, True)):
        centre = rotation @ (eye - middle)
        affine = np.zeros((2, 3))
        affine[:, :2] = scale * rotation
        affine[:, 2] = scale * (-(rotation @ middle) - centre) + size / 2.0
        if mirror:
            affine[0, :] = -affine[0, :]
            affine[0, 2] += size
        corners = (rotation.T @ (square + centre).T).T + middle
        transforms.append((affine, corners))
    return transforms


def eye_crops(frame: Any, face_row: Any, size: int = EYE_CROP_SIZE) -> tuple[list[Any], list[list[float]]]:
    """Grayscale eye crops (right eye, mirrored left eye) and their [x1, y1, x2, y2] frame boxes.

    Each box is the axis-aligned bound of that eye's (possibly rotated) crop square, clipped to the frame.
    """
    np = importlib.import_module("numpy")
    cv2 = importlib.import_module("cv2")
    if getattr(frame, "ndim", None) not in (2, 3) or frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError("eye crop input must be a non-empty image")
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    crops: list[Any] = []
    boxes: list[list[float]] = []
    for affine, corners in eye_crop_transforms(face_row, size):
        crops.append(cv2.warpAffine(
            gray, affine, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        ))
        x1, y1 = corners.min(axis=0)
        x2, y2 = corners.max(axis=0)
        boxes.append([
            float(np.clip(x1, 0, width)), float(np.clip(y1, 0, height)),
            float(np.clip(x2, 0, width)), float(np.clip(y2, 0, height)),
        ])
    return crops, boxes


def preprocess_eye_crops(crops: list[Any]) -> Any:
    """Gray 64x64 crops -> float32 [N,3,64,64]: /255, gray copied to 3 channels, ImageNet norm."""
    np = importlib.import_module("numpy")
    stack = np.stack([np.asarray(crop, dtype=np.float32) / 255.0 for crop in crops])[..., None].repeat(3, axis=-1)
    normalized = (stack - np.asarray(IMAGE_MEAN, dtype=np.float32)) / np.asarray(IMAGE_STD, dtype=np.float32)
    return np.ascontiguousarray(normalized.transpose(0, 3, 1, 2), dtype=np.float32)


def eye_closed_probabilities(logits: Any) -> Any:
    """Softmax p(closed) per row of [N,2] logits (0=open, 1=closed)."""
    np = importlib.import_module("numpy")
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ModelContractError(f"eye_state_runtime_output_contract_mismatch:{values.shape}")
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp[:, 1] / exp.sum(axis=1)


def decide_eye_state(closed_probabilities: Any, threshold: float = EYE_CLOSED_THRESHOLD) -> tuple[str, float]:
    """Mean closed probability of both eyes >= threshold -> eyes_closed, else eyes_open."""
    mean_closed = float(sum(float(value) for value in closed_probabilities) / len(closed_probabilities))
    if mean_closed >= threshold:
        return "eyes_closed", mean_closed
    return "eyes_open", 1.0 - mean_closed


def _provider_plan(preference: str, available: list[str], cache_path: Path) -> list[Any]:
    available_set = set(available)
    cpu = "CPUExecutionProvider"
    cuda = "CUDAExecutionProvider"
    tensorrt = "TensorrtExecutionProvider"
    if preference not in {"cpu", "auto", "cuda", "tensorrt"}:
        raise ValueError("ai.provider must be cpu, auto, cuda, or tensorrt")
    if preference == "cpu":
        if cpu not in available_set:
            raise ExecutionProviderUnavailable("cpu_provider_unavailable")
        return [cpu]
    if preference == "cuda":
        if cuda not in available_set:
            raise ExecutionProviderUnavailable("cuda_provider_unavailable")
        return [cuda, *([cpu] if cpu in available_set else [])]
    if preference == "tensorrt":
        if tensorrt not in available_set:
            raise ExecutionProviderUnavailable("tensorrt_provider_unavailable")
        cache_path.mkdir(parents=True, exist_ok=True)
        plan: list[Any] = [(tensorrt, {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_path),
        })]
        if cuda in available_set:
            plan.append(cuda)
        if cpu in available_set:
            plan.append(cpu)
        return plan
    if tensorrt in available_set:
        cache_path.mkdir(parents=True, exist_ok=True)
        plan = [(tensorrt, {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_path),
        })]
        if cuda in available_set:
            plan.append(cuda)
        if cpu in available_set:
            plan.append(cpu)
        return plan
    if cuda in available_set:
        return [cuda, *([cpu] if cpu in available_set else [])]
    if cpu in available_set:
        return [cpu]
    raise ExecutionProviderUnavailable("no_supported_onnx_execution_provider")


def _shape_matches(actual: list[Any], expected: tuple[int | str, ...]) -> bool:
    if len(actual) != len(expected):
        return False
    for got, want in zip(actual, expected):
        if isinstance(want, int) and isinstance(got, int) and got != want:
            return False
        if isinstance(want, str) and isinstance(got, int) and got != 1:
            return False
    return True


@dataclass
class _PipelineState:
    status: str = "not_configured"
    reason: str | None = "model_weights_not_configured"
    provider: str | None = None
    session: Any = None
    input_name: str | None = None
    output_name: str | None = None


class InferenceEngine:
    """Runs the independent behavior and face/drowsiness ONNX models on latest frames."""

    def __init__(
        self,
        settings: Any,
        session_factory: Callable[[Path, list[Any], Path, int], Any] | None = None,
        face_detector_factory: Callable[[Path, tuple[int, int], float], Any] | None = None,
        on_result: Callable[[InferenceResult], None] | None = None,
        on_log: Callable[[str, str], None] | None = None,
    ):
        self.settings = settings
        self.session_factory = session_factory
        self.face_detector_factory = face_detector_factory
        self.on_result = on_result
        self.on_log = on_log
        self._behavior = _PipelineState()
        self._drowsiness = _PipelineState()
        self._eye_state = _PipelineState()
        self._face_detector: Any = None
        self._latest: InferenceResult | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: CameraManager | None = None
        self._behavior_latencies: deque[float] = deque(maxlen=60)
        self._behavior_completed: deque[float] = deque(maxlen=60)
        self._drowsiness_latencies: deque[float] = deque(maxlen=60)
        self._drowsiness_completed: deque[float] = deque(maxlen=60)
        self._drowsiness_calls: deque[float] = deque(maxlen=60)
        self._total_latencies: deque[float] = deque(maxlen=60)
        self._warmup_ms: dict[str, float | None] = {"behavior": None, "drowsiness": None}
        self._log_callback_failed = False
        self._result_callback_failed = False
        self._inference_loop_error_logged = False

    def _configured_provider(self) -> str:
        return getattr(self.settings, "inference_provider", "cpu")

    def _new_session(self, path: Path) -> tuple[Any, list[Any]]:
        preference = self._configured_provider()
        cache_path = Path(getattr(self.settings, "data_dir", Path("data/runtime"))) / "onnxruntime-cache"
        threads = max(1, int(getattr(self.settings, "inference_threads", 1)))
        if self.session_factory:
            available = ["CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"]
            providers = _provider_plan(preference, available, cache_path)
            session = self.session_factory(path, providers, cache_path, threads)
            self._enforce_requested_provider(preference, session)
            return session, providers
        ort = importlib.import_module("onnxruntime")
        providers = _provider_plan(preference, ort.get_available_providers(), cache_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self._enforce_requested_provider(preference, session)
        return session, providers

    @staticmethod
    def _enforce_requested_provider(preference: str, session: Any) -> None:
        expected = {
            "cpu": "CPUExecutionProvider",
            "cuda": "CUDAExecutionProvider",
            "tensorrt": "TensorrtExecutionProvider",
        }.get(preference)
        if expected is None:
            return  # `auto` intentionally allows the best available provider.
        get_providers = getattr(session, "get_providers", None)
        actual = get_providers() if callable(get_providers) else None
        if not isinstance(actual, (list, tuple)) or not actual or actual[0] != expected:
            raise ExecutionProviderUnavailable(f"{preference}_provider_not_selected")
        if preference in {"cuda", "tensorrt"}:
            # Keep ORT's lower-priority CPU provider for unsupported ops, but do not
            # let a whole-session provider failure silently reset an explicit request.
            disable_fallback = getattr(session, "disable_fallback", None)
            if not callable(disable_fallback):
                raise ExecutionProviderUnavailable(f"{preference}_fallback_control_unavailable")
            disable_fallback()

    @staticmethod
    def _session_provider(session: Any, plan: list[Any]) -> str:
        actual = session.get_providers() if hasattr(session, "get_providers") else []
        if actual:
            return str(actual[0])
        first = plan[0]
        return str(first[0] if isinstance(first, tuple) else first)

    @staticmethod
    def _validate_behavior_session(session: Any) -> tuple[str, str]:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "images" or not _shape_matches(inputs[0].shape, (1, 3, 640, 640)):
            raise ModelContractError("behavior_input_contract_mismatch")
        if len(outputs) != 1 or outputs[0].name != "output0" or not _shape_matches(outputs[0].shape, (1, 9, 8400)):
            raise ModelContractError("behavior_output_contract_mismatch")
        return inputs[0].name, outputs[0].name

    @staticmethod
    def _validate_drowsiness_session(session: Any) -> tuple[str, str]:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "input" or not _shape_matches(inputs[0].shape, ("batch", 3, 224, 224)):
            raise ModelContractError("drowsiness_input_contract_mismatch")
        if len(outputs) != 1 or outputs[0].name != "logits" or not _shape_matches(outputs[0].shape, ("batch", 3)):
            raise ModelContractError("drowsiness_output_contract_mismatch")
        return inputs[0].name, outputs[0].name

    @staticmethod
    def _validate_eye_state_session(session: Any) -> tuple[str, str]:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "input" or not _shape_matches(inputs[0].shape, ("batch", 3, EYE_CROP_SIZE, EYE_CROP_SIZE)):
            raise ModelContractError("eye_state_input_contract_mismatch")
        if len(outputs) != 1 or outputs[0].name != "logits" or not _shape_matches(outputs[0].shape, ("batch", 2)):
            raise ModelContractError("eye_state_output_contract_mismatch")
        return inputs[0].name, outputs[0].name

    def _configure_eye_state(self) -> None:
        """Optional eye-crop classifier; when unavailable the face classifier decides eye state."""
        path = getattr(self.settings, "eye_state_model_path", None)
        if path is None:
            self._eye_state = _PipelineState(reason="model_weights_not_configured")
            return
        path = Path(path)
        if not path.is_file():
            self._eye_state = _PipelineState(status="missing", reason="eye_state_weights_missing")
            self._log("WARNING", "Eye-state model missing; using the face classifier for eye state")
            return
        try:
            session, providers = self._new_session(path)
            input_name, output_name = self._validate_eye_state_session(session)
            np = importlib.import_module("numpy")
            session.run([output_name], {input_name: np.zeros((2, 3, EYE_CROP_SIZE, EYE_CROP_SIZE), dtype=np.float32)})
            self._eye_state = _PipelineState(
                status="available", reason=None, provider=self._session_provider(session, providers),
                session=session, input_name=input_name, output_name=output_name,
            )
            self._log("INFO", f"Eye-state ONNX ready ({EYE_STATE_MODEL_NAME}, {self._eye_state.provider})")
        except Exception as error:
            reason = str(error) if isinstance(error, (ModelContractError, ExecutionProviderUnavailable)) else f"model_load_failed:{type(error).__name__}"
            self._eye_state = _PipelineState(status="error", reason=reason)
            self._log("ERROR", f"Eye-state model unavailable, using the face classifier: {reason}")

    def _run_eye_state(self, frame: Any, face: Any) -> tuple[str, float, list[Detection]] | None:
        """Eye-crop decision and one detection per eye, or None to fall back to the face classifier."""
        if self._eye_state.session is None or len(face) < 8:
            return None
        try:
            crops, boxes = eye_crops(frame, face)
        except ValueError:
            return None  # degenerate landmarks: let the face classifier decide this frame
        try:
            logits = self._eye_state.session.run(
                [self._eye_state.output_name], {self._eye_state.input_name: preprocess_eye_crops(crops)},
            )[0]
            closed = eye_closed_probabilities(logits)
            if closed.shape[0] != 2:
                raise ModelContractError(f"eye_state_runtime_output_contract_mismatch:{closed.shape}")
        except Exception as error:
            reason = str(error) if isinstance(error, ModelContractError) else f"inference_failed:{type(error).__name__}"
            self._eye_state = _PipelineState(status="error", reason=reason)
            self._log("ERROR", f"Eye-state model stopped, using the face classifier: {reason}")
            return None
        threshold = float(getattr(self.settings, "eye_closed_threshold", EYE_CLOSED_THRESHOLD))
        state, confidence = decide_eye_state(closed, threshold)
        class_id = DROWSINESS_CLASSES.index(state)
        detections = [
            Detection(
                class_id, state, float(p_closed if state == "eyes_closed" else 1.0 - p_closed), box,
                "drowsiness", EYE_STATE_MODEL_NAME,
            )
            for p_closed, box in zip(closed, boxes)
        ]
        return state, confidence, detections

    def _configure_behavior(self) -> None:
        path = getattr(self.settings, "behavior_model_path", None)
        if path is None:
            self._behavior = _PipelineState(reason="model_weights_not_configured")
            self._log("WARNING", "YOLO26n unavailable: model_weights_not_configured")
            return
        path = Path(path)
        if not path.is_file():
            self._behavior = _PipelineState(status="missing", reason="model_weights_missing")
            self._log("WARNING", "YOLO26n unavailable: model_weights_missing")
            return
        started = time.perf_counter()
        try:
            session, providers = self._new_session(path)
            input_name, output_name = self._validate_behavior_session(session)
            np = importlib.import_module("numpy")
            warmup = np.zeros((1, 3, 640, 640), dtype=np.float32)
            session.run([output_name], {input_name: warmup})
            self._behavior = _PipelineState(
                status="available", reason=None, provider=self._session_provider(session, providers),
                session=session, input_name=input_name, output_name=output_name,
            )
            self._warmup_ms["behavior"] = (time.perf_counter() - started) * 1000
            self._log("INFO", f"Behavior ONNX ready ({self._behavior.provider})")
        except Exception as error:
            reason = str(error) if isinstance(error, (ModelContractError, ExecutionProviderUnavailable)) else f"model_load_failed:{type(error).__name__}"
            self._behavior = _PipelineState(status="error", reason=reason)
            self._log("ERROR", f"Behavior model unavailable: {reason}")

    def _make_face_detector(self, path: Path) -> Any:
        size = (int(self.settings.camera_width), int(self.settings.camera_height))
        threshold = float(getattr(self.settings, "yunet_score_threshold", 0.6))
        if self.face_detector_factory:
            return self.face_detector_factory(path, size, threshold)
        cv2 = importlib.import_module("cv2")
        return cv2.FaceDetectorYN.create(str(path), "", size, threshold)

    def _configure_drowsiness(self) -> None:
        # The eye model needs YuNet's eye landmarks, so it is only configured once this pipeline is up.
        self._eye_state = _PipelineState(reason="needs_drowsiness_pipeline")
        classifier_path = getattr(self.settings, "drowsiness_model_path", None)
        face_path = getattr(self.settings, "face_detector_model_path", None)
        if classifier_path is None or face_path is None:
            self._drowsiness = _PipelineState(reason="drowsiness_models_not_configured")
            self._log("WARNING", "Drowsiness pipeline unavailable: drowsiness_models_not_configured")
            return
        classifier_path, face_path = Path(classifier_path), Path(face_path)
        if not face_path.is_file():
            self._drowsiness = _PipelineState(status="missing", reason="face_detector_weights_missing")
            self._log("WARNING", "Drowsiness pipeline unavailable: face_detector_weights_missing")
            return
        if not classifier_path.is_file():
            self._drowsiness = _PipelineState(status="missing", reason="drowsiness_weights_missing")
            self._log("WARNING", "Drowsiness pipeline unavailable: drowsiness_weights_missing")
            return
        started = time.perf_counter()
        try:
            detector = self._make_face_detector(face_path)
            session, providers = self._new_session(classifier_path)
            input_name, output_name = self._validate_drowsiness_session(session)
            np = importlib.import_module("numpy")
            session.run([output_name], {input_name: np.zeros((1, 3, 224, 224), dtype=np.float32)})
            self._face_detector = detector
            self._drowsiness = _PipelineState(
                status="available", reason=None, provider=self._session_provider(session, providers),
                session=session, input_name=input_name, output_name=output_name,
            )
            self._warmup_ms["drowsiness"] = (time.perf_counter() - started) * 1000
            self._log("INFO", f"Drowsiness ONNX ready (YuNet + EfficientNet-B0, {self._drowsiness.provider})")
            self._configure_eye_state()
        except Exception as error:
            reason = str(error) if isinstance(error, (ModelContractError, ExecutionProviderUnavailable)) else f"model_load_failed:{type(error).__name__}"
            self._face_detector = None
            self._drowsiness = _PipelineState(status="error", reason=reason)
            self._log("ERROR", f"Drowsiness pipeline unavailable: {reason}")

    def initialize(self) -> dict[str, Any]:
        self._configure_behavior()
        self._configure_drowsiness()
        return self.status()

    def _log(self, level: str, message: str) -> None:
        if not self.on_log:
            return
        try:
            self.on_log(level, message)
        except Exception as error:
            if not self._log_callback_failed:
                logger.error("Inference log callback failed (%s)", type(error).__name__)
            self._log_callback_failed = True
        else:
            self._log_callback_failed = False

    @property
    def _overall_model_status(self) -> str:
        states = (self._behavior.status, self._drowsiness.status)
        available = sum(state == "available" for state in states)
        if available == 2:
            return "available"
        if available == 1:
            return "partial"
        if all(state == "not_configured" for state in states):
            return "not_configured"
        if any(state == "missing" for state in states):
            return "missing"
        return "error"

    def process(self, frame: Frame) -> InferenceResult | None:
        if self._behavior.session is None and self._drowsiness.session is None:
            return None
        started = time.perf_counter()
        detections: list[Detection] = []
        behavior_latency: float | None = None
        drowsiness_latency: float | None = None
        drowsiness_state = "unknown"
        drowsiness_confidence: float | None = None
        face_detected: bool | None = None
        face_bbox: list[float] | None = None

        if self._behavior.session is not None:
            pipeline_started = time.perf_counter()
            try:
                tensor, _scale, _padding = preprocess_behavior_frame(frame.pixels)
                raw = self._behavior.session.run(
                    [self._behavior.output_name], {self._behavior.input_name: tensor},
                )[0]
                detections.extend(decode_behavior_output(
                    raw, frame.pixels.shape,
                    float(getattr(self.settings, "behavior_confidence_threshold", 0.25)),
                    float(getattr(self.settings, "behavior_nms_iou_threshold", 0.7)),
                ))
                behavior_latency = (time.perf_counter() - pipeline_started) * 1000
                self._record_pipeline("behavior", behavior_latency)
            except Exception as error:
                self._fail_pipeline("behavior", error)

        if self._drowsiness.session is not None and self._face_detector is not None:
            pipeline_started = time.perf_counter()
            try:
                cv2 = importlib.import_module("cv2")
                height, width = frame.pixels.shape[:2]
                if hasattr(self._face_detector, "setInputSize"):
                    self._face_detector.setInputSize((width, height))
                _retval, faces = self._face_detector.detect(frame.pixels)
                if faces is None or len(faces) == 0:
                    face_detected = False
                else:
                    face_detected = True
                    face = max(faces, key=lambda row: float(row[2]) * float(row[3]))
                    x, y, box_width, box_height = (float(value) for value in face[:4])
                    face_box = (x, y, x + box_width, y + box_height)
                    face_bbox = list(face_box)
                    x1, y1, x2, y2 = face_crop_bounds(frame.pixels.shape, face_box)
                    crop = frame.pixels[y1:y2, x1:x2]
                    tensor = preprocess_drowsiness_face(crop)
                    logits = self._drowsiness.session.run(
                        [self._drowsiness.output_name], {self._drowsiness.input_name: tensor},
                    )[0]
                    np = importlib.import_module("numpy")
                    logits = np.asarray(logits)
                    if logits.shape != (1, 3) or not np.isfinite(logits).all():
                        raise ModelContractError(f"drowsiness_runtime_output_contract_mismatch:{logits.shape}")
                    shifted = logits[0] - np.max(logits[0])
                    probabilities = np.exp(shifted)
                    probabilities /= probabilities.sum()
                    class_id = int(probabilities.argmax())
                    drowsiness_state = DROWSINESS_CLASSES[class_id]
                    drowsiness_confidence = float(probabilities[class_id])
                    eye_result = None if drowsiness_state == "yawn" else self._run_eye_state(frame.pixels, face)
                    if eye_result is None:
                        # Yawn (face classifier) or no eye model: one face-box detection as before.
                        detections.append(Detection(
                            class_id, drowsiness_state, drowsiness_confidence, face_bbox,
                            "drowsiness", "EfficientNet-B0",
                        ))
                    else:
                        drowsiness_state, drowsiness_confidence, eye_detections = eye_result
                        detections.extend(eye_detections)
                    with self._lock:
                        self._drowsiness_calls.append(time.monotonic())
                drowsiness_latency = (time.perf_counter() - pipeline_started) * 1000
                self._record_pipeline("drowsiness", drowsiness_latency)
            except Exception as error:
                self._fail_pipeline("drowsiness", error)
                drowsiness_state, face_detected, face_bbox = "unknown", None, None

        total_latency = (time.perf_counter() - started) * 1000
        result = InferenceResult(
            frame_sequence=frame.sequence, timestamp=frame.captured_at, detections=detections,
            latency_ms=total_latency, preview_jpeg=frame.jpeg if getattr(self._camera,'_browser_mode',False) else self._annotate(frame, detections),
            drowsiness_state=drowsiness_state, drowsiness_confidence=drowsiness_confidence,
            drowsiness_face_detected=face_detected, drowsiness_face_bbox=face_bbox,
            behavior_latency_ms=behavior_latency, drowsiness_latency_ms=drowsiness_latency,
        )
        with self._lock:
            self._latest = result
            self._total_latencies.append(total_latency)
        if self.on_result:
            try:
                self.on_result(result)
            except Exception as error:
                if not self._result_callback_failed:
                    logger.error("Inference result callback failed (%s)", type(error).__name__)
                self._result_callback_failed = True
            else:
                self._result_callback_failed = False
        return result

    def _record_pipeline(self, pipeline: str, latency_ms: float) -> None:
        now = time.monotonic()
        with self._lock:
            if pipeline == "behavior":
                self._behavior_latencies.append(latency_ms)
                self._behavior_completed.append(now)
            else:
                self._drowsiness_latencies.append(latency_ms)
                self._drowsiness_completed.append(now)

    def _fail_pipeline(self, pipeline: str, error: Exception) -> None:
        state = self._behavior if pipeline == "behavior" else self._drowsiness
        if state.status != "error":
            reason = str(error) if isinstance(error, ModelContractError) else f"inference_failed:{type(error).__name__}"
            state.status, state.reason = "error", reason
            # Fail-stop after an execution error; reinitialize the runtime to retry a possibly corrupted session.
            state.session = None
            if pipeline == "drowsiness":
                self._face_detector = None
            self._log("ERROR", f"{pipeline.capitalize()} pipeline stopped: {reason}")

    def start(self, camera: CameraManager) -> None:
        if (self._behavior.session is None and self._drowsiness.session is None) or (self._thread and self._thread.is_alive()):
            return
        self._camera = camera
        self._stop.clear()
        self._thread = threading.Thread(target=self._inference_loop, name="edge-inference", daemon=True)
        self._thread.start()

    def _inference_loop(self) -> None:
        sequence = 0
        while not self._stop.is_set():
            frame = self._camera.wait_for_frame(sequence, timeout=0.25) if self._camera else None
            if frame is None:
                continue
            sequence = frame.sequence
            try:
                self.process(frame)
            except Exception as error:
                if not self._inference_loop_error_logged:
                    logger.error("Inference frame processing failed (%s)", type(error).__name__)
                self._inference_loop_error_logged = True
            else:
                self._inference_loop_error_logged = False

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(max(0.0, timeout))

    @staticmethod
    def _annotate(frame: Frame, detections: list[Detection]) -> bytes | None:
        if not detections:
            return frame.jpeg
        try:
            cv2 = importlib.import_module("cv2")
            image = frame.pixels.copy()
            height = image.shape[0]
            eye_index = 0
            for detection in detections:
                x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox)
                color = (255, 180, 0) if detection.pipeline == "drowsiness" else (0, 190, 255)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                if detection.model_name == EYE_STATE_MODEL_NAME:
                    # Small per-eye boxes: short label; second eye's label below its box so labels never overlap.
                    text = f"{'closed' if detection.class_name == 'eyes_closed' else 'open'} {detection.confidence:.2f}"
                    origin = (x1, min(height - 3, y2 + 14)) if eye_index % 2 else (x1, max(12, y1 - 4))
                    eye_index += 1
                    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    continue
                cv2.putText(
                    image, f"{detection.class_name} {detection.confidence:.2f}",
                    (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                )
            success, encoded = cv2.imencode(".jpg", image)
            return encoded.tobytes() if success else None
        except Exception:
            logger.debug("Unable to render detection overlay", exc_info=True)
            return frame.jpeg

    @staticmethod
    def _fps(completed: deque[float]) -> float | None:
        values = list(completed)
        if len(values) < 2 or values[-1] <= values[0]:
            return None
        return (len(values) - 1) / (values[-1] - values[0])

    @property
    def worker_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def latest_result(self) -> InferenceResult | None:
        with self._lock:
            return self._latest

    def status(self) -> dict[str, Any]:
        with self._lock:
            latest = self._latest
            behavior_latencies = list(self._behavior_latencies)
            drowsiness_latencies = list(self._drowsiness_latencies)
            total_latencies = list(self._total_latencies)
            behavior_completed = deque(self._behavior_completed)
            drowsiness_completed = deque(self._drowsiness_completed)
            drowsiness_calls = deque(self._drowsiness_calls)
        age = (datetime.now(timezone.utc) - latest.timestamp).total_seconds() if latest else None
        fresh = False
        if latest is not None and age is not None:
            fresh = 0 <= age <= float(getattr(self.settings, "ai_stale_timeout_seconds", 2.0))
        behavior_detections = []
        drowsiness_detections = []
        if latest and fresh:
            behavior_detections = [self._serialize_detection(item) for item in latest.detections if item.pipeline == "behavior"]
            drowsiness_detections = [self._serialize_detection(item) for item in latest.detections if item.pipeline == "drowsiness"]
        overall_model_status = self._overall_model_status
        unavailable_reason = (
            self._behavior.reason if self._behavior.status != "available"
            else self._drowsiness.reason if self._drowsiness.status != "available"
            else None
        )
        first_provider = self._behavior.provider or self._drowsiness.provider
        return {
            "status": "available" if overall_model_status in {"available", "partial"} else "unavailable",
            "model_status": overall_model_status,
            "unavailable_reason": unavailable_reason,
            "model_name": "YOLO26n + EfficientNet-B0/YuNet",
            "model_version": getattr(self.settings, "ai_model_version", None),
            "device": first_provider,
            "warmup_ms": sum(value for value in self._warmup_ms.values() if value is not None) if any(self._warmup_ms.values()) else None,
            "inference_fps": self._fps(behavior_completed),
            "latency_ms": sum(total_latencies) / len(total_latencies) if total_latencies else None,
            "result_timestamp": latest.timestamp.isoformat().replace("+00:00", "Z") if latest and fresh else None,
            "frame_sequence": latest.frame_sequence if latest and fresh else None,
            "detections": [*behavior_detections, *drowsiness_detections],
            "behavior_model_name": "YOLO26n",
            "behavior_model_status": self._behavior.status,
            "behavior_unavailable_reason": self._behavior.reason,
            "behavior_provider": self._behavior.provider,
            "behavior_inference_fps": self._fps(behavior_completed),
            "behavior_latency_ms": sum(behavior_latencies) / len(behavior_latencies) if behavior_latencies else None,
            "behavior_detections": behavior_detections,
            "drowsiness_model_name": "EfficientNet-B0",
            "eye_state_model_name": EYE_STATE_MODEL_NAME,
            "eye_state_model_status": self._eye_state.status,
            "eye_state_unavailable_reason": self._eye_state.reason,
            "eye_state_provider": self._eye_state.provider,
            "face_detector_name": "YuNet",
            "drowsiness_model_status": self._drowsiness.status,
            "drowsiness_unavailable_reason": self._drowsiness.reason,
            "drowsiness_provider": self._drowsiness.provider,
            "drowsiness_state": latest.drowsiness_state if latest and fresh else "unknown",
            "drowsiness_confidence": latest.drowsiness_confidence if latest and fresh else None,
            "drowsiness_face_detected": latest.drowsiness_face_detected if latest and fresh else None,
            "drowsiness_face_bbox": latest.drowsiness_face_bbox if latest and fresh else None,
            "drowsiness_inference_fps": self._fps(drowsiness_calls),
            "drowsiness_latency_ms": sum(drowsiness_latencies) / len(drowsiness_latencies) if drowsiness_latencies else None,
            "drowsiness_detections": drowsiness_detections,
        }

    @staticmethod
    def _serialize_detection(item: Detection) -> dict[str, Any]:
        return {
            "class_id": item.class_id, "class_name": item.class_name,
            "confidence": item.confidence, "bbox": item.bbox,
            "pipeline": item.pipeline, "model_name": item.model_name, "model_version": item.model_version,
        }
