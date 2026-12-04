from __future__ import annotations

import importlib
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from .camera import CameraManager, Frame


logger = logging.getLogger(__name__)


class CudaUnavailableError(RuntimeError):
    pass


class ClassMapMismatchError(ValueError):
    pass


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]


@dataclass(frozen=True)
class InferenceResult:
    frame_sequence: int
    timestamp: datetime
    detections: list[Detection]
    latency_ms: float
    source: str = "edge-dms"
    preview_jpeg: bytes | None = None


class InferenceEngine:
    def __init__(
        self,
        settings: Any,
        model_loader: Callable[[str, str], Any] | None = None,
        on_result: Callable[[InferenceResult], None] | None = None,
        on_log: Callable[[str, str], None] | None = None,
    ):
        self.settings = settings
        self.model_loader = model_loader
        self.on_result = on_result
        self.on_log = on_log
        self._model: Any = None
        self._status = "unavailable"
        self._reason: str | None = None
        self._device: str | None = None
        self._lock = threading.Lock()
        self._latest: InferenceResult | None = None
        self._latencies: deque[float] = deque(maxlen=60)
        self._completed_at: deque[float] = deque(maxlen=60)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: CameraManager | None = None
        self._warmup_ms: float | None = None

    @staticmethod
    def _default_loader(path: str, device: str):
        ultralytics = importlib.import_module("ultralytics")
        return ultralytics.YOLO(path)

    def initialize(self) -> dict[str, Any]:
        path = self.settings.model_path
        if path is None:
            self._set_unavailable("model_weights_not_configured")
            return self.status()
        if not path.is_file():
            self._set_unavailable("model_weights_missing")
            return self.status()
        try:
            self._device = self._select_device(self.settings.ai_device)
            loader = self.model_loader or self._default_loader
            self._model = loader(str(path), self._device)
            self._validate_class_names()
            if self.model_loader is None:
                warmup_started = time.perf_counter()
                self._warmup()
                self._warmup_ms = (time.perf_counter() - warmup_started) * 1000
            self._status, self._reason = "available", None
            if self.on_log:
                self.on_log("INFO", f"YOLO26n initialized on {self._device}")
        except Exception as error:
            self._model = None
            reason = (
                "cuda_device_unavailable" if isinstance(error, CudaUnavailableError)
                else "class_map_invalid" if isinstance(error, ClassMapMismatchError)
                else f"model_load_failed:{type(error).__name__}"
            )
            self._set_unavailable(reason)
        return self.status()

    @staticmethod
    def _select_device(configured: str) -> str:
        if configured == "cpu":
            return "cpu"
        torch = importlib.import_module("torch")
        available = bool(torch.cuda.is_available())
        if configured == "cuda":
            if not available:
                raise CudaUnavailableError("CUDA device was configured but is unavailable")
            return "cuda:0"
        return "cuda:0" if available else "cpu"

    def _validate_class_names(self) -> None:
        names = getattr(self._model, "names", None)
        if not names or not self.settings.model_class_map:
            return
        labels = set(names.values()) if isinstance(names, dict) else set(names)
        unknown = set(self.settings.model_class_map) - labels
        if unknown:
            raise ClassMapMismatchError(f"class_map contains labels absent from model: {', '.join(sorted(unknown))}")

    def _warmup(self) -> None:
        np = importlib.import_module("numpy")
        image = np.zeros((self.settings.camera_height, self.settings.camera_width, 3), dtype=np.uint8)
        self._predict(image)

    def _set_unavailable(self, reason: str) -> None:
        was_changed = (self._status, self._reason) != ("unavailable", reason)
        self._status, self._reason = "unavailable", reason
        if was_changed and self.on_log:
            level = "WARNING" if reason in {"model_weights_missing", "model_weights_not_configured"} else "ERROR"
            self.on_log(level, f"YOLO26n unavailable: {reason}")

    def _predict(self, pixels: Any) -> list[dict[str, Any]]:
        if hasattr(self._model, "predict"):
            try:
                output = self._model.predict(pixels, device=self._device, verbose=False)
            except TypeError:
                output = self._model.predict(pixels)
        else:
            output = self._model(pixels)
        if isinstance(output, list) and (not output or isinstance(output[0], dict)):
            return output
        return self._parse_ultralytics(output)

    @staticmethod
    def _parse_ultralytics(output: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        results = output if isinstance(output, (list, tuple)) else [output]
        for result in results:
            boxes = getattr(result, "boxes", None)
            names = getattr(result, "names", {}) or {}
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0].item())
                rows.append({
                    "class_id": class_id,
                    "class_name": str(names.get(class_id, class_id)),
                    "confidence": float(box.conf[0].item()),
                    "bbox": [float(value) for value in box.xyxy[0].tolist()],
                })
        return rows

    def process(self, frame: Frame) -> InferenceResult | None:
        if self._status != "available" or self._model is None:
            return None
        started = time.perf_counter()
        try:
            rows = self._predict(frame.pixels)
            detections = []
            for row in rows:
                confidence = float(row["confidence"])
                bbox = [float(value) for value in row["bbox"]]
                if (
                    not math.isfinite(confidence) or not 0 <= confidence <= 1
                    or len(bbox) != 4 or not all(math.isfinite(value) for value in bbox)
                ):
                    continue
                detections.append(Detection(int(row["class_id"]), str(row["class_name"]), confidence, bbox))
            result = InferenceResult(
                frame_sequence=frame.sequence,
                timestamp=frame.captured_at,
                detections=detections,
                latency_ms=(time.perf_counter() - started) * 1000,
                preview_jpeg=self._annotate(frame, detections),
            )
            with self._lock:
                self._latest = result
                self._latencies.append(result.latency_ms)
                self._completed_at.append(time.monotonic())
            if self.on_result:
                self.on_result(result)
            return result
        except Exception as error:
            self._set_unavailable(f"inference_failed:{type(error).__name__}")
            logger.exception("YOLO26n inference failed")
            return None

    def start(self, camera: CameraManager) -> None:
        if self._status != "available" or (self._thread and self._thread.is_alive()):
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
            self.process(frame)

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(max(0.0, timeout))

    @property
    def worker_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def latest_result(self) -> InferenceResult | None:
        with self._lock:
            return self._latest

    @staticmethod
    def _annotate(frame: Frame, detections: list[Detection]) -> bytes | None:
        if not detections:
            return frame.jpeg
        try:
            cv2 = importlib.import_module("cv2")
            image = frame.pixels.copy()
            for detection in detections:
                x1, y1, x2, y2 = (int(value) for value in detection.bbox)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 190, 255), 2)
                cv2.putText(
                    image, f"{detection.class_name} {detection.confidence:.2f}",
                    (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 190, 255), 1,
                )
            success, encoded = cv2.imencode(".jpg", image)
            return encoded.tobytes() if success else None
        except Exception:
            logger.debug("Unable to render detection overlay", exc_info=True)
            return frame.jpeg

    def status(self) -> dict[str, Any]:
        with self._lock:
            latest = self._latest
            latencies = list(self._latencies)
            completed = list(self._completed_at)
        fps = None
        if len(completed) >= 2 and completed[-1] > completed[0]:
            fps = (len(completed) - 1) / (completed[-1] - completed[0])
        age = (datetime.now(timezone.utc) - latest.timestamp).total_seconds() if latest else None
        fresh = latest is not None and 0 <= age <= self.settings.ai_stale_timeout_seconds
        detections = []
        if latest and fresh:
            detections = [{
                "class_id": item.class_id, "class_name": item.class_name,
                "confidence": item.confidence, "bbox": item.bbox,
            } for item in latest.detections]
        return {
            "status": self._status,
            "unavailable_reason": self._reason,
            "model_name": "YOLO26n",
            "model_version": self.settings.ai_model_version,
            "device": self._device,
            "warmup_ms": self._warmup_ms,
            "inference_fps": fps,
            "latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "result_timestamp": latest.timestamp.isoformat().replace("+00:00", "Z") if latest and fresh else None,
            "frame_sequence": latest.frame_sequence if latest and fresh else None,
            "detections": detections,
        }
