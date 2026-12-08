from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings


@dataclass
class LivenessOutcome:
    status: str
    score: float | None = None
    detail: str | None = None

    def as_dict(self) -> dict:
        score = None if self.score is None else round(float(self.score), 4)
        return {"status": self.status, "score": score, "detail": self.detail}


class SkipLiveness:
    def assess(self, image_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> LivenessOutcome:
        return LivenessOutcome("skipped", None, "disabled")


class UnavailableLiveness:
    def assess(self, image_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> LivenessOutcome:
        return LivenessOutcome("unavailable", None, "anti-spoof model file is missing")


class OnnxAntiSpoof:
    """Silent-Face MiniFASNet-style ONNX scorer.

    Expects a model whose positive (real) class is `real_index`, usually 1
    for the 3-class MiniFASNet (spoof, real, unknown). A face passes only when
    that class is the argmax and its probability clears the threshold.
    """

    def __init__(self, path: Path, threshold: float, real_index: int):
        import onnxruntime as ort

        self.path = path
        self.threshold = threshold
        self.real_index = real_index
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = _spatial_size(self.session.get_inputs()[0].shape)

    def assess(self, image_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> LivenessOutcome:
        crop = _expand_crop(image_bgr, bbox, scale=2.7)
        if crop is None:
            return LivenessOutcome("failed", 0.0, "could not crop the face for liveness")
        blob = _preprocess(crop, self.input_size)
        raw = self.session.run(None, {self.input_name: blob})[0]
        probs = _as_probs(np.asarray(raw))
        if probs.size == 0:
            return LivenessOutcome("failed", 0.0, "anti-spoof model returned nothing")
        index = self.real_index if probs.size > self.real_index else int(np.argmax(probs))
        score = float(probs[index])
        passed = int(np.argmax(probs)) == index and score >= self.threshold
        return LivenessOutcome("passed" if passed else "failed", score, self.path.name)


def resolve_liveness_mode(settings: Settings) -> str:
    if settings.liveness_mode == "auto":
        return "required" if Path(settings.antispoof_model_path).is_file() else "off"
    return settings.liveness_mode


def make_liveness(settings: Settings) -> tuple[str, SkipLiveness | UnavailableLiveness | OnnxAntiSpoof]:
    mode = resolve_liveness_mode(settings)
    path = Path(settings.antispoof_model_path)
    if mode == "off":
        return mode, SkipLiveness()
    if not path.is_file():
        return mode, UnavailableLiveness()
    return mode, OnnxAntiSpoof(path, settings.liveness_threshold, settings.liveness_real_index)


def _spatial_size(shape) -> int:
    dims = [dim for dim in shape if isinstance(dim, int) and dim > 0]
    if len(dims) >= 2:
        return int(dims[-1])
    return 80


def _expand_crop(image_bgr: np.ndarray, bbox: tuple[float, float, float, float], scale: float) -> np.ndarray | None:
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = max(x2 - x1, 1.0)
    box_h = max(y2 - y1, 1.0)
    capped = min(scale, (width - 1) / box_w, (height - 1) / box_h)
    side_w = box_w * capped
    side_h = box_h * capped
    cx = x1 + box_w / 2.0
    cy = y1 + box_h / 2.0
    left = max(0, int(cx - side_w / 2.0))
    top = max(0, int(cy - side_h / 2.0))
    right = min(width, int(cx + side_w / 2.0))
    bottom = min(height, int(cy + side_h / 2.0))
    if right - left < 8 or bottom - top < 8:
        return None
    return image_bgr[top:bottom, left:right]


def _preprocess(crop_bgr: np.ndarray, size: int) -> np.ndarray:
    resized = cv2.resize(crop_bgr, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    array = rgb.astype(np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(array)


def _as_probs(raw: np.ndarray) -> np.ndarray:
    values = raw.astype(np.float64).reshape(-1)
    if values.size == 0:
        return values
    if np.all(values >= 0) and abs(float(values.sum()) - 1.0) < 0.05:
        return values
    shifted = values - values.max()
    exp = np.exp(shifted)
    total = float(exp.sum())
    if total == 0.0:
        return np.zeros_like(values)
    return exp / total
