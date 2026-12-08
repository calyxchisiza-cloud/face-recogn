from dataclasses import dataclass

import cv2
import numpy as np

from app.config import Settings
from app.engine.geometry import estimate_pose
from app.engine.types import DetectedFace


@dataclass
class QualityReport:
    passed: bool
    issues: list[str]
    blur: float | None
    brightness: float | None
    det_score: float
    face_px: float
    yaw: float | None
    pitch: float | None
    roll: float | None

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "issues": list(self.issues),
            "blur": _round(self.blur),
            "brightness": _round(self.brightness),
            "det_score": _round(self.det_score),
            "face_px": _round(self.face_px),
            "yaw": _round(self.yaw),
            "pitch": _round(self.pitch),
            "roll": _round(self.roll),
        }


def assess_quality(image_bgr: np.ndarray, face: DetectedFace, settings: Settings) -> QualityReport:
    x1, y1, x2, y2 = face.bbox
    face_px = float(min(x2 - x1, y2 - y1))
    issues: list[str] = []
    if face_px < settings.min_face_px:
        issues.append("face_too_small")

    crop = _crop(image_bgr, face.bbox)
    blur = None
    brightness = None
    if crop is None:
        issues.append("invalid_crop")
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        if blur < settings.min_blur:
            issues.append("too_blurry")
        if brightness < settings.min_brightness:
            issues.append("too_dark")
        elif brightness > settings.max_brightness:
            issues.append("too_bright")

    pitch = yaw = roll = None
    try:
        pitch, yaw, roll = estimate_pose(face.kps)
    except (TypeError, ValueError):
        issues.append("alignment_failed")
    else:
        if abs(yaw) > settings.max_yaw:
            issues.append("yaw_too_high")
        if abs(pitch) > settings.max_pitch:
            issues.append("pitch_too_high")
        if abs(roll) > settings.max_roll:
            issues.append("roll_too_high")

    return QualityReport(
        passed=not issues,
        issues=issues,
        blur=blur,
        brightness=brightness,
        det_score=float(face.det_score),
        face_px=face_px,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
    )


def _crop(image_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    left = max(0, int(np.floor(x1)))
    top = max(0, int(np.floor(y1)))
    right = min(width, int(np.ceil(x2)))
    bottom = min(height, int(np.ceil(y2)))
    if right - left < 8 or bottom - top < 8:
        return None
    crop = image_bgr[top:bottom, left:right]
    if crop.size == 0:
        return None
    return crop


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 2)
