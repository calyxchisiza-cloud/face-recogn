import numpy as np

from app.config import Settings
from app.engine.geometry import estimate_pose, scale_template_kps
from app.engine.quality import assess_quality
from app.engine.types import DetectedFace


def settings() -> Settings:
    return Settings(
        database_url="sqlite://",
        load_model_on_startup=False,
        liveness_mode="off",
    )


def textured(size: int = 200) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    ys, xs = np.indices((size, size))
    band = ((xs // 6 + ys // 6) % 2).astype(np.uint8) * 50
    image[:, :, 0] = 110
    image[:, :, 1] = 100 + band
    image[:, :, 2] = 120
    return image


def face_at(bbox: tuple[float, float, float, float], det_score: float = 0.99) -> DetectedFace:
    return DetectedFace(bbox=bbox, det_score=det_score, kps=scale_template_kps(bbox))


def test_frontal_textured_face_passes():
    bbox = (20.0, 20.0, 180.0, 180.0)
    report = assess_quality(textured(), face_at(bbox), settings())
    assert report.passed, report.issues
    pitch, yaw, roll = estimate_pose(scale_template_kps(bbox))
    assert abs(pitch) < 15
    assert abs(yaw) < 10
    assert abs(roll) < 10


def test_dark_face_fails():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    report = assess_quality(image, face_at((20.0, 20.0, 180.0, 180.0)), settings())
    assert not report.passed
    assert "too_dark" in report.issues


def test_blurry_face_fails():
    image = np.full((200, 200, 3), 128, dtype=np.uint8)
    report = assess_quality(image, face_at((20.0, 20.0, 180.0, 180.0)), settings())
    assert not report.passed
    assert "too_blurry" in report.issues


def test_small_face_fails():
    report = assess_quality(textured(), face_at((10.0, 10.0, 40.0, 40.0)), settings())
    assert not report.passed
    assert "face_too_small" in report.issues


def test_profile_face_fails():
    bbox = (20.0, 20.0, 180.0, 180.0)
    keypoints = scale_template_kps(bbox)
    keypoints = keypoints.copy()
    keypoints[2, 0] += 0.45 * (bbox[2] - bbox[0])
    face = DetectedFace(bbox=bbox, det_score=0.99, kps=keypoints)
    report = assess_quality(textured(), face, settings())
    assert not report.passed
    assert "yaw_too_high" in report.issues
