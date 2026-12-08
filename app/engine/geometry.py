import math

import numpy as np

# InsightFace's 112px ArcFace alignment template: left eye, right eye, nose,
# left mouth corner, right mouth corner.
SRC_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def scale_template_kps(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    points = SRC_112.copy()
    points[:, 0] = x1 + points[:, 0] / 112.0 * width
    points[:, 1] = y1 + points[:, 1] / 112.0 * height
    return points


def landmarks_ok(kps: np.ndarray | None, image_shape: tuple[int, ...]) -> bool:
    if kps is None:
        return False
    points = np.asarray(kps, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return False
    height, width = image_shape[:2]
    if points[:, 0].min() < -8 or points[:, 1].min() < -8:
        return False
    if points[:, 0].max() > width + 8 or points[:, 1].max() > height + 8:
        return False
    return True


def estimate_pose(kps: np.ndarray) -> tuple[float, float, float]:
    """Rough pitch, yaw, and roll in degrees from five facial landmarks.

    Zero is a frontal face. These are quality gates, not a full head-pose model.
    """
    left_eye, right_eye, nose, mouth_left, mouth_right = np.asarray(kps, dtype=np.float32)
    eye_dx = float(right_eye[0] - left_eye[0])
    eye_dy = float(right_eye[1] - left_eye[1])
    eye_dist = math.hypot(eye_dx, eye_dy) or 1.0
    roll = math.degrees(math.atan2(eye_dy, eye_dx))

    eye_mid = (left_eye + right_eye) / 2.0
    mouth_mid = (mouth_left + mouth_right) / 2.0
    yaw_ratio = float(nose[0] - eye_mid[0]) / eye_dist
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, yaw_ratio * 1.8))))

    face_dy = float(mouth_mid[1] - eye_mid[1]) or 1.0
    pitch_ratio = float(nose[1] - eye_mid[1]) / face_dy
    pitch = (pitch_ratio - 0.45) * 80.0
    return pitch, yaw, roll
