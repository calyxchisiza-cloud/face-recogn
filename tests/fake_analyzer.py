import numpy as np

from app.engine.geometry import scale_template_kps
from app.engine.types import DetectedFace


def embedding_for(identity: int) -> np.ndarray:
    generator = np.random.default_rng(10_000 + int(identity))
    vector = generator.standard_normal(512).astype(np.float32)
    return vector / np.linalg.norm(vector)


class FakeAnalyzer:
    """Test stand-in for InsightFace.

    The image carries three marker pixels so the API can be exercised without
    downloading ArcFace weights. Real photos go through InsightFaceAnalyzer.
    """

    model_name = "fake-arcface"

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        if image_bgr.ndim != 3 or image_bgr.shape[0] < 1 or image_bgr.shape[1] < 3:
            return []
        count = int(image_bgr[0, 1, 0])
        flag = int(image_bgr[0, 2, 0])
        if count <= 0:
            return []
        height, width = image_bgr.shape[:2]
        margin = max(1.0, min(height, width) * 0.1)
        if width - 2 * margin < 2 or height - 2 * margin < 2:
            bbox = (0.0, 0.0, float(max(width - 1, 1)), float(max(height - 1, 1)))
        else:
            bbox = (margin, margin, float(width) - margin, float(height) - margin)
        det_score = 0.2 if flag == 1 else 0.99
        keypoints = scale_template_kps(bbox)
        return [
            DetectedFace(bbox=bbox, det_score=det_score, kps=keypoints)
            for _ in range(min(count, 5))
        ]

    def embed(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        identity = int(image_bgr[0, 0, 0])
        if identity <= 0:
            raise RuntimeError("test image is missing an identity marker")
        return embedding_for(identity)
