import logging
import threading
import warnings
from pathlib import Path

import numpy as np

from app.config import Settings
from app.engine.types import DetectedFace
from app.errors import AlignmentError

logger = logging.getLogger("face_engine.model")


class InsightFaceAnalyzer:
    """SCRFD detection plus ArcFace embeddings from an InsightFace model pack.

    buffalo_l is the default pack: a face becomes one L2-normalized 512-d vector.
    """

    def __init__(self, settings: Settings):
        self.model_name = settings.model_name
        self._det_size = settings.det_size
        self._lock = threading.Lock()
        warnings.filterwarnings(
            "ignore",
            message="`estimate` is deprecated",
            category=FutureWarning,
        )
        model_root = Path(settings.model_dir).resolve()
        model_root.mkdir(parents=True, exist_ok=True)
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "InsightFace is not installed. Run scripts/install_insightface.py and try again."
            ) from exc

        logger.info(
            "Loading InsightFace %s (ArcFace embeddings). The first run downloads the model pack into %s.",
            settings.model_name,
            model_root,
        )
        self.app = FaceAnalysis(
            name=settings.model_name,
            root=str(model_root.parent),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(
            ctx_id=-1,
            det_thresh=0.30,
            det_size=(settings.det_size, settings.det_size),
        )
        recognition = self.app.models.get("recognition")
        if recognition is None:
            raise RuntimeError(f"The {settings.model_name} pack has no recognition model.")
        self._recognition = recognition
        logger.info("Face model ready: %s", settings.model_name)

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        # A 640 input is right for a camera frame. A tight face crop is missed
        # at that size, so try again near the photo's own size.
        for det_size in self._det_sizes(image_bgr):
            faces = self._detect_at(image_bgr, det_size)
            if faces:
                return faces
        return []

    def _det_sizes(self, image_bgr: np.ndarray) -> list[int]:
        sizes = [self._det_size]
        short_side = min(int(image_bgr.shape[0]), int(image_bgr.shape[1]))
        if short_side < self._det_size:
            fitted = max(128, (short_side // 32) * 32)
            if fitted not in sizes:
                sizes.append(fitted)
        return sizes

    def _detect_at(self, image_bgr: np.ndarray, det_size: int) -> list[DetectedFace]:
        try:
            with self._lock:
                self.app.det_model.input_size = (det_size, det_size)
                bboxes, keypoints = self.app.det_model.detect(image_bgr, max_num=0, metric="default")
        except ValueError as exc:
            # InsightFace's detector raises when a frame contains no faces.
            if "at least one array" in str(exc):
                return []
            raise
        if bboxes is None or len(bboxes) == 0:
            return []
        faces: list[DetectedFace] = []
        for index, row in enumerate(bboxes):
            kps = None if keypoints is None else keypoints[index]
            if kps is None:
                continue
            x1, y1, x2, y2 = [float(value) for value in row[:4]]
            faces.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    det_score=float(row[4]),
                    kps=np.asarray(kps, dtype=np.float32),
                )
            )
        return faces

    def embed(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        from insightface.app.common import Face
        from insightface.utils import face_align

        landmarks = np.asarray(face.kps, dtype=np.float32)
        aligned = face_align.norm_crop(image_bgr, landmark=landmarks, image_size=112)
        if aligned is None or aligned.size == 0:
            raise AlignmentError("Face alignment failed.")
        holder = Face(
            bbox=np.asarray(face.bbox, dtype=np.float32),
            kps=landmarks,
            det_score=face.det_score,
        )
        with self._lock:
            self._recognition.get(image_bgr, holder)
        embedding = getattr(holder, "embedding", None)
        if embedding is None:
            raise AlignmentError("Recognition model did not produce an embedding.")
        return np.asarray(embedding, dtype=np.float32).reshape(-1)
