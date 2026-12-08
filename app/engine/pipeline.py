from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.engine.decisions import (
    apply_liveness,
    decision_from_rank,
    deny,
    liveness_blocks,
)
from app.engine.geometry import landmarks_ok
from app.engine.liveness import LivenessOutcome
from app.engine.matcher import GalleryEntry, RankOutcome, judge
from app.engine.quality import QualityReport, assess_quality
from app.engine.types import DetectedFace
from app.engine.vectors import normalize
from app.errors import AlignmentError, ModelNotReady
from app.schemas import Decision


@dataclass
class Prepared:
    embedding: np.ndarray
    quality: QualityReport
    liveness: LivenessOutcome
    face_count: int


class FacePipeline:
    """Detect, align, check quality, embed, then match.

    InsightFace performs geometric alignment inside the ArcFace model. This
    pipeline still refuses a face whose landmarks are missing or off-frame
    before that embedding is trusted.
    """

    def __init__(self, settings: Settings, analyzer, liveness, liveness_mode: str):
        self.settings = settings
        self.analyzer = analyzer
        self.liveness = liveness
        self.liveness_mode = liveness_mode

    def gate(self, image: np.ndarray) -> Prepared | Decision:
        if self.analyzer is None:
            raise ModelNotReady()
        raw = list(self.analyzer.detect(image))
        confident = [face for face in raw if face.det_score >= self.settings.min_det_score]
        if not raw:
            return self._stop(
                "no_face",
                "No face detected. Access denied. Identity was not evaluated.",
                0,
                ["input", "detection"],
                "detection",
            )
        if not confident:
            return self._stop(
                "low_detection_confidence",
                "A face was seen but the detection confidence is too low. Access denied. Identity was not evaluated.",
                len(raw),
                ["input", "detection"],
                "detection",
            )
        if len(confident) > 1:
            return self._stop(
                "multiple_faces",
                "More than one face detected. Access denied. Identity was not evaluated.",
                len(confident),
                ["input", "detection"],
                "detection",
            )

        face: DetectedFace = confident[0]
        if not landmarks_ok(face.kps, image.shape):
            return self._stop(
                "alignment_failed",
                "The face could not be aligned. Access denied. Identity was not evaluated.",
                1,
                ["input", "detection", "alignment"],
                "alignment",
            )

        quality = assess_quality(image, face, self.settings)
        if not quality.passed:
            issues = ", ".join(quality.issues)
            return deny(
                settings=self.settings,
                reason="quality_rejected",
                message=(
                    f"Face quality is too low ({issues}). Access denied. Identity was not evaluated."
                ),
                stopped_at="quality",
                stages=["input", "detection", "alignment", "quality"],
                face_count=1,
                quality=quality.as_dict(),
            )

        try:
            embedding = normalize(self.analyzer.embed(image, face))
        except (AlignmentError, ValueError):
            return self._stop(
                "alignment_failed",
                "The face could not be aligned. Access denied. Identity was not evaluated.",
                1,
                ["input", "detection", "alignment"],
                "alignment",
                quality=quality.as_dict(),
            )

        if self.liveness_mode == "off":
            liveness = LivenessOutcome("skipped", None, "disabled")
        else:
            liveness = self.liveness.assess(image, face.bbox)
        return Prepared(embedding=embedding, quality=quality, liveness=liveness, face_count=1)

    def identify(self, image: np.ndarray, gallery: list[GalleryEntry]) -> tuple[Decision, RankOutcome | None]:
        gated = self.gate(image)
        people = len({entry.person_id for entry in gallery})
        if isinstance(gated, Decision):
            return (
                gated.model_copy(update={"gallery_size": people, "embedding_count": len(gallery)}),
                None,
            )
        outcome = judge(gated.embedding, gallery, self.settings.face_threshold, self.settings.face_margin)
        decision = decision_from_rank(
            outcome,
            gated.quality,
            gated.liveness,
            self.settings,
            people,
            len(gallery),
            gated.face_count,
        )
        return apply_liveness(decision, gated.liveness, self.liveness_mode), outcome

    def _stop(
        self,
        reason: str,
        message: str,
        face_count: int,
        stages: list[str],
        stopped_at: str,
        quality: dict | None = None,
    ) -> Decision:
        return deny(
            settings=self.settings,
            reason=reason,
            message=message,
            stopped_at=stopped_at,
            stages=stages,
            face_count=face_count,
            quality=quality,
        )


def enrollment_liveness_block(prepared: Prepared, mode: str, settings: Settings) -> Decision | None:
    if not liveness_blocks(prepared.liveness, mode):
        return None
    if prepared.liveness.status == "failed":
        reason = "liveness_failed"
        message = "Liveness detection failed. The face was not registered."
    else:
        reason = "liveness_unavailable"
        message = "Liveness model is required but not available. The face was not registered."
    return deny(
        settings=settings,
        reason=reason,
        message=message,
        stopped_at="liveness",
        stages=["input", "detection", "alignment", "quality", "extraction", "liveness"],
        face_count=prepared.face_count,
        quality=prepared.quality.as_dict(),
        liveness=prepared.liveness.as_dict(),
    )
