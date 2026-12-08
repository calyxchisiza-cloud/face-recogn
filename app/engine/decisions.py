from app.config import Settings
from app.engine.liveness import LivenessOutcome
from app.engine.matcher import RankOutcome, brief
from app.engine.quality import QualityReport
from app.schemas import Decision, PersonBrief

FULL_STAGES = ["input", "detection", "alignment", "quality", "extraction", "liveness", "match"]


def r4(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def skipped_liveness(detail: str = "not_run") -> dict:
    return {"status": "skipped", "score": None, "detail": detail}


def deny(
    *,
    settings: Settings,
    reason: str,
    message: str,
    stopped_at: str,
    stages: list[str],
    face_count: int = 0,
    quality: dict | None = None,
    liveness: dict | None = None,
    registration_status: str = "not_evaluated",
    match_found: bool = False,
    person: PersonBrief | None = None,
    score: float | None = None,
    gallery_size: int = 0,
    embedding_count: int = 0,
) -> Decision:
    return Decision(
        match_found=match_found,
        access="denied",
        reason=reason,
        registration_status=registration_status,
        message=message,
        score=r4(score),
        threshold=settings.face_threshold,
        person=person,
        quality=quality,
        liveness=liveness or skipped_liveness(),
        face_count=face_count,
        gallery_size=gallery_size,
        embedding_count=embedding_count,
        stopped_at=stopped_at,
        stages_completed=stages,
    )


def decision_from_rank(
    outcome: RankOutcome,
    quality: QualityReport,
    liveness: LivenessOutcome,
    settings: Settings,
    gallery_size: int,
    embedding_count: int,
    face_count: int,
) -> Decision:
    quality_dict = quality.as_dict()
    live = liveness.as_dict()
    score = outcome.score
    if outcome.kind == "grant" and outcome.entry is not None:
        person = brief(outcome.entry)
        return Decision(
            match_found=True,
            access="granted",
            reason="match",
            registration_status="registered",
            message=(
                f"Match found. {person.full_name}. Access granted. "
                f"Similarity {score:.2f} (threshold {settings.face_threshold:.2f}). "
                f"Compared against {gallery_size} registered identities."
            ),
            score=r4(score),
            threshold=settings.face_threshold,
            person=person,
            quality=quality_dict,
            liveness=live,
            face_count=face_count,
            gallery_size=gallery_size,
            embedding_count=embedding_count,
            stopped_at="match",
            stages_completed=FULL_STAGES,
        )
    if outcome.kind == "inactive" and outcome.entry is not None:
        person = brief(outcome.entry)
        return Decision(
            match_found=True,
            access="denied",
            reason="person_not_active",
            registration_status="inactive",
            message=(
                f"Match found. {person.full_name}. Access denied. "
                f"Registration status: {person.status}."
            ),
            score=r4(score),
            threshold=settings.face_threshold,
            person=person,
            quality=quality_dict,
            liveness=live,
            face_count=face_count,
            gallery_size=gallery_size,
            embedding_count=embedding_count,
            stopped_at="match",
            stages_completed=FULL_STAGES,
        )
    if outcome.kind == "ambiguous":
        return Decision(
            match_found=False,
            access="denied",
            reason="ambiguous_match",
            registration_status="ambiguous",
            message=(
                "Match not found. Access denied. The closest registered identities "
                "are too similar to tell apart. Registration status: ambiguous."
            ),
            score=r4(score),
            threshold=settings.face_threshold,
            person=None,
            quality=quality_dict,
            liveness=live,
            face_count=face_count,
            gallery_size=gallery_size,
            embedding_count=embedding_count,
            stopped_at="match",
            stages_completed=FULL_STAGES,
        )
    if gallery_size == 0:
        extra = "There are no registered faces yet."
    elif score is None:
        extra = "No stored embedding was comparable."
    else:
        extra = f"Best similarity {score:.2f} is below the threshold {settings.face_threshold:.2f}."
    return Decision(
        match_found=False,
        access="denied",
        reason="identity_unknown",
        registration_status="not_found",
        message=(
            "Match not found. Access denied. Identity unknown. "
            f"Registration status: not found. {extra} "
            f"Compared against {gallery_size} registered identities."
        ),
        score=r4(score),
        threshold=settings.face_threshold,
        person=None,
        quality=quality_dict,
        liveness=live,
        face_count=face_count,
        gallery_size=gallery_size,
        embedding_count=embedding_count,
        stopped_at="match",
        stages_completed=FULL_STAGES,
    )


def build_verify_decision(
    *,
    kind: str,
    score: float | None,
    person: PersonBrief | None,
    quality: QualityReport,
    liveness: LivenessOutcome,
    settings: Settings,
    gallery_size: int,
    embedding_count: int,
) -> Decision:
    quality_dict = quality.as_dict()
    live = liveness.as_dict()
    common = dict(
        quality=quality_dict,
        liveness=live,
        face_count=1,
        gallery_size=gallery_size,
        embedding_count=embedding_count,
        threshold=settings.face_threshold,
        stages_completed=list(FULL_STAGES),
        stopped_at="match",
        score=r4(score),
    )
    if kind == "grant" and person is not None and score is not None:
        return Decision(
            match_found=True,
            access="granted",
            reason="match",
            registration_status="registered",
            message=(
                f"Match found. {person.full_name}. Access granted. "
                f"Similarity {score:.2f} (threshold {settings.face_threshold:.2f})."
            ),
            person=person,
            **common,
        )
    if kind == "inactive" and person is not None:
        return Decision(
            match_found=True,
            access="denied",
            reason="person_not_active",
            registration_status="inactive",
            message=(
                f"Match found. {person.full_name}. Access denied. "
                f"Registration status: {person.status}."
            ),
            person=person,
            **common,
        )
    if kind == "mismatch":
        return Decision(
            match_found=False,
            access="denied",
            reason="identity_mismatch",
            registration_status="not_found",
            message="Match not found. Access denied. The face does not match the requested identity.",
            person=None,
            **common,
        )
    return Decision(
        match_found=False,
        access="denied",
        reason="verify_failed",
        registration_status="not_found",
        message=(
            "Match not found. Access denied. Identity unknown. "
            "Registration status: not found."
        ),
        person=None,
        **common,
    )


def apply_liveness(decision: Decision, outcome: LivenessOutcome, mode: str) -> Decision:
    updated = decision.model_copy(update={"liveness": outcome.as_dict()})
    if mode == "off" or outcome.status in {"skipped", "passed"}:
        return updated
    if outcome.status == "unavailable":
        reason = "liveness_unavailable"
        message = "Liveness model is required but not available. Access denied."
        match_found = False
        person = None
    elif outcome.status == "failed":
        reason = "liveness_failed"
        if updated.match_found and updated.person is not None:
            message = (
                f"Face matched {updated.person.full_name}, but liveness detection failed. "
                "Access denied."
            )
            match_found = True
            person = updated.person
        else:
            message = "Liveness detection failed. Access denied. Identity unknown."
            match_found = False
            person = None
    else:
        return updated
    return updated.model_copy(
        update={
            "access": "denied",
            "reason": reason,
            "message": message,
            "match_found": match_found,
            "person": person,
            "stopped_at": "liveness",
        }
    )


def liveness_blocks(outcome: LivenessOutcome, mode: str) -> bool:
    if mode == "off" or outcome.status in {"passed", "skipped"}:
        return False
    return outcome.status in {"failed", "unavailable"}
