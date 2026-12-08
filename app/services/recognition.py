import json
import logging
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings
from app.engine.decisions import FULL_STAGES, apply_liveness, build_verify_decision, deny, r4
from app.engine.images import decode_image
from app.engine.matcher import GalleryEntry, RankOutcome, best_score, judge, rank_gallery
from app.engine.pipeline import FacePipeline, Prepared, enrollment_liveness_block
from app.engine.vectors import EMBEDDING_DIM, pack_embedding, unpack_embedding
from app.errors import EnrollmentError
from app.models import FaceSample, Person, RecognitionLog, utcnow
from app.schemas import LogOut, PersonBrief, PersonOut

logger = logging.getLogger("face_engine")


class FaceService:
    def __init__(self, settings: Settings, analyzer, liveness, liveness_mode: str):
        self.settings = settings
        self.pipeline = FacePipeline(settings, analyzer, liveness, liveness_mode)

    def enroll(
        self,
        db: Session,
        image_bytes: bytes,
        full_name: str,
        external_id: str | None = None,
        notes: str | None = None,
        details: dict | None = None,
    ) -> PersonOut:
        name = _clean_name(full_name)
        external_id = _clean_external_id(external_id)
        notes = _clean_notes(notes)
        details = _clean_details(details)
        if external_id:
            taken = db.scalar(select(Person).where(Person.external_id == external_id))
            if taken is not None:
                raise EnrollmentError(
                    409,
                    "external_id_taken",
                    f"external_id is already used by {taken.full_name}.",
                    person_id=taken.id,
                )

        prepared = self._prepare_for_storage(db, image_bytes, operation="enroll")
        gallery = self._gallery(db)
        outcome = judge(
            prepared.embedding,
            gallery,
            self.settings.face_threshold,
            self.settings.face_margin,
        )
        if outcome.entry is not None and outcome.score is not None and outcome.score >= self.settings.face_threshold:
            message = f"This face is already registered as {outcome.entry.full_name}."
            decision = deny(
                settings=self.settings,
                reason="duplicate_face",
                message=message,
                stopped_at="match",
                stages=list(FULL_STAGES),
                face_count=prepared.face_count,
                quality=prepared.quality.as_dict(),
                liveness=prepared.liveness.as_dict(),
                registration_status="registered" if outcome.entry.status == "active" else "inactive",
                match_found=True,
                person=_brief_entry(outcome.entry),
                score=outcome.score,
                gallery_size=len({item.person_id for item in gallery}),
                embedding_count=len(gallery),
            )
            self._log(db, "enroll", decision, outcome, access="rejected")
            raise EnrollmentError(
                409,
                "duplicate_face",
                message,
                person_id=outcome.entry.person_id,
                status=outcome.entry.status,
                score=r4(outcome.score),
            )

        person = Person(
            id=str(uuid4()),
            full_name=name,
            external_id=external_id,
            status="active",
            notes=notes,
            details=details,
            created_at=utcnow(),
        )
        sample = self._sample(person.id, prepared)
        db.add(person)
        db.add(sample)
        db.flush()
        described = self._describe(person, 1)
        self._log(
            db,
            "enroll",
            _enrolled_decision(self.settings, person, prepared, len(gallery)),
            None,
            access="enrolled",
            commit=False,
        )
        self._commit(db)
        logger.info("enrolled person=%s name=%s", person.id, person.full_name)
        return described

    def add_sample(self, db: Session, person_id: str, image_bytes: bytes) -> PersonOut:
        person = db.get(Person, person_id)
        if person is None:
            raise EnrollmentError(404, "person_not_found", "No registered person with that id.")
        if person.status != "active":
            raise EnrollmentError(
                409,
                "person_not_active",
                f"{person.full_name} is {person.status}. Reactivate them before adding a face sample.",
            )
        count = self._sample_count(db, person.id)
        if count >= self.settings.max_samples_per_person:
            raise EnrollmentError(
                422,
                "sample_limit",
                f"This person already has the maximum of {self.settings.max_samples_per_person} face samples.",
            )

        prepared = self._prepare_for_storage(db, image_bytes, operation="enroll")
        gallery = self._gallery(db)
        own = [entry for entry in gallery if entry.person_id == person.id]
        others = [entry for entry in gallery if entry.person_id != person.id]
        own_score = best_score(prepared.embedding, own)
        other_ranked = rank_gallery(prepared.embedding, others)
        if other_ranked and other_ranked[0][1] >= self.settings.face_threshold:
            other = other_ranked[0][0]
            raise EnrollmentError(
                409,
                "duplicate_face",
                f"This face is already registered as {other.full_name}.",
                person_id=other.person_id,
                status=other.status,
                score=r4(other_ranked[0][1]),
            )
        if own_score is None or own_score < self.settings.face_threshold:
            raise EnrollmentError(
                422,
                "sample_mismatch",
                "This photo does not match the person it would be added to.",
                score=r4(own_score),
            )

        sample = self._sample(person.id, prepared)
        db.add(sample)
        self._log(
            db,
            "enroll",
            _sample_added_decision(self.settings, person, prepared, own_score),
            None,
            access="enrolled",
            commit=False,
        )
        self._commit(db)
        return self._describe(person, count + 1)

    def identify(self, db: Session, image_bytes: bytes):
        image = decode_image(image_bytes)
        gallery = self._gallery(db)
        decision, outcome = self.pipeline.identify(image, gallery)
        self._log(db, "identify", decision, outcome)
        self._emit(decision)
        return decision

    def verify(self, db: Session, image_bytes: bytes, person_id: str):
        image = decode_image(image_bytes)
        person = db.get(Person, person_id)
        if person is None:
            decision = deny(
                settings=self.settings,
                reason="person_not_found",
                message=(
                    "Match not found. Access denied. Identity unknown. "
                    "Registration status: not found."
                ),
                stopped_at="match",
                stages=["input"],
                registration_status="not_found",
            )
            self._log(db, "verify", decision, None)
            self._emit(decision)
            return decision

        gallery = self._gallery(db)
        gated = self.pipeline.gate(image)
        people = len({entry.person_id for entry in gallery})
        if not isinstance(gated, Prepared):
            decision = gated.model_copy(update={"gallery_size": people, "embedding_count": len(gallery)})
            self._log(db, "verify", decision, None)
            self._emit(decision)
            return decision

        own = [entry for entry in gallery if entry.person_id == person.id]
        others = [entry for entry in gallery if entry.person_id != person.id]
        claimed_score = best_score(gated.embedding, own)
        other_ranked = rank_gallery(gated.embedding, others)
        other_entry = other_ranked[0][0] if other_ranked else None
        other_score = other_ranked[0][1] if other_ranked else None
        person_brief = _brief_person(person)

        if claimed_score is not None and claimed_score >= self.settings.face_threshold:
            kind = "inactive" if person.status != "active" else "grant"
            logged_entry = rank_gallery(gated.embedding, own)[0][0]
            outcome = RankOutcome(kind, claimed_score, other_score, logged_entry, other_entry)
            shown_score = claimed_score
        elif other_score is not None and other_score >= self.settings.face_threshold:
            kind = "mismatch"
            outcome = RankOutcome("mismatch", claimed_score, other_score, other_entry, None)
            shown_score = claimed_score
        else:
            kind = "verify_failed"
            outcome = RankOutcome("unknown", claimed_score, other_score, other_entry, None)
            shown_score = claimed_score

        decision = build_verify_decision(
            kind=kind,
            score=shown_score,
            person=person_brief,
            quality=gated.quality,
            liveness=gated.liveness,
            settings=self.settings,
            gallery_size=people,
            embedding_count=len(gallery),
        )
        decision = apply_liveness(decision, gated.liveness, self.pipeline.liveness_mode)
        self._log(db, "verify", decision, outcome)
        self._emit(decision)
        return decision

    def list_people(self, db: Session) -> list[PersonOut]:
        people = db.scalars(select(Person).order_by(Person.created_at.asc())).all()
        counts = {
            person_id: count
            for person_id, count in db.execute(
                select(FaceSample.person_id, func.count()).group_by(FaceSample.person_id)
            ).all()
        }
        return [self._describe(person, int(counts.get(person.id, 0))) for person in people]

    def get_person(self, db: Session, person_id: str) -> PersonOut | None:
        person = db.get(Person, person_id)
        if person is None:
            return None
        return self._describe(person, self._sample_count(db, person.id))

    def set_status(self, db: Session, person_id: str, status: str) -> PersonOut | None:
        person = db.get(Person, person_id)
        if person is None:
            return None
        person.status = status
        db.add(
            RecognitionLog(
                id=str(uuid4()),
                operation="status",
                access="denied" if status != "active" else "enrolled",
                reason=f"status_{status}",
                person_id=person.id,
                score=None,
                message=f"{person.full_name} is now {status}.",
                details={"status": status, "full_name": person.full_name},
                created_at=utcnow(),
            )
        )
        self._commit(db)
        return self._describe(person, self._sample_count(db, person.id))

    def delete_person(self, db: Session, person_id: str) -> bool:
        person = db.get(Person, person_id)
        if person is None:
            return False
        db.add(
            RecognitionLog(
                id=str(uuid4()),
                operation="delete",
                access="rejected",
                reason="deleted",
                person_id=None,
                score=None,
                message=f"Removed {person.full_name}.",
                details={"removed_person_id": person.id, "full_name": person.full_name},
                created_at=utcnow(),
            )
        )
        db.delete(person)
        self._commit(db)
        return True

    def list_logs(self, db: Session, limit: int, offset: int) -> list[LogOut]:
        limit = min(max(limit, 1), 200)
        offset = max(offset, 0)
        rows = db.scalars(
            select(RecognitionLog).order_by(RecognitionLog.created_at.desc()).limit(limit).offset(offset)
        ).all()
        return [LogOut.model_validate(row) for row in rows]

    def _prepare_for_storage(self, db: Session, image_bytes: bytes, operation: str) -> Prepared:
        image = decode_image(image_bytes)
        gated = self.pipeline.gate(image)
        if not isinstance(gated, Prepared):
            self._log(db, operation, gated, None, access="rejected")
            raise EnrollmentError(422, gated.reason, gated.message, decision=gated.model_dump())
        blocked = enrollment_liveness_block(gated, self.pipeline.liveness_mode, self.settings)
        if blocked is not None:
            self._log(db, operation, blocked, None, access="rejected")
            raise EnrollmentError(422, blocked.reason, blocked.message, decision=blocked.model_dump())
        if gated.embedding.shape != (EMBEDDING_DIM,):
            raise EnrollmentError(
                422,
                "bad_embedding",
                f"Expected a {EMBEDDING_DIM}-dimension face embedding.",
            )
        existing_dim = db.scalar(select(FaceSample.embedding_dim).limit(1))
        if existing_dim is not None and int(existing_dim) != EMBEDDING_DIM:
            raise EnrollmentError(
                409,
                "model_mismatch",
                "Stored faces were embedded with a different model. Start a new database or use the original model.",
            )
        return gated

    def _gallery(self, db: Session) -> list[GalleryEntry]:
        rows = db.execute(
            select(FaceSample, Person)
            .join(Person, FaceSample.person_id == Person.id)
            .where(Person.status.in_(("active", "suspended")))
        ).all()
        gallery: list[GalleryEntry] = []
        for sample, person in rows:
            gallery.append(
                GalleryEntry(
                    person_id=person.id,
                    full_name=person.full_name,
                    external_id=person.external_id,
                    status=person.status,
                    details=dict(person.details or {}),
                    embedding=unpack_embedding(sample.embedding),
                )
            )
        return gallery

    def _sample(self, person_id: str, prepared: Prepared) -> FaceSample:
        return FaceSample(
            id=str(uuid4()),
            person_id=person_id,
            embedding=pack_embedding(prepared.embedding),
            embedding_dim=EMBEDDING_DIM,
            det_score=float(prepared.quality.det_score),
            created_at=utcnow(),
        )

    def _sample_count(self, db: Session, person_id: str) -> int:
        return int(
            db.scalar(
                select(func.count()).select_from(FaceSample).where(FaceSample.person_id == person_id)
            )
            or 0
        )

    def _describe(self, person: Person, sample_count: int) -> PersonOut:
        return PersonOut(
            id=person.id,
            full_name=person.full_name,
            external_id=person.external_id,
            status=person.status,
            notes=person.notes,
            details=dict(person.details or {}),
            sample_count=sample_count,
            created_at=person.created_at,
        )

    def _log(
        self,
        db: Session,
        operation: str,
        decision,
        outcome: RankOutcome | None,
        access: str | None = None,
        commit: bool = True,
    ) -> None:
        closest_id = None
        closest_name = None
        second_id = None
        second_score = None
        if outcome is not None and outcome.entry is not None:
            closest_id = outcome.entry.person_id
            closest_name = outcome.entry.full_name
        if outcome is not None and outcome.second is not None:
            second_id = outcome.second.person_id
        if outcome is not None:
            second_score = outcome.second_score
        person_id = decision.person.id if decision.person is not None else None
        details = {
            "closest_person_id": closest_id,
            "closest_person_name": closest_name,
            "closest_is_not_a_match": closest_id is not None and not decision.match_found,
            "second_person_id": second_id,
            "second_score": r4(second_score),
            "threshold": decision.threshold,
            "margin": self.settings.face_margin,
            "quality": decision.quality,
            "liveness": decision.liveness,
            "gallery_size": decision.gallery_size,
            "embedding_count": decision.embedding_count,
            "stopped_at": decision.stopped_at,
            "stages_completed": decision.stages_completed,
        }
        db.add(
            RecognitionLog(
                id=str(uuid4()),
                operation=operation,
                access=access or decision.access,
                reason=decision.reason,
                person_id=person_id,
                score=decision.score,
                message=decision.message,
                details=details,
                created_at=utcnow(),
            )
        )
        if commit:
            self._commit(db)

    def _commit(self, db: Session) -> None:
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise EnrollmentError(409, "external_id_taken", "external_id is already in use.")

    def _emit(self, decision) -> None:
        logger.info(
            "decision access=%s reason=%s score=%s person=%s",
            decision.access,
            decision.reason,
            decision.score,
            decision.person.id if decision.person else None,
        )


def _brief_person(person: Person) -> PersonBrief:
    return PersonBrief(
        id=person.id,
        full_name=person.full_name,
        external_id=person.external_id,
        status=person.status,
        details=dict(person.details or {}),
    )


def _brief_entry(entry: GalleryEntry) -> PersonBrief:
    return PersonBrief(
        id=entry.person_id,
        full_name=entry.full_name,
        external_id=entry.external_id,
        status=entry.status,
        details=dict(entry.details or {}),
    )


def _enrolled_decision(settings: Settings, person: Person, prepared: Prepared, gallery_size: int):
    from app.schemas import Decision

    return Decision(
        match_found=False,
        access="denied",
        reason="enrolled",
        registration_status="registered",
        message=f"Registered {person.full_name}.",
        score=None,
        threshold=settings.face_threshold,
        person=_brief_person(person),
        quality=prepared.quality.as_dict(),
        liveness=prepared.liveness.as_dict(),
        face_count=1,
        gallery_size=gallery_size,
        embedding_count=gallery_size,
        stopped_at="match",
        stages_completed=list(FULL_STAGES),
    )


def _sample_added_decision(settings: Settings, person: Person, prepared: Prepared, score: float):
    from app.schemas import Decision

    return Decision(
        match_found=True,
        access="denied",
        reason="sample_added",
        registration_status="registered",
        message=f"Added another face sample for {person.full_name}.",
        score=r4(score),
        threshold=settings.face_threshold,
        person=_brief_person(person),
        quality=prepared.quality.as_dict(),
        liveness=prepared.liveness.as_dict(),
        face_count=1,
        gallery_size=0,
        embedding_count=0,
        stopped_at="match",
        stages_completed=list(FULL_STAGES),
    )


def _clean_name(value: str) -> str:
    name = " ".join(value.split())
    if not name:
        raise EnrollmentError(422, "invalid_name", "A name is required.")
    if len(name) > 200:
        raise EnrollmentError(422, "invalid_name", "Name is too long.")
    return name


def _clean_external_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > 120:
        raise EnrollmentError(422, "invalid_external_id", "external_id is too long.")
    return cleaned


def _clean_notes(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > 2000:
        raise EnrollmentError(422, "invalid_notes", "Notes are too long.")
    return cleaned


def _clean_details(value: dict | None) -> dict:
    if not value:
        return {}
    if not isinstance(value, dict):
        raise EnrollmentError(422, "invalid_details", "details must be an object.")
    try:
        encoded = json.dumps(value)
    except TypeError as exc:
        raise EnrollmentError(422, "invalid_details", "details must be JSON.") from exc
    if len(encoded) > 8000:
        raise EnrollmentError(422, "invalid_details", "details is too large.")
    return json.loads(encoded)
