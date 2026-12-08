import hashlib
import hmac
import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.engine.images import decode_base64_image
from app.errors import EnrollmentError
from app.models import FaceSample, Person
from app.schemas import Decision, EnrollBody, ImageBody, LogOut, PersonOut, StatusBody, VerifyBody
from app.services.recognition import FaceService


def get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_service(request: Request) -> FaceService:
    return request.app.state.service


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    expected = request.app.state.settings.api_key
    if not expected:
        return
    if x_api_key is None or not _keys_match(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid API key.")


router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


_TEST_PAGE = Path(__file__).resolve().parents[1] / "static" / "test.html"


def register(app) -> None:
    app.add_api_route("/", root, methods=["GET"])
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/try", test_console, methods=["GET"])
    app.include_router(router)


def root():
    return {
        "service": "face-engine",
        "health": "/health",
        "docs": "/docs",
        "try": "/try",
        "grant_rule": "Grant access only when the identify response has access equal to granted.",
    }


def test_console():
    return FileResponse(_TEST_PAGE)


def health(request: Request, db: Session = Depends(get_db)):
    settings = request.app.state.settings
    analyzer = request.app.state.analyzer
    people = db.scalar(select(func.count()).select_from(Person)) or 0
    samples = db.scalar(select(func.count()).select_from(FaceSample)) or 0
    return {
        "status": "ok",
        "model_loaded": analyzer is not None,
        "model_name": getattr(analyzer, "model_name", settings.model_name),
        "detector": "scrfd",
        "embedding": "arcface",
        "match": "cosine",
        "threshold": settings.face_threshold,
        "margin": settings.face_margin,
        "liveness_mode": request.app.state.service.pipeline.liveness_mode,
        "registered_people": int(people),
        "registered_embeddings": int(samples),
        "grant_rule": "Grant access only when access is 'granted'. The closest face is not enough.",
    }


@router.post("/enroll", response_model=PersonOut, status_code=201)
def enroll(
    full_name: str = Form(...),
    image: UploadFile = File(...),
    external_id: str | None = Form(default=None),
    notes: str | None = Form(default=None),
    details: str | None = Form(default=None),
    db: Session = Depends(get_db),
    service: FaceService = Depends(get_service),
):
    return service.enroll(
        db,
        _read_upload(image, service),
        full_name,
        external_id=external_id,
        notes=notes,
        details=_details_from_form(details),
    )


@router.post("/enroll/base64", response_model=PersonOut, status_code=201)
def enroll_base64(body: EnrollBody, db: Session = Depends(get_db), service: FaceService = Depends(get_service)):
    data = decode_base64_image(body.image_base64, service.settings.max_image_bytes)
    return service.enroll(
        db,
        data,
        body.full_name,
        external_id=body.external_id,
        notes=body.notes,
        details=body.details,
    )


@router.get("/persons", response_model=list[PersonOut])
def list_persons(db: Session = Depends(get_db), service: FaceService = Depends(get_service)):
    return service.list_people(db)


@router.get("/persons/{person_id}", response_model=PersonOut)
def get_person(person_id: str, db: Session = Depends(get_db), service: FaceService = Depends(get_service)):
    person = service.get_person(db, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Person not found.")
    return person


@router.patch("/persons/{person_id}", response_model=PersonOut)
def update_person(
    person_id: str,
    body: StatusBody,
    db: Session = Depends(get_db),
    service: FaceService = Depends(get_service),
):
    person = service.set_status(db, person_id, body.status)
    if person is None:
        raise HTTPException(status_code=404, detail="Person not found.")
    return person


@router.delete("/persons/{person_id}", status_code=204)
def delete_person(person_id: str, db: Session = Depends(get_db), service: FaceService = Depends(get_service)):
    if not service.delete_person(db, person_id):
        raise HTTPException(status_code=404, detail="Person not found.")


@router.post("/persons/{person_id}/samples", response_model=PersonOut, status_code=201)
def add_sample(
    person_id: str,
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
    service: FaceService = Depends(get_service),
):
    return service.add_sample(db, person_id, _read_upload(image, service))


@router.post("/persons/{person_id}/samples/base64", response_model=PersonOut, status_code=201)
def add_sample_base64(
    person_id: str,
    body: ImageBody,
    db: Session = Depends(get_db),
    service: FaceService = Depends(get_service),
):
    data = decode_base64_image(body.image_base64, service.settings.max_image_bytes)
    return service.add_sample(db, person_id, data)


@router.post("/identify", response_model=Decision)
def identify(
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
    service: FaceService = Depends(get_service),
):
    return service.identify(db, _read_upload(image, service))


@router.post("/identify/base64", response_model=Decision)
def identify_base64(body: ImageBody, db: Session = Depends(get_db), service: FaceService = Depends(get_service)):
    data = decode_base64_image(body.image_base64, service.settings.max_image_bytes)
    return service.identify(db, data)


@router.post("/verify", response_model=Decision)
def verify(
    person_id: str = Form(...),
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
    service: FaceService = Depends(get_service),
):
    return service.verify(db, _read_upload(image, service), person_id)


@router.post("/verify/base64", response_model=Decision)
def verify_base64(body: VerifyBody, db: Session = Depends(get_db), service: FaceService = Depends(get_service)):
    data = decode_base64_image(body.image_base64, service.settings.max_image_bytes)
    return service.verify(db, data, body.person_id)


@router.get("/logs", response_model=list[LogOut])
def list_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    service: FaceService = Depends(get_service),
):
    return service.list_logs(db, limit, offset)


def _read_upload(image: UploadFile, service: FaceService) -> bytes:
    from app.errors import ImageDecodeError

    data = image.file.read(service.settings.max_image_bytes + 1)
    if not data:
        raise ImageDecodeError("Empty image.")
    if len(data) > service.settings.max_image_bytes:
        raise ImageDecodeError("Image exceeds the size limit.")
    return data


def _details_from_form(raw: str | None) -> dict | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EnrollmentError(422, "invalid_details", "details must be a JSON object.") from exc
    if not isinstance(value, dict):
        raise EnrollmentError(422, "invalid_details", "details must be a JSON object.")
    return value


def _keys_match(provided: str, expected: str) -> bool:
    return hmac.compare_digest(
        hashlib.sha256(provided.encode("utf-8")).digest(),
        hashlib.sha256(expected.encode("utf-8")).digest(),
    )
