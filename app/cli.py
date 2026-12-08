import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.errors import EnrollmentError, ImageDecodeError, ModelNotReady
from app.runtime import build_runtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="face-engine", description="Face recognition engine")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="Run the HTTP API")
    serve.add_argument("--port", type=int, default=None)

    enroll = commands.add_parser("enroll", help="Register one person from a face image")
    enroll.add_argument("--name", required=True)
    enroll.add_argument("--image", required=True)
    enroll.add_argument("--external-id", default=None)
    enroll.add_argument("--notes", default=None)

    identify = commands.add_parser("identify", help="Identify the face in an image")
    identify.add_argument("--image", required=True)

    verify = commands.add_parser("verify", help="Check an image against one person id")
    verify.add_argument("--image", required=True)
    verify.add_argument("--person-id", required=True)

    commands.add_parser("persons", help="List registered people")

    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return _serve(args.port)
        if args.command == "persons":
            return _persons()
        if args.command == "enroll":
            return _enroll(args)
        if args.command == "identify":
            return _identify(args.image)
        if args.command == "verify":
            return _verify(args.image, args.person_id)
    except (EnrollmentError, ImageDecodeError, ModelNotReady) as exc:
        print(json.dumps({"reason": getattr(exc, "reason", "error"), "message": str(exc)}))
        return 1
    return 1


def _serve(port: int | None) -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host="0.0.0.0", port=port or settings.port)
    return 0


def _persons() -> int:
    factory, service = _stack(load_model=False)
    db = factory()
    try:
        people = service.list_people(db)
    finally:
        db.close()
    print(json.dumps([person.model_dump(mode="json") for person in people], indent=2))
    return 0


def _enroll(args) -> int:
    factory, service = _stack(load_model=True)
    db = factory()
    try:
        person = service.enroll(db, _read(args.image), args.name, external_id=args.external_id, notes=args.notes)
    finally:
        db.close()
    print(person.model_dump_json(indent=2))
    return 0


def _identify(path: str) -> int:
    factory, service = _stack(load_model=True)
    db = factory()
    try:
        decision = service.identify(db, _read(path))
    finally:
        db.close()
    print(decision.model_dump_json(indent=2))
    return 0


def _verify(path: str, person_id: str) -> int:
    factory, service = _stack(load_model=True)
    db = factory()
    try:
        decision = service.verify(db, _read(path), person_id)
    finally:
        db.close()
    print(decision.model_dump_json(indent=2))
    return 0


def _stack(load_model: bool):
    _engine, factory, service, _analyzer = build_runtime(get_settings(), load_model=load_model)
    return factory, service


def _read(path: str) -> bytes:
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageDecodeError(f"Image not found: {path}")
    return file_path.read_bytes()


if __name__ == "__main__":
    raise SystemExit(main())
