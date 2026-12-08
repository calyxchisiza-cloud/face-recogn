import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import register
from app.config import Settings, get_settings
from app.errors import EnrollmentError, ImageDecodeError, ModelNotReady
from app.runtime import build_runtime

logger = logging.getLogger("face_engine")


def create_app(settings: Settings | None = None, analyzer=None, liveness=None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    application = FastAPI(
        title="Face Recognition Engine",
        version=__version__,
        description=(
            "Register people, embed a face with ArcFace, and identify later images "
            "by cosine similarity. Access is granted only when the match clears the threshold."
        ),
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    _engine, factory, service, analyzer = build_runtime(settings, analyzer=analyzer, liveness=liveness)
    application.state.settings = settings
    application.state.session_factory = factory
    application.state.service = service
    application.state.analyzer = analyzer
    register(application)
    _install_handlers(application)
    if settings.load_model_on_startup and not settings.api_key:
        logger.warning("API_KEY is empty. Set one before exposing this service on a network.")
    logger.info(
        "Face engine ready. threshold=%.2f margin=%.2f liveness=%s",
        settings.face_threshold,
        settings.face_margin,
        service.pipeline.liveness_mode,
    )
    return application


def _install_handlers(application: FastAPI) -> None:
    @application.exception_handler(EnrollmentError)
    async def handle_enrollment(_request, exc: EnrollmentError):
        body = {"reason": exc.reason, "message": exc.message}
        body.update(exc.extra)
        return JSONResponse(status_code=exc.status_code, content=body)

    @application.exception_handler(ImageDecodeError)
    async def handle_image(_request, exc: ImageDecodeError):
        return JSONResponse(status_code=400, content={"reason": "invalid_image", "message": exc.message})

    @application.exception_handler(ModelNotReady)
    async def handle_model(_request, exc: ModelNotReady):
        return JSONResponse(status_code=503, content={"reason": "model_not_ready", "message": exc.message})


if os.environ.get("VERCEL"):
    # Importing this module on Vercel must expose a real FastAPI instance named app.
    app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run("app.main:app", host="0.0.0.0", port=_settings.port)


def __getattr__(name: str):
    if name == "app":
        global _app
        try:
            return _app
        except NameError:
            _app = create_app()
            return _app
    raise AttributeError(name)
