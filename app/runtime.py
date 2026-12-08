from app.config import Settings
from app.db import build_engine, build_session_factory, init_db
from app.engine.liveness import make_liveness
from app.services.recognition import FaceService


def build_runtime(settings: Settings, analyzer=None, liveness=None, load_model: bool | None = None):
    """Create the database and the recognition service.

    The InsightFace model loads only when a caller asks for it and does not
    pass an analyzer. Tests inject a fake analyzer and never download weights.
    """
    if load_model is None:
        load_model = bool(settings.load_model_on_startup and analyzer is None)
    engine = build_engine(settings.database_url)
    init_db(engine)
    factory = build_session_factory(engine)
    if analyzer is None and load_model:
        from app.engine.insight import InsightFaceAnalyzer

        analyzer = InsightFaceAnalyzer(settings)
    mode, default_liveness = make_liveness(settings)
    service = FaceService(settings, analyzer, default_liveness if liveness is None else liveness, mode)
    return engine, factory, service, analyzer
