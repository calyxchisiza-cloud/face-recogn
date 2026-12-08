from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_analyzer import FakeAnalyzer
from tests.images import make_image


def make_app(liveness=None, **overrides):
    params = dict(
        database_url="sqlite://",
        load_model_on_startup=False,
        liveness_mode="off",
        api_key="",
        face_threshold=0.42,
        face_margin=0.08,
    )
    params.update(overrides)
    settings = Settings(**params)
    return create_app(settings=settings, analyzer=FakeAnalyzer(), liveness=liveness)


def client_for(**kwargs) -> TestClient:
    return TestClient(make_app(**kwargs))


def face_files(identity: int, **image_kwargs):
    return {"image": ("face.png", make_image(identity, **image_kwargs), "image/png")}


def enroll(client: TestClient, identity: int, name: str, external_id: str | None = None):
    data = {"full_name": name}
    if external_id is not None:
        data["external_id"] = external_id
    response = client.post("/v1/enroll", data=data, files=face_files(identity))
    assert response.status_code == 201, response.text
    return response.json()
