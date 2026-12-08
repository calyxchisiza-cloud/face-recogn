import pytest
from fastapi.testclient import TestClient

from tests.helpers import make_app


@pytest.fixture
def client():
    application = make_app()
    with TestClient(application) as test_client:
        yield test_client
