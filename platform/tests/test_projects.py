import socket

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from annotation_app.db import Base
from annotation_app.main import create_app
from annotation_app.settings import Settings


def _postgres_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture
def client():
    if not _postgres_up():
        pytest.skip("先运行 docker compose -f platform/docker-compose.yml up -d")
    settings = Settings()
    engine = create_engine(settings.database_url)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    Base.metadata.create_all(connection)
    app = create_app(settings)

    def override_session():
        yield session

    app.dependency_overrides[app.state.get_session] = override_session
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


def test_create_and_get_project(client):
    created = client.post("/api/projects", json={"name": "肝脏", "description": "CT", "label_name": "病灶"})
    assert created.status_code == 201
    body = created.json()
    assert body["label_name"] == "病灶"
    assert client.get(f"/api/projects/{body['id']}").json()["name"] == "肝脏"
    assert client.post("/api/projects", json={"name": "", "description": "CT", "label_name": "病灶"}).status_code == 422
