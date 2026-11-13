import importlib.util
import socket
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

APP = Path(__file__).resolve().parents[1] / "app"
spec = importlib.util.spec_from_file_location(
    "annotation_app",
    APP / "__init__.py",
    submodule_search_locations=[str(APP)],
)
module = importlib.util.module_from_spec(spec)
sys.modules["annotation_app"] = module
spec.loader.exec_module(module)

from annotation_app.db import Base
from annotation_app.main import create_app
from annotation_app.settings import Settings


def pytest_configure(config):
    config.addinivalue_line("markers", "real_infer: calls the real MedSAM checkpoint")


def _postgres_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture
def tmp_data(tmp_path):
    return tmp_path


@pytest.fixture
def client(tmp_data):
    if not _postgres_up():
        pytest.skip("先运行 docker compose -f platform/docker-compose.yml up -d")
    settings = Settings(data_root=tmp_data)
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
