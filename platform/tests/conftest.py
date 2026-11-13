import importlib.util
import socket
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).parent))
APP = Path(__file__).resolve().parents[1] / "app"
spec = importlib.util.spec_from_file_location(
    "annotation_app",
    APP / "__init__.py",
    submodule_search_locations=[str(APP)],
)
module = importlib.util.module_from_spec(spec)
sys.modules["annotation_app"] = module
spec.loader.exec_module(module)

from annotation_app.bootstrap import load_worker
from annotation_app.db import Base
from annotation_app.main import create_app
from annotation_app.settings import Settings

load_worker()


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
def data_root(tmp_data):
    return tmp_data


@pytest.fixture
def session(tmp_data, monkeypatch):
    if not _postgres_up():
        pytest.skip("先运行 docker compose -f platform/docker-compose.yml up -d")
    monkeypatch.setenv("DATA_ROOT", str(tmp_data))
    engine = create_engine(Settings().database_url)
    connection = engine.connect()
    transaction = connection.begin()
    db = Session(bind=connection, join_transaction_mode="create_savepoint")
    Base.metadata.create_all(connection)
    try:
        yield db
    finally:
        db.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


@pytest.fixture
def client(session, tmp_data):
    settings = Settings(data_root=tmp_data)
    app = create_app(settings)

    def override_session():
        yield session

    app.dependency_overrides[app.state.get_session] = override_session
    with TestClient(app) as test_client:
        yield test_client
