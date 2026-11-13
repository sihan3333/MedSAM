import socket

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from annotation_app.db import Base
from annotation_app.models import Project, Task
from annotation_app.settings import Settings


def _postgres_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 5432), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture
def db():
    if not _postgres_up():
        pytest.skip("先运行 docker compose -f platform/docker-compose.yml up -d")
    engine = create_engine(Settings().database_url)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    Base.metadata.create_all(connection)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


def test_tables_match_spec(db):
    names = set(inspect(db.bind).get_table_names())
    assert names >= {"projects", "tasks", "jobs", "predictions", "annotations", "exports"}
    project = Project(name="肝脏", description="CT", label_name="病灶")
    db.add(project)
    db.flush()
    task = Task(project_id=project.id, filename="a.png", relative_path="p/a.png", width=4, height=4, status="pending")
    db.add(task)
    db.commit()
    assert task.id is not None
    assert task.created_at.tzinfo is not None
