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


def test_prediction_keeps_every_judgement_and_new_columns_are_nullable(db):
    from annotation_app.models import Annotation, Job, Prediction, PredictionJudgement

    project = Project(name="息肉", description="内镜", label_name="息肉")
    db.add(project)
    db.flush()
    assert project.judge_threshold is None
    task = Task(project_id=project.id, filename="a.png", relative_path="p/a.png", width=4, height=4, status="pending")
    db.add(task)
    db.flush()
    job = Job(type="infer", status="succeeded", task_id=task.id, project_id=project.id)
    db.add(job)
    db.flush()
    prediction = Prediction(task_id=task.id, job_id=job.id, x0=0, y0=0, x1=2, y1=2,
                            mask_relative_path="m.png", model_version="v", latency_ms=1)
    db.add(prediction)
    db.flush()
    for score in (0.9, 0.7):
        db.add(PredictionJudgement(prediction_id=prediction.id, judge_name="b0-stability",
                                   judge_version="sam-stability-offset1", score=score))
    annotation = Annotation(task_id=task.id, prediction_id=prediction.id, mask_relative_path="m.png", action="accept")
    db.add(annotation)
    db.commit()
    assert db.query(PredictionJudgement).filter_by(prediction_id=prediction.id).count() == 2
    assert annotation.opened_at is None
