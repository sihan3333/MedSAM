import io
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..deps import get_session
from ..models import Annotation, Prediction, PredictionJudgement, Project, Task
from ..schemas import AnnotationOut, ProjectCreate, ProjectOut, TaskListItem, TaskOut

ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg"}

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.post("", status_code=201, response_model=ProjectOut)
def create_project(body: ProjectCreate, session: Session = Depends(get_session)) -> Project:
    project = Project(
        name=body.name,
        description=body.description,
        label_name=body.label_name,
        judge_threshold=body.judge_threshold,
    )
    session.add(project)
    session.flush()
    session.refresh(project)
    return project


@router.get("", response_model=list[ProjectOut])
def list_projects(session: Session = Depends(get_session)) -> list[Project]:
    return list(session.scalars(select(Project).order_by(Project.created_at.asc())))


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: uuid.UUID, session: Session = Depends(get_session)) -> Project:
    project = session.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    return project


def _task_out(task: Task, session: Session) -> TaskOut:
    prediction = session.scalars(
        select(Prediction).where(Prediction.task_id == task.id).order_by(Prediction.created_at.desc())
    ).first()
    annotation = session.scalars(
        select(Annotation).where(Annotation.task_id == task.id).order_by(Annotation.created_at.desc())
    ).first()
    return TaskOut(
        id=task.id,
        status=task.status,
        filename=task.filename,
        width=task.width,
        height=task.height,
        image_url=f"/api/files/{task.relative_path}",
        latest_prediction=None
        if prediction is None
        else {
            "id": str(prediction.id),
            "box": [prediction.x0, prediction.y0, prediction.x1, prediction.y1],
            "mask_url": f"/api/files/{prediction.mask_relative_path}",
            "model_version": prediction.model_version,
            "latency_ms": prediction.latency_ms,
        },
        latest_annotation=None
        if annotation is None
        else AnnotationOut(
            id=annotation.id,
            action=annotation.action,
            dice_vs_prediction=annotation.dice_vs_prediction,
            annotator_name=annotation.annotator_name,
            mask_url=f"/api/files/{annotation.mask_relative_path}",
        ),
    )


def _read_image(upload: UploadFile) -> tuple[str, bytes, int, int]:
    filename = upload.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="unsupported image")
    data = upload.file.read()
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=415, detail="unreadable image") from exc
    return suffix, data, width, height


@router.post("/{project_id}/images", status_code=201)
def upload_images(
    project_id: uuid.UUID,
    request: Request,
    files: list[UploadFile],
    session: Session = Depends(get_session),
) -> list[TaskOut]:
    project = session.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    prepared = [(upload.filename or "", *_read_image(upload)) for upload in files]
    data_root = Path(request.app.state.settings.data_root)
    created: list[Task] = []
    started = datetime.now(timezone.utc)
    for index, (filename, suffix, data, width, height) in enumerate(prepared):
        task = Task(
            project_id=project.id,
            filename=filename,
            relative_path="pending",
            width=width,
            height=height,
            status="pending",
            created_at=started + timedelta(microseconds=index),
        )
        session.add(task)
        session.flush()
        relative_path = f"projects/{project.id}/images/{task.id}{suffix}"
        destination = data_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        task.relative_path = relative_path
        created.append(task)
    session.flush()
    return [_task_out(task, session) for task in created]


JUDGE_NAME = "b0-stability"


def _latest_judgement(task: Task, session: Session) -> PredictionJudgement | None:
    prediction = session.scalars(
        select(Prediction).where(Prediction.task_id == task.id).order_by(Prediction.created_at.desc())
    ).first()
    if prediction is None:
        return None
    return session.scalars(
        select(PredictionJudgement)
        .where(PredictionJudgement.prediction_id == prediction.id, PredictionJudgement.judge_name == JUDGE_NAME)
        .order_by(PredictionJudgement.created_at.desc())
    ).first()


@router.get("/{project_id}/tasks", response_model=list[TaskListItem])
def list_tasks(
    project_id: uuid.UUID,
    sort: str | None = Query(default=None, pattern="^judge$"),
    session: Session = Depends(get_session),
) -> list[TaskListItem]:
    project = session.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    tasks = session.scalars(
        select(Task).where(Task.project_id == project_id).order_by(Task.created_at.asc(), Task.id.asc())
    )
    items = []
    for task in tasks:
        judgement = _latest_judgement(task, session)
        score = None if judgement is None else judgement.score
        flag = None if score is None or project.judge_threshold is None else score < project.judge_threshold
        items.append(TaskListItem(**_task_out(task, session).model_dump(), judge_score=score, judge_flag=flag))
    if sort == "judge":
        # riskiest first; tasks without a score go last, in upload order
        items.sort(key=lambda item: (item.judge_score is None, item.judge_score or 0.0))
    return items


@router.post("/{project_id}/exports", status_code=202)
def create_export(project_id: uuid.UUID, request: Request, session: Session = Depends(get_session)) -> dict[str, str]:
    from ..bootstrap import load_worker
    from ..models import Job
    from redis import Redis

    if session.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    job = Job(type="export", status="queued", project_id=project_id, payload={})
    session.add(job)
    session.flush()
    load_worker().enqueue_job(Redis.from_url(request.app.state.settings.redis_url), job.id)
    return {"job_id": str(job.id)}
