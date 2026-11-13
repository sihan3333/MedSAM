import io
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..deps import get_session
from ..models import Project, Task
from ..schemas import ProjectCreate, ProjectOut, TaskOut

ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg"}

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.post("", status_code=201, response_model=ProjectOut)
def create_project(body: ProjectCreate, session: Session = Depends(get_session)) -> Project:
    project = Project(name=body.name, description=body.description, label_name=body.label_name)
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


def _task_out(task: Task) -> TaskOut:
    return TaskOut(
        id=task.id,
        status=task.status,
        filename=task.filename,
        width=task.width,
        height=task.height,
        image_url=f"/api/files/{task.relative_path}",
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
    return [_task_out(task) for task in created]


@router.get("/{project_id}/tasks", response_model=list[TaskOut])
def list_tasks(project_id: uuid.UUID, session: Session = Depends(get_session)) -> list[TaskOut]:
    if session.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    tasks = session.scalars(
        select(Task).where(Task.project_id == project_id).order_by(Task.created_at.asc(), Task.id.asc())
    )
    return [_task_out(task) for task in tasks]


task_router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@task_router.get("/{task_id}", response_model=TaskOut)
def get_task(task_id: uuid.UUID, session: Session = Depends(get_session)) -> TaskOut:
    task = session.get(Task, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return _task_out(task)
