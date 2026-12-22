import base64
import io
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from PIL import Image
from redis import Redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..bootstrap import load_worker
from ..deps import get_session
from ..dice import dice
from ..models import Annotation, Job, Prediction, Task
from ..routers.projects import _task_out
from ..schemas import AnnotationRequest, BoxRequest, TaskOut

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.get("/{task_id}", response_model=TaskOut)
def get_task(task_id: uuid.UUID, session: Session = Depends(get_session)) -> TaskOut:
    task = session.get(Task, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return _task_out(task, session)


@router.post("/{task_id}/infer", status_code=202)
def infer_task(
    task_id: uuid.UUID,
    body: BoxRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, str]:
    task = session.get(Task, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    x0, y0, x1, y1 = body.box
    if not (0 <= x0 < x1 <= task.width and 0 <= y0 < y1 <= task.height):
        raise HTTPException(status_code=422, detail="box is outside the image")
    job = Job(type="infer", status="queued", task_id=task.id, project_id=task.project_id, payload={})
    session.add(job)
    session.flush()
    job.payload = {
        "image_relative_path": task.relative_path,
        "box": list(body.box),
        "output_relative_path": f"projects/{task.project_id}/predictions/{job.id}.png",
    }
    task.status = "predicting"
    session.flush()
    load_worker().enqueue_job(Redis.from_url(request.app.state.settings.redis_url), job.id)
    return {"job_id": str(job.id)}


@router.post("/{task_id}/annotations", status_code=201)
def save_annotation(
    task_id: uuid.UUID,
    body: AnnotationRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, float | str | None]:
    task = session.get(Task, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    prediction = session.scalars(
        select(Prediction).where(Prediction.task_id == task.id).order_by(Prediction.created_at.desc())
    ).first()
    if body.action == "accept" and prediction is None:
        raise HTTPException(status_code=409, detail="no prediction to accept")
    now = datetime.now(timezone.utc)
    opened_at = body.opened_at
    if opened_at is not None:
        if opened_at.tzinfo is None:
            opened_at = opened_at.replace(tzinfo=timezone.utc)
        # a few seconds of clock skew between browser and server is tolerated
        if opened_at > now + timedelta(seconds=5):
            raise HTTPException(status_code=422, detail="opened_at is in the future")
    annotation = Annotation(
        task_id=task.id,
        prediction_id=None if prediction is None else prediction.id,
        mask_relative_path="pending",
        action=body.action,
        annotator_name=body.annotator_name or "annotator",
        opened_at=opened_at,
        created_at=now,
    )
    session.add(annotation)
    session.flush()
    relative = f"projects/{task.project_id}/annotations/{annotation.id}.png"
    destination = request.app.state.settings.data_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if body.action == "accept":
        source = request.app.state.settings.data_root / prediction.mask_relative_path
        destination.write_bytes(source.read_bytes())
    elif body.action == "edit":
        if not body.mask_png_base64:
            raise HTTPException(status_code=422, detail="mask is required")
        image = Image.open(io.BytesIO(base64.b64decode(body.mask_png_base64)))
        if image.size != (task.width, task.height):
            raise HTTPException(status_code=422, detail="mask size does not match the image")
        image.convert("L").save(destination)
    else:
        raise HTTPException(status_code=422, detail="unknown annotation action")
    annotation.mask_relative_path = relative
    if prediction is None:
        annotation.dice_vs_prediction = None
    else:
        predicted = Image.open(request.app.state.settings.data_root / prediction.mask_relative_path)
        annotation.dice_vs_prediction = dice(predicted, Image.open(destination))
    task.status = "accepted"
    session.flush()
    return {"id": str(annotation.id), "action": annotation.action, "dice_vs_prediction": annotation.dice_vs_prediction}
