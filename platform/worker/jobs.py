import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from redis import Redis
from rq import Queue
from sqlalchemy import select
from sqlalchemy.orm import Session

from annotation_app.db import make_engine, make_session_factory
from annotation_app.models import Annotation, Export, Job, Prediction, PredictionJudgement, Project, Task
from annotation_app.settings import Settings


@dataclass
class InferResponse:
    width: int
    height: int
    latency_ms: int
    stability: float | None = None


JUDGE_NAME = "b0-stability"
JUDGE_VERSION = "sam-stability-offset1"


class InferClient:
    def infer(self, image_relative_path: str, box: list[int], output_relative_path: str) -> InferResponse:
        raise NotImplementedError


class HttpInferClient(InferClient):
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def infer(self, image_relative_path: str, box: list[int], output_relative_path: str) -> InferResponse:
        import httpx

        response = httpx.post(
            f"{self.base_url}/v1/infer",
            json={"image_relative_path": image_relative_path, "box": box, "output_relative_path": output_relative_path},
            timeout=600,
        )
        response.raise_for_status()
        body = response.json()
        return InferResponse(body["width"], body["height"], body["latency_ms"], body.get("stability"))


def enqueue_job(connection: Redis, job_id: uuid.UUID) -> None:
    Queue("medsam", connection=connection).enqueue(run_queued_job, str(job_id), job_id=str(job_id))


def run_queued_job(job_id: str) -> None:
    settings = Settings()
    session = make_session_factory(make_engine(settings.database_url))()
    try:
        process_job(session, uuid.UUID(job_id), HttpInferClient(settings.infer_url))
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def process_job(session: Session, job_id: uuid.UUID, client: InferClient) -> None:
    job = session.get(Job, job_id)
    if job is None:
        raise LookupError(str(job_id))
    job.status = "running"
    job.started_at = datetime.now(timezone.utc)
    session.flush()
    try:
        if job.type == "export":
            _export(session, job)
        elif job.type == "infer":
            _infer(session, job, client)
        else:
            raise RuntimeError(f"unsupported job type: {job.type}")
    except Exception as exc:
        job.status = "failed"
        job.error = f"{type(exc).__name__}: {exc}"
        job.finished_at = datetime.now(timezone.utc)
        if job.task_id is not None:
            task = session.get(Task, job.task_id)
            if task is not None:
                has_prediction = session.scalar(select(Prediction.id).where(Prediction.task_id == task.id).limit(1))
                task.status = "predicted" if has_prediction else "pending"
        session.flush()
        return
    job.status = "succeeded"
    job.finished_at = datetime.now(timezone.utc)
    session.flush()


def _infer(session: Session, job: Job, client: InferClient) -> None:
    settings = Settings()
    payload = job.payload or {}
    response = client.infer(payload["image_relative_path"], payload["box"], payload["output_relative_path"])
    prediction = Prediction(
        task_id=job.task_id,
        job_id=job.id,
        x0=payload["box"][0],
        y0=payload["box"][1],
        x1=payload["box"][2],
        y1=payload["box"][3],
        mask_relative_path=payload["output_relative_path"],
        model_version=f"{Path(settings.medsam_checkpoint).name}:medsam-vit-b",
        latency_ms=response.latency_ms,
        # set here, not by the database, so two predictions in one transaction still order correctly
        created_at=datetime.now(timezone.utc),
    )
    session.add(prediction)
    session.flush()
    task = session.get(Task, job.task_id)
    if response.stability is not None:
        threshold = session.get(Project, task.project_id).judge_threshold
        session.add(PredictionJudgement(
            prediction_id=prediction.id,
            judge_name=JUDGE_NAME,
            judge_version=JUDGE_VERSION,
            score=response.stability,
            auto_accept_suggested=None if threshold is None else response.stability >= threshold,
            created_at=datetime.now(timezone.utc),
        ))
    task.status = "predicted"
    job.result = {
        "prediction_id": str(prediction.id),
        "mask_url": f"/api/files/{prediction.mask_relative_path}",
        "latency_ms": response.latency_ms,
    }


def _export(session: Session, job: Job) -> None:
    settings = Settings()
    root = Path(settings.data_root)
    export_root = Path(f"projects/{job.project_id}/exports/{job.id}")
    tasks = session.scalars(select(Task).where(Task.project_id == job.project_id, Task.status == "accepted"))
    count = 0
    lines: list[str] = []
    import json

    for task in tasks:
        annotation = session.scalars(
            select(Annotation).where(Annotation.task_id == task.id).order_by(Annotation.created_at.desc())
        ).first()
        prediction = session.scalars(
            select(Prediction).where(Prediction.task_id == task.id).order_by(Prediction.created_at.desc())
        ).first()
        if annotation is None:
            continue
        destination = root / export_root
        for folder in ("images", "masks", "predictions"):
            (destination / folder).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / task.relative_path, destination / "images" / Path(task.relative_path).name)
        shutil.copyfile(root / annotation.mask_relative_path, destination / "masks" / Path(annotation.mask_relative_path).name)
        if prediction is not None:
            shutil.copyfile(
                root / prediction.mask_relative_path,
                destination / "predictions" / Path(prediction.mask_relative_path).name,
            )
        record = {
            "task_id": str(task.id),
            "filename": task.filename,
            "box": None if prediction is None else [prediction.x0, prediction.y0, prediction.x1, prediction.y1],
            "action": annotation.action,
            "dice": annotation.dice_vs_prediction,
            "model_version": None if prediction is None else prediction.model_version,
        }
        lines.append(json.dumps(record, ensure_ascii=False))
        count += 1
    manifest = root / export_root / "manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    exported = Export(project_id=job.project_id, job_id=job.id, relative_path=export_root.as_posix(), task_count=count)
    session.add(exported)
    session.flush()
    job.result = {"export_id": str(exported.id), "relative_path": exported.relative_path, "task_count": count}


def ensure_project_exists(session: Session, project_id: uuid.UUID) -> Project:
    project = session.get(Project, project_id)
    if project is None:
        raise LookupError(str(project_id))
    return project
