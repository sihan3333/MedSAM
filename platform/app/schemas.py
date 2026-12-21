import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    label_name: str = Field(min_length=1)
    judge_threshold: float | None = Field(default=None, ge=0, le=1)


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str
    label_name: str
    judge_threshold: float | None = None
    created_at: datetime


class AnnotationOut(BaseModel):
    id: uuid.UUID
    action: str
    dice_vs_prediction: float | None
    annotator_name: str
    mask_url: str


class TaskOut(BaseModel):
    id: uuid.UUID
    status: str
    filename: str
    width: int
    height: int
    image_url: str
    latest_prediction: dict | None = None
    latest_annotation: AnnotationOut | None = None


class TaskListItem(TaskOut):
    """A task as the project list shows it. Only the list carries the judge's score;
    the single-task view used by the annotation page does not, so the annotator never sees it."""

    judge_score: float | None = None
    judge_flag: bool | None = None


class AnnotationRequest(BaseModel):
    action: str
    mask_png_base64: str | None = None
    annotator_name: str = "annotator"
    opened_at: datetime | None = None


class BoxRequest(BaseModel):
    box: list[int] = Field(min_length=4, max_length=4)
