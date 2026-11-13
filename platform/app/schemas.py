import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    label_name: str = Field(min_length=1)


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str
    label_name: str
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


class AnnotationRequest(BaseModel):
    action: str
    mask_png_base64: str | None = None
    annotator_name: str = "annotator"


class BoxRequest(BaseModel):
    box: list[int] = Field(min_length=4, max_length=4)
