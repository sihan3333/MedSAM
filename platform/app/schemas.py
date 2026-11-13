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


class TaskOut(BaseModel):
    id: uuid.UUID
    status: str
    filename: str
    width: int
    height: int
    image_url: str
    latest_prediction: None = None
    latest_annotation: None = None
