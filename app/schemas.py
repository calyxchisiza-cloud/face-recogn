from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PersonBrief(BaseModel):
    id: str
    full_name: str
    external_id: str | None = None
    status: str
    details: dict = Field(default_factory=dict)


class PersonOut(BaseModel):
    id: str
    full_name: str
    external_id: str | None = None
    status: str
    notes: str | None = None
    details: dict = Field(default_factory=dict)
    sample_count: int
    created_at: datetime


class Decision(BaseModel):
    """One identification answer. Grant access only when access == 'granted'."""

    match_found: bool
    access: Literal["granted", "denied"]
    reason: str
    registration_status: str
    message: str
    score: float | None = None
    threshold: float
    person: PersonBrief | None = None
    quality: dict | None = None
    liveness: dict
    face_count: int = 0
    gallery_size: int = 0
    embedding_count: int = 0
    stopped_at: str
    stages_completed: list[str]


class StatusBody(BaseModel):
    status: Literal["active", "suspended"]


class ImageBody(BaseModel):
    image_base64: str


class EnrollBody(BaseModel):
    image_base64: str
    full_name: str
    external_id: str | None = None
    notes: str | None = None
    details: dict | None = None


class VerifyBody(BaseModel):
    image_base64: str
    person_id: str


class LogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    operation: str
    access: str
    reason: str
    person_id: str | None = None
    score: float | None = None
    message: str
    details: dict = Field(default_factory=dict)
