from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PersonBase(SQLModel):
    name: str
    code: str
    role: str
    enabled: bool = True
    avatar_path: Optional[str] = None
    seat_zone: Optional[str] = None  # JSON polygon array, e.g. "[[200,300],[400,300],[400,600],[200,600]]"


class Person(PersonBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class PersonUpdate(SQLModel):
    name: Optional[str] = None
    code: Optional[str] = None
    role: Optional[str] = None
    enabled: Optional[bool] = None
    avatar_path: Optional[str] = None
    seat_zone: Optional[str] = None


class SystemSetting(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    camera_source: str = ""
    camera_type: str = "stream"
    focus_threshold: float = 60
    leave_duration_seconds: int = 10
    absence_duration_seconds: int = 15
    alert_popup_enabled: bool = True
    updated_at: datetime = Field(default_factory=utc_now)


class SystemSettingUpdate(SQLModel):
    camera_source: Optional[str] = None
    camera_type: Optional[str] = None
    focus_threshold: Optional[float] = None
    leave_duration_seconds: Optional[int] = None
    absence_duration_seconds: Optional[int] = None
    alert_popup_enabled: Optional[bool] = None


class AlertRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    type: str
    level: str
    title: str
    detail: str
    target_name: Optional[str] = None
    screenshot_path: Optional[str] = None
    processed: bool = False
    happened_at: datetime = Field(default_factory=utc_now)
    created_at: datetime = Field(default_factory=utc_now)


class CameraTestRequest(SQLModel):
    source: str
