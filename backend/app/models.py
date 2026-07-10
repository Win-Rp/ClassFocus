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
    # How long an attention signal must persist before it becomes an alert.
    # This is intentionally much longer than a blink, a quick glance, or picking
    # something up from the desk.
    focus_low_duration_seconds: int = 20
    # Body is still visible but face is hidden/turned away. This is reported as
    # "unobservable" first, then escalated only after the grace period.
    face_missing_grace_seconds: int = 20
    # Unknown people are tracked for several frames/seconds before they are
    # considered truly unauthorized.
    unauthorized_confirm_seconds: int = 5
    unauthorized_min_hits: int = 4
    # Optional class schedule. When enabled, focus/leave/absence rules run only
    # inside this daily time window; unauthorized-person detection still runs.
    class_schedule_enabled: bool = False
    class_start_time: str = "08:00"
    class_end_time: str = "18:00"
    alert_popup_enabled: bool = True
    updated_at: datetime = Field(default_factory=utc_now)


class SystemSettingUpdate(SQLModel):
    camera_source: Optional[str] = None
    camera_type: Optional[str] = None
    focus_threshold: Optional[float] = None
    leave_duration_seconds: Optional[int] = None
    absence_duration_seconds: Optional[int] = None
    focus_low_duration_seconds: Optional[int] = None
    face_missing_grace_seconds: Optional[int] = None
    unauthorized_confirm_seconds: Optional[int] = None
    unauthorized_min_hits: Optional[int] = None
    class_schedule_enabled: Optional[bool] = None
    class_start_time: Optional[str] = None
    class_end_time: Optional[str] = None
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
