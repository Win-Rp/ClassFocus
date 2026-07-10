from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
import time

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect
from sqlmodel import Session, select

from .analysis_engine import AnalysisEngine, test_camera_connection
from .database import AVATAR_DIR, STORAGE_DIR, get_session, get_settings, init_db
from .models import AlertRecord, CameraTestRequest, Person, PersonUpdate
from .vision import capture_snapshot, runtime_acceleration_status


analysis_engine = AnalysisEngine()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    analysis_engine.start()
    yield
    analysis_engine.stop()


app = FastAPI(title="ClassFocus API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/storage", StaticFiles(directory=STORAGE_DIR), name="storage")


def person_to_dict(person: Person) -> dict:
    return {
        "id": person.id,
        "name": person.name,
        "code": person.code,
        "role": person.role,
        "enabled": person.enabled,
        "avatarPath": person.avatar_path,
        "seatZone": person.seat_zone,
        "createdAt": person.created_at,
        "updatedAt": person.updated_at,
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "analysisRunning": analysis_engine.is_running(),
        "acceleration": runtime_acceleration_status(),
    }


@app.get("/api/dashboard/status")
def dashboard_status(session: Session = Depends(get_session)):
    state = analysis_engine.get_state()
    settings = get_settings(session)
    people = session.exec(select(Person)).all()
    alerts = session.exec(select(AlertRecord).order_by(AlertRecord.happened_at.desc())).all()
    return {
        "engine": state,
        "settings": settings.model_dump(),
        "peopleCount": len(people),
        "pendingAlerts": len([item for item in alerts if not item.processed]),
    }


@app.get("/api/people")
def list_people(session: Session = Depends(get_session)):
    people = session.exec(select(Person).order_by(Person.created_at.desc())).all()
    return [person_to_dict(person) for person in people]


@app.post("/api/people")
async def create_person(
    name: str = Form(...),
    code: str = Form(...),
    role: str = Form(...),
    enabled: bool = Form(True),
    avatar: UploadFile | None = File(default=None),
    session: Session = Depends(get_session),
):
    exists = session.exec(select(Person).where(Person.code == code)).first()
    if exists:
        raise HTTPException(status_code=400, detail="人员编号已存在")

    avatar_path = None
    if avatar and avatar.filename:
        avatar_path = await save_upload(avatar, AVATAR_DIR)

    person = Person(name=name, code=code, role=role, enabled=enabled, avatar_path=avatar_path)
    session.add(person)
    session.commit()
    session.refresh(person)
    return person_to_dict(person)


@app.put("/api/people/{person_id}")
async def update_person(
    person_id: int,
    name: str = Form(...),
    code: str = Form(...),
    role: str = Form(...),
    enabled: bool = Form(True),
    avatar: UploadFile | None = File(default=None),
    session: Session = Depends(get_session),
):
    person = session.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="人员不存在")

    duplicate = session.exec(select(Person).where(Person.code == code, Person.id != person_id)).first()
    if duplicate:
        raise HTTPException(status_code=400, detail="人员编号已存在")

    person.name = name
    person.code = code
    person.role = role
    person.enabled = enabled
    person.updated_at = datetime.now(timezone.utc)
    if avatar and avatar.filename:
        person.avatar_path = await save_upload(avatar, AVATAR_DIR)
    session.add(person)
    session.commit()
    session.refresh(person)
    return person_to_dict(person)


@app.delete("/api/people/{person_id}")
def delete_person(person_id: int, session: Session = Depends(get_session)):
    person = session.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="人员不存在")
    session.delete(person)
    session.commit()
    return {"ok": True}


@app.put("/api/people/{person_id}/seat-zone")
def update_seat_zone(person_id: int, payload: dict, session: Session = Depends(get_session)):
    """更新人员的座位区域多边形（JSON 数组 [[x1,y1],[x2,y2],...]）"""
    person = session.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="人员不存在")
    import json
    zone = payload.get("seatZone")
    if zone is not None:
        person.seat_zone = json.dumps(zone) if isinstance(zone, list) else str(zone)
    else:
        person.seat_zone = None
    person.updated_at = datetime.now(timezone.utc)
    session.add(person)
    session.commit()
    session.refresh(person)
    return person_to_dict(person)


@app.get("/api/settings")
def read_settings(session: Session = Depends(get_session)):
    setting = get_settings(session)
    return setting.model_dump()


@app.put("/api/settings")
def update_settings(payload: dict, session: Session = Depends(get_session)):
    numeric_ranges = {
        "focus_threshold": (0, 100),
        "leave_duration_seconds": (1, 3600),
        "absence_duration_seconds": (1, 3600),
        "focus_low_duration_seconds": (8, 300),
        "face_missing_grace_seconds": (3, 120),
        "unauthorized_confirm_seconds": (2, 120),
        "unauthorized_min_hits": (2, 120),
    }
    integer_fields = {
        "leave_duration_seconds",
        "absence_duration_seconds",
        "focus_low_duration_seconds",
        "face_missing_grace_seconds",
        "unauthorized_confirm_seconds",
        "unauthorized_min_hits",
    }
    for key, (minimum, maximum) in numeric_ranges.items():
        if key not in payload:
            continue
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise HTTPException(status_code=422, detail=f"{key} 必须是数字")
        if key in integer_fields and not isinstance(value, int):
            raise HTTPException(status_code=422, detail=f"{key} 必须是整数")
        if value < minimum or value > maximum:
            raise HTTPException(status_code=422, detail=f"{key} 必须在 {minimum} 到 {maximum} 之间")

    for key in ("class_start_time", "class_end_time"):
        if key in payload:
            value = payload[key]
            if not isinstance(value, str) or re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value) is None:
                raise HTTPException(status_code=422, detail=f"{key} 必须使用 HH:MM 格式")

    for key in ("class_schedule_enabled", "alert_popup_enabled"):
        if key in payload and not isinstance(payload[key], bool):
            raise HTTPException(status_code=422, detail=f"{key} 必须是布尔值")

    setting = get_settings(session)
    for key in (
        "camera_source",
        "camera_type",
        "focus_threshold",
        "leave_duration_seconds",
        "absence_duration_seconds",
        "focus_low_duration_seconds",
        "face_missing_grace_seconds",
        "unauthorized_confirm_seconds",
        "unauthorized_min_hits",
        "class_schedule_enabled",
        "class_start_time",
        "class_end_time",
        "alert_popup_enabled",
    ):
        if key in payload:
            setattr(setting, key, payload[key])
    setting.updated_at = datetime.now(timezone.utc)
    session.add(setting)
    session.commit()
    session.refresh(setting)
    return setting.model_dump()


@app.post("/api/camera/test")
def camera_test(payload: CameraTestRequest):
    ok = test_camera_connection(payload.source)
    return {"ok": ok}



@app.post("/api/camera/snapshot")
def camera_snapshot(payload: CameraTestRequest):
    image_bytes = capture_snapshot(payload.source)
    if image_bytes is None:
        raise HTTPException(status_code=400, detail="无法从摄像头获取画面")
    return Response(content=image_bytes, media_type="image/jpeg")


@app.post("/api/analysis/start")
def start_analysis():
    analysis_engine.start()
    return {"running": True}


@app.post("/api/analysis/stop")
def stop_analysis():
    analysis_engine.stop()
    return {"running": False}


@app.get("/api/alerts")
def list_alerts(session: Session = Depends(get_session)):
    alerts = session.exec(select(AlertRecord).order_by(AlertRecord.happened_at.desc())).all()
    return [alert.model_dump() for alert in alerts]


@app.get("/api/alerts/{alert_id}")
def alert_detail(alert_id: int, session: Session = Depends(get_session)):
    alert = session.get(AlertRecord, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="异常不存在")
    return alert.model_dump()


@app.put("/api/alerts/{alert_id}/process")
def mark_alert_processed(alert_id: int, payload: dict, session: Session = Depends(get_session)):
    alert = session.get(AlertRecord, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="异常不存在")
    alert.processed = bool(payload.get("processed", True))
    session.add(alert)
    session.commit()
    session.refresh(alert)
    return alert.model_dump()


@app.get("/api/stream.mjpg")
def stream_mjpeg():
    def frame_generator():
        while True:
            frame = analysis_engine.get_frame()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
            time.sleep(0.033)  # ~30 FPS 轮询

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/realtime")
async def realtime_socket(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(analysis_engine.get_state())
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        return
    except RuntimeError:
        return


async def save_upload(file: UploadFile, target_dir: Path) -> str:
    suffix = Path(file.filename or "").suffix or ".jpg"
    filename = f"{int(asyncio.get_running_loop().time() * 1000)}{suffix}"
    file_path = target_dir / filename
    content = await file.read()
    file_path.write_bytes(content)
    return f"/storage/{target_dir.name}/{filename}"


@app.exception_handler(HTTPException)
async def http_exception_handler(_, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
