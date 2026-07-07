from __future__ import annotations
import threading
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sqlmodel import Session, select

from .database import SCREENSHOT_DIR, STORAGE_DIR, engine, get_settings, purge_alerts
from .models import AlertRecord, Person
from .vision import (
    AvatarMatcher,
    FocusTracker,
    analyze_face_attention,
    detect_faces,
    estimate_focus_score,
    focus_level,
    open_capture,
    _get_camera_map,
)


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnalysisEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._capture: cv2.VideoCapture | None = None
        self._current_source = ""
        self._latest_frame = self._render_idle_frame()
        self._state: dict[str, Any] = {
            "running": False,
            "cameraStatus": "idle",
            "timestamp": utc_iso(),
            "targets": [],
            "recentAlerts": [],
            "stats": {
                "authorizedCount": 0,
                "unauthorizedCount": 0,
                "averageFocus": 0,
                "deviceHealthy": False,
            },
        }
        self._cooldowns: dict[str, float] = {}
        self._last_seen: dict[int, float] = {}
        self._focus_trackers: dict[int, FocusTracker] = {}
        self._matcher = AvatarMatcher()
        self._read_failures = 0

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        self._release_capture()

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "targets": [*self._state["targets"]],
                "recentAlerts": [*self._state["recentAlerts"]],
                "stats": dict(self._state["stats"]),
            }

    def get_frame(self) -> bytes:
        with self._lock:
            return self._latest_frame

    def _loop(self) -> None:
        consecutive_errors = 0
        while self.is_running():
            try:
                with Session(engine) as session:
                    people = session.exec(select(Person).where(Person.enabled == True)).all()  # noqa: E712
                    settings = get_settings(session)
                    camera_source = self._migrate_camera_source(session, settings)
                    self._matcher.refresh(people, STORAGE_DIR.parent)
                    targets, alerts, frame_bytes, camera_status, device_healthy = self._process_camera(
                        session,
                        people,
                        camera_source,
                        settings.focus_threshold,
                        settings.leave_duration_seconds,
                        settings.absence_duration_seconds,
                    )

                    average_focus = (
                        sum(target["focusScore"] for target in targets if target.get("focusScore") is not None)
                        / max(1, len([target for target in targets if target.get("focusScore") is not None]))
                    )
                    state = {
                        "running": True,
                        "cameraStatus": camera_status,
                        "timestamp": utc_iso(),
                        "targets": targets,
                        "recentAlerts": alerts[:6],
                        "stats": {
                            "authorizedCount": len([item for item in targets if item["authorized"]]),
                            "unauthorizedCount": len([item for item in targets if not item["authorized"]]),
                            "averageFocus": round(average_focus, 1),
                            "deviceHealthy": device_healthy,
                        },
                    }

                    with self._lock:
                        self._latest_frame = frame_bytes
                        self._state = state

                # Clean up focus trackers for removed / disabled people
                active_ids = {p.id for p in people if p.id is not None and p.enabled}
                stale_pids = [pid for pid in self._focus_trackers if pid not in active_ids]
                for pid in stale_pids:
                    self._focus_trackers.pop(pid, None)

                consecutive_errors = 0
                time.sleep(0.45)
            except Exception:
                consecutive_errors += 1
                if consecutive_errors >= 4:
                    with self._lock:
                        self._state["cameraStatus"] = "faulted"
                time.sleep(1.0)

        with self._lock:
            self._state["running"] = False
            self._state["cameraStatus"] = "stopped"

    def _migrate_camera_source(self, session: Session, settings: Any) -> str:
        """Migrate legacy numeric camera_source to stable device path/label.

        Old versions used WMI order which could mismatch DirectShow order.
        Now we use pygrabber (DirectShow) for correct name-to-index mapping.
        Numeric indices are migrated to the corresponding camera's source.
        """
        source = settings.camera_source
        if not source or not source.strip():
            return source
        if not source.isdigit():
            return source

        try:
            cam_map = _get_camera_map()
            if not cam_map:
                return source
            cam_idx = int(source)
            if cam_idx < len(cam_map):
                new_source = cam_map[cam_idx]["source"]
                from .models import SystemSetting as SettingsModel
                existing = session.exec(select(SettingsModel).limit(1)).first()
                if existing:
                    existing.camera_source = new_source
                    session.commit()
                return new_source
        except Exception:
            pass
        return source

    def _process_camera(
        self,
        session: Session,
        people: list[Person],
        camera_source: str,
        focus_threshold: float,
        leave_seconds: int,
        absence_seconds: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bytes, str, bool]:
        if not camera_source.strip():
            self._release_capture()
            return [], [], self._render_idle_frame("请先选择本地摄像头"), "unconfigured", False

        capture = self._ensure_capture(camera_source)
        if capture is None:
            self._read_failures += 1
            device_alert = self._build_device_alert("无法连接到视频源")
            if device_alert:
                self._persist_alerts(session, [device_alert])
                purge_alerts(session)
            return [], [device_alert] if device_alert else [], self._render_idle_frame("视频源未连接"), "offline", False

        ok, frame = capture.read()
        if not ok or frame is None:
            self._read_failures += 1
            if self._read_failures >= 4:
                self._release_capture()
                self._read_failures = 0
            device_alert = self._build_device_alert("视频帧读取失败")
            if device_alert:
                self._persist_alerts(session, [device_alert])
                purge_alerts(session)
            return [], [device_alert] if device_alert else [], self._render_idle_frame("视频帧读取失败"), "offline", False

        self._read_failures = 0

        frame = self._normalize_frame(frame)
        people_by_id = {person.id: person for person in people if person.id is not None}
        visible_targets = self._analyze_frame(frame, people_by_id, focus_threshold)
        virtual_targets = self._build_missing_targets(people_by_id, visible_targets, leave_seconds, absence_seconds)
        targets = visible_targets + virtual_targets

        alerts = self._build_alerts(targets, focus_threshold)
        if alerts:
            self._persist_alerts(session, alerts)
            purge_alerts(session)

        annotated = self._annotate_frame(frame, targets, alerts)
        return targets, alerts, self._encode_frame(annotated), "connected", True

    def _analyze_frame(
        self,
        frame: np.ndarray,
        people_by_id: dict[int, Person],
        focus_threshold: float,
    ) -> list[dict[str, Any]]:
        targets: list[dict[str, Any]] = []
        for index, (x, y, w, h) in enumerate(detect_faces(frame)):
            face = frame[y:y + h, x:x + w]
            match = self._matcher.match(face, people_by_id)
            person = match.person
            authorized = person is not None
            track_id = f"face-{index}"
            name = person.name if person else None
            role = person.role if person else None
            status = "normal" if authorized else "unknown"
            focus_score = None

            if authorized and person and person.id is not None:
                self._last_seen[person.id] = time.time()
                track_id = f"person-{person.id}"

            if role == "student":
                attention = analyze_face_attention(face)
                raw_score = estimate_focus_score(frame.shape, (x, y, w, h), attention)
                if person and person.id is not None:
                    tracker = self._focus_trackers.get(person.id)
                    if tracker is None:
                        tracker = FocusTracker()
                        self._focus_trackers[person.id] = tracker
                    focus_score, is_sustained_low = tracker.update(raw_score, focus_threshold)
                    if is_sustained_low:
                        status = "focus_low"
                else:
                    focus_score = raw_score
                    if focus_score < focus_threshold:
                        status = "focus_low"

            targets.append(
                self._make_target(track_id, name, role, authorized, status, (x, y, x + w, y + h), focus_score, round(match.similarity, 3)),
            )
        return targets

    def _build_missing_targets(
        self,
        people_by_id: dict[int, Person],
        visible_targets: list[dict[str, Any]],
        leave_seconds: int,
        absence_seconds: int,
    ) -> list[dict[str, Any]]:
        visible_ids = {
            int(target["trackId"].split("-")[1])
            for target in visible_targets
            if target["trackId"].startswith("person-")
        }
        now = time.time()
        results: list[dict[str, Any]] = []
        for person_id, last_seen in self._last_seen.items():
            if person_id in visible_ids:
                continue
            person = people_by_id.get(person_id)
            if person is None:
                continue

            seconds = now - last_seen
            if person.role == "teacher" and seconds >= absence_seconds:
                results.append(self._make_target(f"person-{person_id}", person.name, person.role, True, "absent", (0, 0, 0, 0), 0))
            elif person.role == "student" and seconds >= leave_seconds:
                results.append(self._make_target(f"person-{person_id}", person.name, person.role, True, "leave", (0, 0, 0, 0), 0))
        return results

    def _build_alerts(self, targets: list[dict[str, Any]], focus_threshold: float) -> list[dict[str, Any]]:
        alerts: list[dict[str, Any]] = []
        now = time.time()
        for target in targets:
            alert_type = None
            title = ""
            level = "warning"
            detail = ""
            if not target["authorized"]:
                alert_type = "unauthorized"
                title = "检测到非授权人员"
                detail = "画面中出现未登记人员，请及时确认现场情况。"
                level = "critical"
            elif target["status"] == "focus_low" and (target.get("focusScore") or 0) < focus_threshold:
                alert_type = "focus_low"
                title = "学员专注度偏低"
                detail = f"{target['name']} 当前专注度偏低，建议关注课堂状态。"
            elif target["status"] == "leave":
                alert_type = "leave"
                title = "检测到学员离岗"
                detail = f"{target['name']} 可能已离开工位区域。"
            elif target["status"] == "absent":
                alert_type = "absence"
                title = "检测到教员/学员脱岗"
                detail = f"{target['name']} 长时间不在有效区域。"
            if alert_type is None:
                continue

            key = f"{alert_type}:{target.get('name') or target['trackId']}"
            if now - self._cooldowns.get(key, 0) < 8:
                continue
            self._cooldowns[key] = now
            alerts.append(
                {
                    "type": alert_type,
                    "level": level,
                    "title": title,
                    "detail": detail,
                    "targetName": target.get("name"),
                    "happenedAt": utc_iso(),
                },
            )
        return alerts

    def _build_device_alert(self, detail: str) -> dict[str, Any] | None:
        key = "device:camera"
        now = time.time()
        if now - self._cooldowns.get(key, 0) < 12:
            return None
        self._cooldowns[key] = now
        return {
            "type": "device",
            "level": "warning",
            "title": "视频设备异常",
            "detail": detail,
            "targetName": "摄像头",
            "happenedAt": utc_iso(),
        }

    def _make_target(
        self,
        track_id: str,
        name: str | None,
        role: str | None,
        authorized: bool,
        status: str,
        bbox: tuple[int, int, int, int],
        focus_score: float | None,
        match_score: float = 0.0,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "trackId": track_id,
            "name": name,
            "role": role,
            "authorized": authorized,
            "focusScore": focus_score,
            "focusLevel": focus_level(focus_score) if focus_score is not None else None,
            "status": status,
            "bbox": bbox,
            "matchScore": match_score,
        }
        return result

    def _ensure_capture(self, source: str) -> cv2.VideoCapture | None:
        if source != self._current_source:
            self._release_capture()
            self._current_source = source
        if self._capture is None:
            self._capture = open_capture(source)
        if not self._capture or not self._capture.isOpened():
            self._release_capture()
            return None
        return self._capture

    def _release_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _persist_alerts(self, session: Session, alerts: list[dict[str, Any]]) -> None:
        frame = Image.open(BytesIO(self._latest_frame)).convert("RGB")
        draw = ImageDraw.Draw(frame)
        draw.text((30, 24), f"异常抓拍 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fill=(255, 210, 130))
        for index, alert in enumerate(alerts):
            screenshot_name = f"{int(time.time() * 1000)}_{index}.png"
            screenshot_path = SCREENSHOT_DIR / screenshot_name
            frame.save(screenshot_path)
            session.add(
                AlertRecord(
                    type=alert["type"],
                    level=alert["level"],
                    title=alert["title"],
                    detail=alert["detail"],
                    target_name=alert.get("targetName"),
                    screenshot_path=f"/storage/screenshots/{screenshot_name}",
                ),
            )
        session.commit()

    def _normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] > 1280:
            ratio = 1280 / frame.shape[1]
            frame = cv2.resize(frame, (1280, int(frame.shape[0] * ratio)))
        return frame

    def _annotate_frame(
        self,
        frame: np.ndarray,
        targets: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
    ) -> np.ndarray:
        annotated = frame.copy()
        for target in targets:
            x1, y1, x2, y2 = target["bbox"]
            if x2 <= x1 or y2 <= y1:
                continue
            color = (86, 197, 255) if target["authorized"] else (78, 78, 255)
            if target["status"] == "focus_low":
                color = (57, 188, 242)
            elif target["status"] in ("leave", "absent"):
                color = (87, 96, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for target in targets:
            x1, y1, x2, y2 = target["bbox"]
            if x2 <= x1 or y2 <= y1:
                continue
            text_color = (130, 211, 255) if target["authorized"] else (255, 96, 96)
            if target["status"] == "focus_low":
                text_color = (242, 184, 78)
            elif target["status"] in ("leave", "absent"):
                text_color = (255, 112, 112)
            label = target.get("name") or "陌生人员"
            role = target.get("role") or "guest"
            score = f" {int(target['focusScore'])}" if target.get("focusScore") is not None else ""
            draw.text((x1, max(12, y1 - 22)), f"{label} [{role}] {target['status']}{score}", fill=text_color)
        for idx, alert in enumerate(alerts[:4]):
            draw.text((24, 20 + idx * 24), f"{alert['title']} - {alert.get('targetName') or '未知目标'}", fill=(255, 218, 130))
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def _render_idle_frame(self, text: str = "ClassFocus 初始化中") -> bytes:
        image = Image.new("RGB", (1280, 720), color=(12, 16, 22))
        draw = ImageDraw.Draw(image)
        draw.text((470, 330), text, fill=(132, 180, 255))
        return self._encode_pil(image)

    def _encode_pil(self, image: Image.Image) -> bytes:
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()

    def _encode_frame(self, frame: np.ndarray) -> bytes:
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return self._render_idle_frame("编码失败")
        return encoded.tobytes()


def test_camera_connection(source: str) -> bool:
    if not source.strip():
        return False
    capture = open_capture(source)
    ok, _ = capture.read()
    capture.release()
    return bool(ok)
