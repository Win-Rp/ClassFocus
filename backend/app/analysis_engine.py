from __future__ import annotations
import threading
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from PIL import Image, ImageDraw
from sqlmodel import Session, select

from .database import SCREENSHOT_DIR, STORAGE_DIR, engine, get_settings, purge_alerts
from .models import AlertRecord, Person
from .vision import (
    AvatarMatcher,
    FocusTracker,
    _iou,
    analyze_face_attention_from_landmarks,
    associate_faces_to_bodies,
    detect_bodies,
    detect_faces_full,
    estimate_focus_score,
    estimate_focus_score_no_face,
    expand_face_to_body,
    focus_level,
    open_capture,
)


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnalysisEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._video_thread: threading.Thread | None = None
        self._capture: cv2.VideoCapture | None = None
        self._current_source = ""
        self._latest_frame = self._render_idle_frame()
        self._raw_frame: np.ndarray | None = None
        self._analysis_overlay: list[dict[str, Any]] = []
        self._cached_source = ""
        self._source_check_time: float = 0.0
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
        self._person_positions: dict[int, tuple[int, int, int, int]] = {}
        self._body_track_id: int = 0
        self._face_hidden_since: dict[int, float] = {}
        self._unknown_body_streaks: list[dict[str, Any]] = []
        self._matcher = AvatarMatcher()
        self._read_failures = 0
        self._analysis_interval = 1.0

        # ---------- supervision integration ----------
        # Level 1: annotation
        self._box_annotator = sv.BoxAnnotator(thickness=2)
        self._label_annotator = sv.LabelAnnotator(text_scale=0.4, text_thickness=1)
        # Level 2: ByteTrack body tracking (frame_rate=1 matches ~1s analysis interval)
        self._body_tracker = sv.ByteTrack(frame_rate=1, lost_track_buffer=5)
        self._body_tracker_to_person: dict[int, int] = {}
        # Level 3b: seat zones
        self._person_zones: dict[int, sv.PolygonZone] = {}
        self._person_out_of_zone: dict[int, float] = {}

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._state["running"] = True
            self._state["cameraStatus"] = "connecting"
            self._state["timestamp"] = utc_iso()
            self._video_thread = threading.Thread(target=self._video_loop, daemon=True)
            self._video_thread.start()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._state["running"] = False
            self._state["cameraStatus"] = "stopped"
            self._state["timestamp"] = utc_iso()
        if self._thread:
            self._thread.join(timeout=3)
        if self._video_thread:
            self._video_thread.join(timeout=3)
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

    def _video_loop(self) -> None:
        while self.is_running():
            try:
                now = time.time()
                if now - self._source_check_time > 5.0:
                    with Session(engine) as session:
                        settings = get_settings(session)
                    self._cached_source = settings.camera_source
                    self._source_check_time = now

                camera_source = self._cached_source

                if not camera_source.strip():
                    self._release_capture()
                    with self._lock:
                        self._raw_frame = None
                        self._latest_frame = self._render_idle_frame("等待视频源...")
                        self._state["cameraStatus"] = "unconfigured"
                    time.sleep(0.5)
                    continue

                capture = self._ensure_capture(camera_source)
                if capture is None:
                    with self._lock:
                        self._latest_frame = self._render_idle_frame("视频源未连接")
                        self._state["cameraStatus"] = "offline"
                    time.sleep(0.3)
                    continue

                ok, frame = capture.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue

                frame = self._normalize_frame(frame)

                with self._lock:
                    overlay = list(self._analysis_overlay)
                    self._raw_frame = frame

                annotated = self._annotate_frame(frame, overlay, [])
                display_bytes = self._encode_frame(annotated)

                with self._lock:
                    self._latest_frame = display_bytes
                    self._state["cameraStatus"] = "connected"

                time.sleep(0.066)
            except Exception:
                time.sleep(0.3)

    def _loop(self) -> None:
        consecutive_errors = 0
        loop_count = 0
        _provider_logged = False
        while self.is_running():
            try:
                if not _provider_logged:
                    _provider_logged = True
                    try:
                        import onnxruntime as ort
                        providers = ort.get_available_providers()
                        using_cuda = "CUDAExecutionProvider" in providers
                        if using_cuda:
                            print(f"[ClassFocus] \u2705 onnxruntime 可用 Providers: {providers}")
                            print("[ClassFocus] \u2705 分析引擎将使用 GPU (CUDA) 进行人脸检测与识别")
                        else:
                            print(f"[ClassFocus] \u26a0\ufe0f onnxruntime 可用 Providers: {providers}")
                            print("[ClassFocus] \u26a0\ufe0f 分析引擎将使用 CPU 进行计算（无 CUDA 支持）")
                    except Exception as e:
                        print(f"[ClassFocus] \u2753 无法获取 onnxruntime providers: {e}")

                with self._lock:
                    raw_frame = self._raw_frame

                if raw_frame is None:
                    time.sleep(self._analysis_interval)
                    continue

                with Session(engine) as session:
                    people = session.exec(select(Person).where(Person.enabled == True)).all()  # noqa: E712
                    settings = get_settings(session)
                    people_list = list(people)
                    focus_threshold = settings.focus_threshold
                    leave_seconds = settings.leave_duration_seconds
                    absence_seconds = settings.absence_duration_seconds

                people_by_id = {p.id: p for p in people_list if p.id is not None}

                loop_count += 1
                if loop_count % 5 == 0 or not self._matcher.has_embeddings():
                    self._matcher.refresh(people_list, STORAGE_DIR.parent)

                targets, alerts = self._analyze_frame_batch(
                    raw_frame, people_by_id, focus_threshold, leave_seconds, absence_seconds,
                )

                if alerts:
                    with Session(engine) as session:
                        self._persist_alerts(session, alerts, raw_frame)
                        purge_alerts(session)

                average_focus = (
                    sum(t["focusScore"] for t in targets if t.get("focusScore") is not None)
                    / max(1, len([t for t in targets if t.get("focusScore") is not None]))
                )
                state = {
                    "running": True,
                    "cameraStatus": "connected",
                    "timestamp": utc_iso(),
                    "targets": targets,
                    "recentAlerts": alerts[:6],
                    "stats": {
                        "authorizedCount": len([t for t in targets if t["authorized"]]),
                        "unauthorizedCount": len([t for t in targets if not t["authorized"]]),
                        "averageFocus": round(average_focus, 1),
                        "deviceHealthy": True,
                    },
                }

                with self._lock:
                    self._analysis_overlay = targets
                    self._state = state

                active_ids = {p.id for p in people_list if p.id is not None and p.enabled}
                stale_pids = [pid for pid in self._focus_trackers if pid not in active_ids]
                for pid in stale_pids:
                    self._focus_trackers.pop(pid, None)
                    self._face_hidden_since.pop(pid, None)
                    self._person_positions.pop(pid, None)
                    self._last_seen.pop(pid, None)
                    self._person_zones.pop(pid, None)
                    self._person_out_of_zone.pop(pid, None)

                # Level 3b: refresh seat zones from DB (every 60 loops)
                if loop_count % 60 == 0:
                    self._refresh_zones(people_list)

                consecutive_errors = 0
                time.sleep(self._analysis_interval)
            except Exception:
                consecutive_errors += 1
                if consecutive_errors >= 4:
                    with self._lock:
                        self._state["cameraStatus"] = "faulted"
                time.sleep(1.0)

        with self._lock:
            self._state["running"] = False
            self._state["cameraStatus"] = "stopped"

    def _analyze_frame_batch(
        self, frame: np.ndarray, people_by_id: dict[int, Person],
        focus_threshold: float, leave_seconds: int, absence_seconds: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        faces = detect_faces_full(frame)
        bodies = detect_bodies(frame)

        # ---------- Level 2: ByteTrack body tracking ----------
        body_tracker_ids: list[int | None] = [None] * len(bodies)
        if bodies:
            xyxy = np.array(
                [[x, y, x + w, y + h] for x, y, w, h in bodies], dtype=np.float32,
            )
            body_det = sv.Detections(
                xyxy=xyxy,
                confidence=np.ones(len(bodies), dtype=np.float32),
                class_id=np.zeros(len(bodies), dtype=int),
            )
            tracked = self._body_tracker.update_with_detections(body_det)
            if len(tracked) > 0:
                for i in range(min(len(bodies), len(tracked))):
                    body_tracker_ids[i] = int(tracked.tracker_id[i])
        body_tracker_map: dict[tuple[int, int, int, int], int] = {}
        for i, b in enumerate(bodies):
            if body_tracker_ids[i] is not None:
                body_tracker_map[b] = body_tracker_ids[i]
        # -------------------------------------------------

        pairs = associate_faces_to_bodies(faces, bodies)

        targets: list[dict[str, Any]] = []
        now = time.time()
        matched_person_ids: set[int] = set()
        used_body_regions: set[int] = set()

        # Phase 1: targets with faces
        for face_info, body_bbox in pairs:
            if face_info is None:
                continue

            x, y, w, h = face_info.bbox
            match = self._matcher.match_embedding(face_info.embedding, people_by_id)
            person = match.person
            authorized = person is not None
            track_id = f"face-{len(targets)}"
            name = person.name if person else None
            role = person.role if person else None
            status = "normal" if authorized else "unknown"
            focus_score = None

            if authorized and person and person.id is not None:
                self._last_seen[person.id] = now
                track_id = f"person-{person.id}"
                matched_person_ids.add(person.id)
                self._face_hidden_since.pop(person.id, None)
                self._person_out_of_zone.pop(person.id, None)
                if body_bbox is not None:
                    self._person_positions[person.id] = body_bbox
                else:
                    self._person_positions[person.id] = expand_face_to_body(face_info.bbox, frame.shape)
                # Level 2: record ByteTrack tracker_id -> person_id
                if body_bbox is not None:
                    bt_id = body_tracker_map.get(body_bbox)
                    if bt_id is not None:
                        self._body_tracker_to_person[bt_id] = person.id

            if role == "student":
                attention = analyze_face_attention_from_landmarks(face_info.landmarks, frame.shape)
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

            display_bbox = body_bbox if body_bbox is not None else (x, y, x + w, y + h)
            targets.append(
                self._make_target(track_id, name, role, authorized, status, display_bbox, focus_score, round(match.similarity, 3)),
            )

        # Phase 2: bodies without faces (ByteTrack primary, IoU fallback)
        for face_info, body_bbox in pairs:
            if face_info is not None or body_bbox is None:
                continue

            bx, by, bw, bh = body_bbox
            best_pid = -1

            # ByteTrack association
            bt_id = body_tracker_map.get(body_bbox)
            if bt_id is not None:
                pid_from_tracker = self._body_tracker_to_person.get(bt_id)
                if pid_from_tracker is not None and pid_from_tracker not in matched_person_ids:
                    best_pid = pid_from_tracker

            # IoU fallback
            if best_pid < 0:
                best_iou = 0.15
                for pid, pos in self._person_positions.items():
                    if pid in matched_person_ids:
                        continue
                    iou = _iou(body_bbox, pos)
                    if iou > best_iou:
                        best_iou = iou
                        best_pid = pid

            if best_pid >= 0:
                person = people_by_id.get(best_pid)
                if person is None:
                    continue
                matched_person_ids.add(best_pid)
                self._last_seen[best_pid] = now
                self._person_positions[best_pid] = body_bbox
                if best_pid not in self._face_hidden_since:
                    self._face_hidden_since[best_pid] = now

                # Level 3b: zone check
                zone = self._person_zones.get(best_pid)
                if zone is not None:
                    body_in_zone = zone.trigger(
                        sv.Detections(
                            xyxy=np.array([[bx, by, bx + bw, by + bh]], dtype=np.float32),
                            class_id=np.zeros(1, dtype=int),
                        ),
                    )
                    # body_in_zone is a numpy array, check if any detection is inside
                    in_zone = bool(body_in_zone.any()) if hasattr(body_in_zone, 'any') and not isinstance(body_in_zone, bool) else bool(body_in_zone)
                    if not in_zone:
                        if best_pid not in self._person_out_of_zone:
                            self._person_out_of_zone[best_pid] = now
                    else:
                        self._person_out_of_zone.pop(best_pid, None)

                raw_score = estimate_focus_score_no_face(body_bbox, frame.shape)
                tracker = self._focus_trackers.get(best_pid)
                if tracker is None:
                    tracker = FocusTracker()
                    self._focus_trackers[best_pid] = tracker
                focus_score, is_sustained_low = tracker.update(raw_score, focus_threshold)
                status = "face_not_visible"
                if is_sustained_low:
                    status = "focus_low"

                targets.append(
                    self._make_target(
                        f"person-{best_pid}", person.name, person.role, True,
                        status, (bx, by, bx + bw, by + bh), focus_score, 0.0,
                    ),
                )
            else:
                self._body_track_id += 1
                track_id = f"body-{self._body_track_id}"
                targets.append(
                    self._make_target(
                        track_id, None, None, False, "unknown_presence",
                        (bx, by, bx + bw, by + bh), None, 0.0,
                    ),
                )

        # Phase 3: stale positions
        for pid in list(self._person_positions.keys()):
            if pid not in matched_person_ids:
                pass

        virtual_targets = self._build_missing_targets(people_by_id, targets, leave_seconds, absence_seconds)
        all_targets = targets + virtual_targets
        alerts = self._build_alerts(all_targets, focus_threshold)
        return all_targets, alerts

    def _build_missing_targets(
        self, people_by_id: dict[int, Person], visible_targets: list[dict[str, Any]],
        leave_seconds: int, absence_seconds: int,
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
            # Level 3b: zone-based leave
            out_since = self._person_out_of_zone.get(person_id, 0)
            zone_leave_elapsed = now - out_since if out_since else 0

            if person.role == "teacher" and seconds >= absence_seconds:
                results.append(self._make_target(f"person-{person_id}", person.name, person.role, True, "absent", (0, 0, 0, 0), 0))
            elif person.role == "student" and zone_leave_elapsed >= leave_seconds and self._person_zones.get(person_id):
                results.append(self._make_target(f"person-{person_id}", person.name, person.role, True, "leave", (0, 0, 0, 0), 0))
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
            elif target["status"] == "face_not_visible":
                pid_str = target.get("trackId", "")
                pid = -1
                if pid_str.startswith("person-"):
                    try:
                        pid = int(pid_str.split("-")[1])
                    except (ValueError, IndexError):
                        pass
                hidden_since = self._face_hidden_since.get(pid, 0)
                if hidden_since and (now - hidden_since) >= 10:
                    alert_type = "face_not_visible"
                    title = "学员面部不可见"
                    detail = f"{target['name']} 持续背身或低头，无法检测面部状态。"
                else:
                    alert_type = None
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
            alerts.append({
                "type": alert_type, "level": level, "title": title, "detail": detail,
                "targetName": target.get("name"), "happenedAt": utc_iso(),
            })
        return alerts

    def _build_device_alert(self, detail: str) -> dict[str, Any] | None:
        key = "device:camera"
        now = time.time()
        if now - self._cooldowns.get(key, 0) < 12:
            return None
        self._cooldowns[key] = now
        return {
            "type": "device", "level": "warning", "title": "视频设备异常",
            "detail": detail, "targetName": "摄像头", "happenedAt": utc_iso(),
        }

    def _make_target(
        self, track_id: str, name: str | None, role: str | None,
        authorized: bool, status: str, bbox: tuple[int, int, int, int],
        focus_score: float | None, match_score: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "trackId": track_id, "name": name, "role": role,
            "authorized": authorized, "focusScore": focus_score,
            "focusLevel": focus_level(focus_score) if focus_score is not None else None,
            "status": status, "bbox": bbox, "matchScore": match_score,
        }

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

    def _persist_alerts(self, session: Session, alerts: list[dict[str, Any]], raw_frame: np.ndarray | None = None) -> None:
        frame = raw_frame.copy() if raw_frame is not None else None
        if frame is None:
            with self._lock:
                frame = np.frombuffer(self._latest_frame, dtype=np.uint8)
                frame = cv2.imdecode(frame, cv2.IMREAD_COLOR)
            if frame is None:
                return
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(frame, f"异常抓拍 {timestamp}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 210, 130), 1, cv2.LINE_AA)
        for index, alert in enumerate(alerts):
            screenshot_name = f"{int(time.time() * 1000)}_{index}.png"
            screenshot_path = SCREENSHOT_DIR / screenshot_name
            cv2.imwrite(str(screenshot_path), frame)
            session.add(AlertRecord(
                type=alert["type"], level=alert["level"], title=alert["title"],
                detail=alert["detail"], target_name=alert.get("targetName"),
                screenshot_path=f"/storage/screenshots/{screenshot_name}",
            ))
        session.commit()

    def _normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] > 1280:
            ratio = 1280 / frame.shape[1]
            frame = cv2.resize(frame, (1280, int(frame.shape[0] * ratio)))
        return frame

    # ---------- Level 1: supervision annotation ----------

    _STATUS_COLORS: dict[str, sv.Color] = {
        "normal": sv.Color(255, 197, 86),
        "focus_low": sv.Color(242, 188, 57),
        "face_not_visible": sv.Color(255, 165, 42),
        "unknown": sv.Color(255, 78, 78),
        "unknown_presence": sv.Color(255, 78, 78),
        "leave": sv.Color(255, 96, 87),
        "absent": sv.Color(255, 96, 87),
    }
    _DEFAULT_ANNOTATOR_COLOR = sv.Color(255, 197, 86)

    def _annotate_frame(
        self, frame: np.ndarray, targets: list[dict[str, Any]], alerts: list[dict[str, Any]],
    ) -> np.ndarray:
        annotated = frame.copy()
        valid = [t for t in targets if t["bbox"][2] > t["bbox"][0] and t["bbox"][3] > t["bbox"][1]]
        if not valid:
            return annotated

        # Group by status color
        groups: dict[int, tuple[list[int], sv.Color]] = {}
        for i, t in enumerate(valid):
            status = t.get("status", "normal")
            color = self._STATUS_COLORS.get(status, self._DEFAULT_ANNOTATOR_COLOR)
            cid = id(color)
            if cid not in groups:
                groups[cid] = ([], color)
            groups[cid][0].append(i)

        for indices, color in groups.values():
            group_targets = [valid[i] for i in indices]
            xyxy = np.array(
                [[t["bbox"][0], t["bbox"][1], t["bbox"][2], t["bbox"][3]] for t in group_targets],
                dtype=np.float32,
            )
            detections = sv.Detections(xyxy=xyxy)
            annotated = sv.BoxAnnotator(color=color, thickness=2).annotate(
                scene=annotated, detections=detections,
            )
            labels = []
            for t in group_targets:
                label = t.get("name") or "陌生"
                role = t.get("role") or "guest"
                score = f" {int(t['focusScore'])}" if t.get("focusScore") is not None else ""
                labels.append(f"{label} [{role}] {t['status']}{score}")
            annotated = sv.LabelAnnotator(
                color=color, text_scale=0.4, text_thickness=1,
            ).annotate(scene=annotated, detections=detections, labels=labels)

        for idx, alert in enumerate(alerts[:4]):
            text = f"{alert['title']} - {alert.get('targetName') or '未知'}"
            cv2.putText(annotated, text, (24, 25 + idx * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 200, 255), 1, cv2.LINE_AA)
        return annotated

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

    # ---------- Level 3b: seat zone management ----------

    @staticmethod
    def _parse_zone_json(value: str | None) -> list[list[float]] | None:
        if not value:
            return None
        import json
        try:
            points = json.loads(value)
            if isinstance(points, list) and len(points) >= 3:
                return [[float(p[0]), float(p[1])] for p in points]
        except (json.JSONDecodeError, ValueError, TypeError, IndexError):
            pass
        return None

    def _refresh_zones(self, people: list[Person]) -> None:
        for person in people:
            if person.id is None:
                continue
            points = self._parse_zone_json(person.seat_zone)
            if points is None:
                self._person_zones.pop(person.id, None)
                self._person_out_of_zone.pop(person.id, None)
                continue
            polygon = np.array(points, dtype=np.float64)
            self._person_zones[person.id] = sv.PolygonZone(
                polygon=polygon,
                triggering_anchors=[sv.Position.BOTTOM_CENTER],
            )


def test_camera_connection(source: str) -> bool:
    if not source.strip():
        return False
    capture = open_capture(source)
    ok, _ = capture.read()
    capture.release()
    return bool(ok)
