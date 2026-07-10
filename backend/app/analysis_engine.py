from __future__ import annotations
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
import os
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
    AttentionStateTracker,
    AvatarMatcher,
    _iou,
    analyze_face_attention_from_landmarks,
    associate_faces_to_bodies,
    detect_bodies,
    detect_faces_full,
    estimate_focus_score,
    expand_face_to_body,
    focus_level,
    open_capture,
)


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class UnknownTrack:
    track_id: str
    bbox: tuple[int, int, int, int]
    first_seen: float
    last_seen: float
    hits: int = 1
    tracker_id: int | None = None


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
                "unknownCount": 0,
                "averageFocus": 0,
                "deviceHealthy": False,
                "inClassTime": True,
            },
        }
        self._cooldowns: dict[str, float] = {}
        self._last_seen: dict[int, float] = {}
        self._attention_trackers: dict[int, AttentionStateTracker] = {}
        self._person_positions: dict[int, tuple[int, int, int, int]] = {}
        self._body_track_id: int = 0
        self._face_hidden_since: dict[int, float] = {}
        self._unknown_tracks: dict[str, UnknownTrack] = {}
        self._matcher = AvatarMatcher()
        self._read_failures = 0
        analysis_fps = max(1.0, min(12.0, float(os.getenv("CLASSFOCUS_ANALYSIS_FPS", "4"))))
        self._analysis_interval = 1.0 / analysis_fps
        self._last_in_class_time: bool | None = None
        self._last_matcher_refresh_at = 0.0
        self._last_zone_refresh_at = 0.0

        # ---------- supervision integration ----------
        # Level 1: annotation
        self._box_annotator = sv.BoxAnnotator(thickness=2)
        self._label_annotator = sv.LabelAnnotator(text_scale=0.4, text_thickness=1)
        # Level 2: ByteTrack body tracking uses the configured analysis cadence.
        self._body_tracker = sv.ByteTrack(frame_rate=int(round(analysis_fps)), lost_track_buffer=int(round(analysis_fps * 5)))
        self._body_tracker_to_person: dict[int, int] = {}
        self._body_tracker_seen_at: dict[int, float] = {}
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
        _provider_logged = False
        while self.is_running():
            loop_started_at = time.monotonic()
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
                    focus_low_seconds = settings.focus_low_duration_seconds
                    face_missing_seconds = settings.face_missing_grace_seconds
                    unauthorized_seconds = settings.unauthorized_confirm_seconds
                    unauthorized_hits = settings.unauthorized_min_hits
                    in_class_time = self._is_in_class_time(settings)

                if self._last_in_class_time is not None and self._last_in_class_time != in_class_time:
                    for tracker in self._attention_trackers.values():
                        tracker.reset()
                    self._face_hidden_since.clear()
                self._last_in_class_time = in_class_time

                people_by_id = {p.id: p for p in people_list if p.id is not None}

                refresh_now = time.time()
                if refresh_now - self._last_matcher_refresh_at >= 5.0:
                    self._matcher.refresh(people_list, STORAGE_DIR.parent)
                    self._last_matcher_refresh_at = refresh_now

                targets, alerts = self._analyze_frame_batch(
                    raw_frame, people_by_id, focus_threshold, leave_seconds, absence_seconds,
                    focus_low_duration_seconds=focus_low_seconds,
                    face_missing_grace_seconds=face_missing_seconds,
                    unauthorized_confirm_seconds=unauthorized_seconds,
                    unauthorized_min_hits=unauthorized_hits,
                    in_class_time=in_class_time,
                )

                if alerts:
                    with Session(engine) as session:
                        self._persist_alerts(session, alerts, raw_frame)
                        purge_alerts(session)

                focus_values = [
                    t["focusScore"]
                    for t in targets
                    if t.get("focusScore") is not None and t.get("authorized") and t.get("role") == "student"
                ]
                average_focus = sum(focus_values) / max(1, len(focus_values))
                state = {
                    "running": True,
                    "cameraStatus": "connected",
                    "timestamp": utc_iso(),
                    "targets": targets,
                    "recentAlerts": alerts[:6],
                    "stats": {
                        "authorizedCount": len([t for t in targets if t["authorized"]]),
                        "unauthorizedCount": len([t for t in targets if t["status"] == "unauthorized_confirmed"]),
                        "unknownCount": len([t for t in targets if not t["authorized"] and t["status"] != "unauthorized_confirmed"]),
                        "averageFocus": round(average_focus, 1),
                        "deviceHealthy": True,
                        "inClassTime": in_class_time,
                    },
                }

                with self._lock:
                    self._analysis_overlay = targets
                    self._state = state

                active_ids = {p.id for p in people_list if p.id is not None and p.enabled}
                stale_pids = [pid for pid in self._attention_trackers if pid not in active_ids]
                for pid in stale_pids:
                    self._attention_trackers.pop(pid, None)
                    self._face_hidden_since.pop(pid, None)
                    self._person_positions.pop(pid, None)
                    self._last_seen.pop(pid, None)
                    self._person_zones.pop(pid, None)
                    self._person_out_of_zone.pop(pid, None)
                    for tracker_id, mapped_pid in list(self._body_tracker_to_person.items()):
                        if mapped_pid == pid:
                            self._body_tracker_to_person.pop(tracker_id, None)
                            self._body_tracker_seen_at.pop(tracker_id, None)

                # Seat-zone refresh is time-based so analysis FPS does not alter it.
                if refresh_now - self._last_zone_refresh_at >= 60.0:
                    self._refresh_zones(people_list)
                    self._last_zone_refresh_at = refresh_now

                consecutive_errors = 0
                elapsed = time.monotonic() - loop_started_at
                time.sleep(max(0.0, self._analysis_interval - elapsed))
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
        focus_low_duration_seconds: int = 20,
        face_missing_grace_seconds: int = 20,
        unauthorized_confirm_seconds: int = 5,
        unauthorized_min_hits: int = 4,
        in_class_time: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        faces = detect_faces_full(frame)
        bodies = detect_bodies(frame)
        body_tracker_map = self._track_bodies(bodies)
        pairs = associate_faces_to_bodies(faces, bodies)

        targets: list[dict[str, Any]] = []
        now = time.time()
        matched_person_ids: set[int] = set()

        # Visible faces: face match is strongest, body-track/history can recover
        # identity when the face embedding is weak, blurred, or turned.
        for face_info, body_bbox in pairs:
            if face_info is None:
                continue

            x, y, w, h = face_info.bbox
            match = self._matcher.match_embedding(face_info.embedding, people_by_id)
            person = match.person
            status = "normal"
            identity_source = "face"
            display_xywh = body_bbox if body_bbox is not None else expand_face_to_body(face_info.bbox, frame.shape)
            body_pid = self._match_person_by_body(display_xywh, body_tracker_map, matched_person_ids, now)

            if person is None and body_pid is not None:
                person = people_by_id.get(body_pid)
                status = "identity_uncertain"
                identity_source = "body_track"
            elif person is not None and person.id in matched_person_ids and body_pid is not None:
                recovered = people_by_id.get(body_pid)
                if recovered is not None:
                    person = recovered
                    status = "identity_uncertain"
                    identity_source = "body_track_duplicate"
            elif person is not None and body_pid is not None and person.id != body_pid and match.similarity < 0.50:
                recovered = people_by_id.get(body_pid)
                if recovered is not None:
                    person = recovered
                    status = "identity_uncertain"
                    identity_source = "body_track_conflict"

            if person is not None and person.id is not None:
                pid = person.id
                matched_person_ids.add(pid)
                self._mark_person_visible(
                    pid, display_xywh,
                    body_tracker_map.get(body_bbox) if body_bbox is not None else None,
                    now,
                )

                focus_score = None
                evidence = None
                evidence_seconds = 0.0
                if person.role == "student":
                    tracker = self._attention_trackers.setdefault(pid, AttentionStateTracker())
                    if not in_class_time:
                        tracker.reset()
                    else:
                        if status == "identity_uncertain" and match.ambiguous:
                            tracker.reset()
                        attention = analyze_face_attention_from_landmarks(face_info.landmarks, frame.shape)
                        if not attention.has_face:
                            tracker.reset()
                            status = "temporarily_unobservable"
                        else:
                            attention = tracker.normalize_attention(attention, now=now)
                            raw_score = estimate_focus_score(frame.shape, (x, y, w, h), attention)
                            decision = tracker.update_face(
                                raw_score, focus_threshold, attention, now=now,
                                low_duration_seconds=focus_low_duration_seconds,
                                allow_alert=tracker.pose_calibrated,
                            )
                            focus_score = decision.focus_score
                            evidence = decision.evidence
                            evidence_seconds = decision.evidence_seconds
                            if decision.is_low:
                                status = "focus_low"

                targets.append(
                    self._make_target(
                        f"person-{pid}", person.name, person.role, True, status,
                        self._xywh_to_xyxy(display_xywh), focus_score, round(match.similarity, 3),
                        identitySource=identity_source,
                        attentionEvidence=evidence,
                        evidenceSeconds=evidence_seconds,
                        poseCalibrated=(tracker.pose_calibrated if person.role == "student" else None),
                        inClassTime=in_class_time,
                    ),
                )
                continue

            unknown = self._track_unknown_presence(
                display_xywh,
                body_tracker_map.get(body_bbox) if body_bbox is not None else None,
                now,
            )
            unknown_elapsed = now - unknown.first_seen
            confirmed = unknown_elapsed >= unauthorized_confirm_seconds and unknown.hits >= unauthorized_min_hits
            targets.append(
                self._make_target(
                    unknown.track_id, None, None, False,
                    "unauthorized_confirmed" if confirmed else "unknown_presence",
                    self._xywh_to_xyxy(display_xywh), None, round(match.similarity, 3),
                    identitySource="unmatched_face",
                    presenceSeconds=round(unknown_elapsed, 1),
                    evidenceHits=unknown.hits,
                    matchAmbiguous=match.ambiguous,
                ),
            )

        # Bodies without faces: known tracks are not low focus by default.
        for face_info, body_bbox in pairs:
            if face_info is not None or body_bbox is None:
                continue

            bx, by, bw, bh = body_bbox
            best_pid = self._match_person_by_body(body_bbox, body_tracker_map, matched_person_ids, now)

            if best_pid is not None:
                person = people_by_id.get(best_pid)
                if person is None:
                    continue
                matched_person_ids.add(best_pid)
                self._mark_person_visible(
                    best_pid, body_bbox, body_tracker_map.get(body_bbox), now, face_visible=False,
                )

                tracker = self._attention_trackers.setdefault(best_pid, AttentionStateTracker())
                if in_class_time and person.role == "student":
                    status, hidden_seconds = tracker.update_face_hidden(
                        now=now, grace_seconds=face_missing_grace_seconds,
                    )
                    if tracker.face_hidden_since is not None:
                        self._face_hidden_since[best_pid] = tracker.face_hidden_since
                    focus_score = None
                else:
                    tracker.reset()
                    self._face_hidden_since.pop(best_pid, None)
                    status = "identity_uncertain"
                    hidden_seconds = 0.0
                    focus_score = None

                targets.append(
                    self._make_target(
                        f"person-{best_pid}", person.name, person.role, True,
                        status, (bx, by, bx + bw, by + bh), focus_score, 0.0,
                        identitySource="body_track",
                        faceHiddenSeconds=hidden_seconds,
                        inClassTime=in_class_time,
                    ),
                )
            else:
                unknown = self._track_unknown_presence(body_bbox, body_tracker_map.get(body_bbox), now)
                unknown_elapsed = now - unknown.first_seen
                confirmed = unknown_elapsed >= unauthorized_confirm_seconds and unknown.hits >= unauthorized_min_hits
                targets.append(
                    self._make_target(
                        unknown.track_id, None, None, False,
                        "unauthorized_confirmed" if confirmed else "unknown_presence",
                        (bx, by, bx + bw, by + bh), None, 0.0,
                        identitySource="body_only",
                        presenceSeconds=round(unknown_elapsed, 1),
                        evidenceHits=unknown.hits,
                    ),
                )

        self._prune_unknown_tracks(now, stale_seconds=max(15, unauthorized_confirm_seconds * 3))

        virtual_targets = (
            self._build_missing_targets(people_by_id, targets, leave_seconds, absence_seconds)
            if in_class_time else []
        )
        all_targets = targets + virtual_targets
        alerts = self._build_alerts(all_targets, focus_threshold)
        return all_targets, alerts

    def _track_bodies(self, bodies: list[tuple[int, int, int, int]]) -> dict[tuple[int, int, int, int], int]:
        body_tracker_map: dict[tuple[int, int, int, int], int] = {}
        if not bodies:
            return body_tracker_map

        xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h in bodies], dtype=np.float32)
        body_det = sv.Detections(
            xyxy=xyxy,
            confidence=np.ones(len(bodies), dtype=np.float32),
            class_id=np.zeros(len(bodies), dtype=int),
        )
        tracked = self._body_tracker.update_with_detections(body_det)
        tracker_ids = getattr(tracked, "tracker_id", None)
        if len(tracked) == 0 or tracker_ids is None:
            return body_tracker_map

        used_body_indices: set[int] = set()
        for xyxy_box, tracker_id in zip(tracked.xyxy, tracker_ids):
            if tracker_id is None:
                continue
            tx1, ty1, tx2, ty2 = [int(v) for v in xyxy_box]
            tracked_xywh = (tx1, ty1, max(0, tx2 - tx1), max(0, ty2 - ty1))
            best_index = -1
            best_iou = 0.0
            for index, body in enumerate(bodies):
                if index in used_body_indices:
                    continue
                iou = _iou(tracked_xywh, body)
                if iou > best_iou:
                    best_iou = iou
                    best_index = index
            if best_index >= 0 and best_iou >= 0.45:
                used_body_indices.add(best_index)
                body_tracker_map[bodies[best_index]] = int(tracker_id)
        return body_tracker_map

    def _match_person_by_body(
        self,
        body_bbox: tuple[int, int, int, int] | None,
        body_tracker_map: dict[tuple[int, int, int, int], int],
        matched_person_ids: set[int],
        now: float,
    ) -> int | None:
        if body_bbox is None:
            return None

        bt_id = body_tracker_map.get(body_bbox)
        if bt_id is not None:
            pid_from_tracker = self._body_tracker_to_person.get(bt_id)
            tracker_age = now - self._body_tracker_seen_at.get(bt_id, 0.0)
            if pid_from_tracker is not None and tracker_age <= 15.0 and pid_from_tracker not in matched_person_ids:
                return pid_from_tracker

        best_pid: int | None = None
        best_iou = 0.18
        for pid, pos in self._person_positions.items():
            if pid in matched_person_ids:
                continue
            if now - self._last_seen.get(pid, 0.0) > 3.0:
                continue
            iou = _iou(body_bbox, pos)
            if iou > best_iou:
                best_iou = iou
                best_pid = pid
        return best_pid

    def _mark_person_visible(
        self,
        person_id: int,
        body_bbox: tuple[int, int, int, int],
        tracker_id: int | None,
        now: float,
        face_visible: bool = True,
    ) -> None:
        self._last_seen[person_id] = now
        self._person_positions[person_id] = body_bbox
        if face_visible:
            self._face_hidden_since.pop(person_id, None)
        if tracker_id is not None:
            self._body_tracker_to_person[tracker_id] = person_id
            self._body_tracker_seen_at[tracker_id] = now
        self._update_seat_zone_state(person_id, body_bbox, now)

    def _update_seat_zone_state(self, person_id: int, body_bbox: tuple[int, int, int, int], now: float) -> None:
        bx, by, bw, bh = body_bbox
        zone = self._person_zones.get(person_id)
        if zone is None:
            self._person_out_of_zone.pop(person_id, None)
            return

        body_in_zone = zone.trigger(
            sv.Detections(
                xyxy=np.array([[bx, by, bx + bw, by + bh]], dtype=np.float32),
                class_id=np.zeros(1, dtype=int),
            ),
        )
        in_zone = bool(body_in_zone.any()) if hasattr(body_in_zone, "any") and not isinstance(body_in_zone, bool) else bool(body_in_zone)
        if not in_zone:
            self._person_out_of_zone.setdefault(person_id, now)
        else:
            self._person_out_of_zone.pop(person_id, None)

    def _track_unknown_presence(
        self,
        body_bbox: tuple[int, int, int, int],
        tracker_id: int | None,
        now: float,
    ) -> UnknownTrack:
        key: str | None = f"unknown-tracker-{tracker_id}" if tracker_id is not None else None

        if key is None:
            best_key: str | None = None
            best_iou = 0.25
            for existing_key, track in self._unknown_tracks.items():
                if now - track.last_seen > 2.5:
                    continue
                iou = _iou(body_bbox, track.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_key = existing_key
            key = best_key

        if key is None:
            self._body_track_id += 1
            key = f"unknown-iou-{self._body_track_id}"

        track = self._unknown_tracks.get(key)
        if track is None or now - track.last_seen > 2.5:
            track = UnknownTrack(track_id=key, bbox=body_bbox, first_seen=now, last_seen=now, tracker_id=tracker_id)
            self._unknown_tracks[key] = track
        else:
            track.bbox = body_bbox
            track.last_seen = now
            track.hits += 1
            if tracker_id is not None:
                track.tracker_id = tracker_id
        return track

    def _prune_unknown_tracks(self, now: float, stale_seconds: int) -> None:
        for key, track in list(self._unknown_tracks.items()):
            if now - track.last_seen > stale_seconds:
                self._unknown_tracks.pop(key, None)
        for tracker_id, seen_at in list(self._body_tracker_seen_at.items()):
            if now - seen_at > 30.0:
                self._body_tracker_seen_at.pop(tracker_id, None)
                self._body_tracker_to_person.pop(tracker_id, None)

    @staticmethod
    def _xywh_to_xyxy(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x, y, w, h = box
        return (x, y, x + w, y + h)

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
                if target["status"] != "unauthorized_confirmed":
                    continue
                alert_type = "unauthorized"
                title = "检测到非授权人员"
                seconds = target.get("presenceSeconds", 0)
                detail = f"未登记人员已在画面中持续出现约 {seconds} 秒，请及时确认现场情况。"
                level = "critical"
            elif target["status"] == "focus_low":
                alert_type = "focus_low"
                title = "学员专注度偏低"
                evidence = target.get("attentionEvidence") or "low_face_score"
                seconds = target.get("evidenceSeconds", 0)
                evidence_label = {
                    "eyes_closed": "持续闭眼",
                    "looking_away": "持续转头/东张西望",
                    "looking_down": "持续低头",
                    "low_face_score": "多项注意力信号偏低",
                }.get(evidence, evidence)
                detail = f"{target['name']} 出现{evidence_label}约 {seconds} 秒，专注度偏低，建议关注课堂状态。"
            elif target["status"] == "face_not_visible":
                alert_type = "face_not_visible"
                title = "学员面部不可见"
                seconds = target.get("faceHiddenSeconds", 0)
                detail = f"{target['name']} 面部持续不可见约 {seconds} 秒，当前只能依据身体轨迹维持身份。"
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

            key = f"{alert_type}:{target['trackId']}"
            cooldown_seconds = {
                "unauthorized": 30,
                "focus_low": 60,
                "face_not_visible": 60,
                "leave": 60,
                "absence": 60,
            }.get(alert_type, 30)
            if now - self._cooldowns.get(key, 0) < cooldown_seconds:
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
        **metadata: Any,
    ) -> dict[str, Any]:
        target = {
            "trackId": track_id, "name": name, "role": role,
            "authorized": authorized, "focusScore": focus_score,
            "focusLevel": focus_level(focus_score) if focus_score is not None else None,
            "status": status, "bbox": bbox, "matchScore": match_score,
        }
        target.update({key: value for key, value in metadata.items() if value is not None})
        return target

    @staticmethod
    def _is_in_class_time(settings: Any) -> bool:
        if not getattr(settings, "class_schedule_enabled", False):
            return True

        def parse_minutes(value: str) -> int:
            hour, minute = value.split(":", 1)
            hour_value = int(hour)
            minute_value = int(minute)
            if not 0 <= hour_value <= 23 or not 0 <= minute_value <= 59:
                raise ValueError("invalid daily schedule time")
            return hour_value * 60 + minute_value

        try:
            start = parse_minutes(str(settings.class_start_time))
            end = parse_minutes(str(settings.class_end_time))
        except (AttributeError, ValueError):
            return True

        now_dt = datetime.now()
        current = now_dt.hour * 60 + now_dt.minute
        if start <= end:
            return start <= current <= end
        return current >= start or current <= end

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
        max_width = max(640, int(os.getenv("CLASSFOCUS_MAX_FRAME_WIDTH", "1920")))
        if frame.shape[1] > max_width:
            ratio = max_width / frame.shape[1]
            frame = cv2.resize(frame, (max_width, int(frame.shape[0] * ratio)))
        return frame

    # ---------- Level 1: supervision annotation ----------

    _STATUS_COLORS: dict[str, sv.Color] = {
        "normal": sv.Color(255, 197, 86),
        "focus_low": sv.Color(242, 188, 57),
        "identity_uncertain": sv.Color(120, 170, 255),
        "temporarily_unobservable": sv.Color(150, 150, 150),
        "face_not_visible": sv.Color(255, 165, 42),
        "unknown": sv.Color(255, 78, 78),
        "unknown_presence": sv.Color(255, 180, 80),
        "unauthorized_confirmed": sv.Color(255, 78, 78),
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
