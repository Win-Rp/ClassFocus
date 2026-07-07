from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from threading import Lock
from typing import Iterable

import cv2
import numpy as np

from insightface.app import FaceAnalysis

from .models import Person


_INSIGHTFACE_LOCK = Lock()
_ANALYZER: FaceAnalysis | None = None
_CACHED_CAMERA_MAP: list[dict[str, str]] = []
_CAMERA_MAP_TIMESTAMP = 0.0


def _names_match(a: str, b: str) -> bool:
    """Check if two camera names refer to the same device (case-insensitive substring)."""
    a_l = a.lower().strip()
    b_l = b.lower().strip()
    if a_l == b_l:
        return True
    return a_l in b_l or b_l in a_l


def _read_directshow_cameras() -> list[str]:
    """Enumerate DirectShow video devices via pygrabber.

    This returns camera names in the SAME order as OpenCV's CAP_DSHOW backend,
    avoiding the mismatch between WMI enumeration order and DirectShow order.
    """
    try:
        from pygrabber.dshow_graph import FilterGraph
        graph = FilterGraph()
        return list(graph.get_input_devices())
    except Exception:
        return []


def _read_windows_cameras() -> list[dict[str, str]]:
    """Get camera friendly names and USB device paths from WMI."""
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            (
                "Get-CimInstance Win32_PnPEntity | "
                "Where-Object { $_.PNPClass -eq 'Camera' -or $_.Service -eq 'usbvideo' } | "
                "Select-Object Name, DeviceID | ConvertTo-Csv -NoTypeInformation"
            ),
        ]
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        lines = completed.stdout.strip().splitlines()
        result: list[dict[str, str]] = []
        for line in lines[1:]:  # skip header
            parts = line.split('","')
            if len(parts) >= 2:
                name = parts[0].strip().strip('"')
                device_id = parts[1].strip().strip('"')
                result.append({"name": name, "device_path": device_id})
        return result
    except Exception:
        return []


def _read_windows_camera_labels() -> list[str]:
    """Legacy: return just camera names from WMI (kept for backward compat)."""
    return [cam["name"] for cam in _read_windows_cameras()]


def _get_camera_map() -> list[dict[str, str]]:
    global _CACHED_CAMERA_MAP, _CAMERA_MAP_TIMESTAMP
    import time as _time
    now = _time.time()
    if _CACHED_CAMERA_MAP and now - _CAMERA_MAP_TIMESTAMP < 30:
        return _CACHED_CAMERA_MAP

    # 1) Get DirectShow camera names (same order as OpenCV CAP_DSHOW)
    dshow_names = _read_directshow_cameras()

    # 2) Get WMI camera info (name + device_path) for stable identifiers
    wmi_cameras = _read_windows_cameras()

    result: list[dict[str, str]] = []

    if dshow_names:
        # Use DirectShow order - this matches OpenCV's CAP_DSHOW index order
        for idx, dshow_name in enumerate(dshow_names):
            # Verify this index actually works with OpenCV
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                continue
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                continue

            # Find matching WMI device path for stable identification
            device_path = ""
            for wmi_cam in wmi_cameras:
                if _names_match(dshow_name, wmi_cam["name"]):
                    device_path = wmi_cam["device_path"]
                    break

            # Use device_path as source if available (stable across sessions),
            # otherwise fall back to the DirectShow name
            source = device_path if device_path else dshow_name
            result.append({
                "label": dshow_name,
                "source": source,
                "device_index": str(idx),
            })
    else:
        # Fallback: old method using WMI labels (may have order mismatch)
        labels = _read_windows_camera_labels()
        for idx in range(10):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                continue
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                continue
            label = labels[idx] if idx < len(labels) else f"摄像头 {idx}"
            result.append({"label": label, "source": label, "device_index": str(idx)})

        if not result:
            for idx in range(10):
                cap = cv2.VideoCapture(idx)
                if not cap.isOpened():
                    cap.release()
                    continue
                ok, frame = cap.read()
                cap.release()
                if ok and frame is not None:
                    label = labels[idx] if idx < len(labels) else f"摄像头 {idx}"
                    result.append({"label": label, "source": label, "device_index": str(idx)})

    _CACHED_CAMERA_MAP = result
    _CAMERA_MAP_TIMESTAMP = now
    return result


def _get_analyzer() -> FaceAnalysis:
    global _ANALYZER
    if _ANALYZER is not None:
        return _ANALYZER

    with _INSIGHTFACE_LOCK:
        if _ANALYZER is not None:
            return _ANALYZER

        analyzer = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition", "landmark_3d_68"],
        )
        analyzer.prepare(ctx_id=-1, det_size=(320, 320))
        _ANALYZER = analyzer

    return _ANALYZER


@dataclass
class FaceMatch:
    person: Person | None
    similarity: float


class AvatarMatcher:
    def __init__(self) -> None:
        self._embeddings: dict[int, tuple[str, np.ndarray]] = {}

    def refresh(self, people: Iterable[Person], base_dir: Path) -> None:
        analyzer = _get_analyzer()
        active_ids: set[int] = set()
        for person in people:
            if not person.id or not person.avatar_path:
                continue
            avatar_file = base_dir / person.avatar_path.lstrip("/").replace("/", "\\")
            if not avatar_file.exists():
                active_ids.add(person.id)
                continue

            active_ids.add(person.id)
            avatar_key = f"{avatar_file.as_posix()}:{avatar_file.stat().st_mtime_ns}"
            cached = self._embeddings.get(person.id)
            if cached and cached[0] == avatar_key:
                continue

            image = cv2.imread(str(avatar_file))
            if image is None:
                continue

            faces = analyzer.get(image)
            if not faces:
                continue

            self._embeddings[person.id] = (avatar_key, faces[0].normed_embedding)

        stale_ids = [pid for pid in self._embeddings if pid not in active_ids]
        for pid in stale_ids:
            self._embeddings.pop(pid, None)

    def match(self, face_image: np.ndarray, people_by_id: dict[int, Person]) -> FaceMatch:
        analyzer = _get_analyzer()
        faces = analyzer.get(face_image)
        if not faces or not self._embeddings:
            return FaceMatch(person=None, similarity=0.0)

        query_embedding = faces[0].normed_embedding

        best_person: Person | None = None
        best_score = 0.0
        for pid, (_, embedding) in self._embeddings.items():
            person = people_by_id.get(pid)
            if person is None:
                continue
            similarity = float(np.dot(query_embedding, embedding))
            if similarity > best_score:
                best_score = similarity
                best_person = person

        if best_score < 0.22:
            return FaceMatch(person=None, similarity=best_score)
        return FaceMatch(person=best_person, similarity=best_score)


def detect_faces(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    analyzer = _get_analyzer()
    faces = analyzer.get(frame)
    results = [
        (
            max(0, int(face.bbox[0])),
            max(0, int(face.bbox[1])),
            int(face.bbox[2] - face.bbox[0]),
            int(face.bbox[3] - face.bbox[1]),
        )
        for face in faces
    ]
    return sorted(results, key=lambda item: item[0])


# ---------------------------------------------------------------------------
# Focus analysis: EAR (eye aspect ratio) + head pose estimation + multi-signal
# ---------------------------------------------------------------------------

# 68-point landmark indices for eyes (standard iBUG 68-point scheme)
_LEFT_EYE_68 = [36, 37, 38, 39, 40, 41]
_RIGHT_EYE_68 = [42, 43, 44, 45, 46, 47]

# Landmark indices used for PnP-based head pose estimation
# 30=nose tip, 8=chin, 36=left eye outer, 45=right eye outer,
# 48=left mouth corner, 54=right mouth corner
_HEAD_POSE_INDICES = [30, 8, 36, 45, 48, 54]

# Generic 3D face model points (adapted from dlib/OpenCV head pose examples)
_HEAD_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),           # Nose tip
    (0.0, -63.6, -12.5),       # Chin
    (-43.0, 36.0, 26.0),       # Left eye outer corner
    (43.0, 36.0, 26.0),        # Right eye outer corner
    (-28.0, -28.0, -15.0),     # Left mouth corner
    (28.0, -28.0, -15.0),      # Right mouth corner
], dtype=np.float64)


@dataclass
class FaceAttention:
    """Per-face attention signals extracted from landmarks."""
    ear_left: float
    ear_right: float
    yaw: float
    pitch: float
    roll: float
    has_face: bool


def _compute_ear(landmarks: np.ndarray, eye_indices: list[int]) -> float:
    """Compute Eye Aspect Ratio from 2D landmark points.

    EAR = (|p1-p5| + |p2-p4|) / (2 * |p0-p3|)
    Open eye  ~0.25-0.35, closed eye < 0.15
    """
    pts = landmarks[eye_indices].astype(np.float64)
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h_dist = np.linalg.norm(pts[0] - pts[3])
    if h_dist < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h_dist))


def _estimate_head_pose(landmark_3d_68: np.ndarray, frame_shape: tuple) -> dict[str, float]:
    """Estimate head yaw/pitch/roll (degrees) via solvePnP."""
    h, w = frame_shape[:2]
    # Use the 2D projection (x, y) of selected 3D landmarks as image points
    image_points = landmark_3d_68[_HEAD_POSE_INDICES, :2].astype(np.float64)

    # Approximate camera intrinsics (focal length ≈ image width)
    focal = w
    camera_matrix = np.array([
        [focal, 0.0, w / 2.0],
        [0.0, focal, h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        _HEAD_MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    rmat, _ = cv2.Rodrigues(rvec)
    # Decompose rotation matrix to Euler angles (ZYX intrinsic convention)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
        yaw = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
        yaw = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll = 0.0
    return {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)}


def analyze_face_attention(face_image: np.ndarray) -> FaceAttention:
    """Run face analysis on a cropped face image and extract attention signals.

    Returns EAR (left/right), head pose angles, and whether a face was detected.
    """
    analyzer = _get_analyzer()
    faces = analyzer.get(face_image)
    if not faces:
        return FaceAttention(0.0, 0.0, 0.0, 0.0, 0.0, has_face=False)

    f = faces[0]
    landmarks = getattr(f, "landmark_3d_68", None)
    if landmarks is None or landmarks.shape != (68, 3):
        # Landmark module unavailable – return neutral state
        return FaceAttention(0.22, 0.22, 0.0, 0.0, 0.0, has_face=True)

    ear_l = _compute_ear(landmarks, _LEFT_EYE_68)
    ear_r = _compute_ear(landmarks, _RIGHT_EYE_68)
    pose = _estimate_head_pose(landmarks, face_image.shape)

    return FaceAttention(
        ear_left=ear_l,
        ear_right=ear_r,
        yaw=pose["yaw"],
        pitch=pose["pitch"],
        roll=pose["roll"],
        has_face=True,
    )


def estimate_focus_score(
    frame_shape: tuple[int, int, int],
    bbox: tuple[int, int, int, int],
    attention: FaceAttention,
) -> float:
    """Multi-signal focus score (8-98).

    Signals & weights:
      Head pose (yaw/pitch)   35 pts  – looking away / looking down penalised
      Eye openness (EAR)      25 pts  – closed / drowsy eyes penalised
      Face position           15 pts  – centred in frame scores higher
      Face size               15 pts  – reasonable face area scores higher
      Base (face detected)     8 pts
    """
    height, width = frame_shape[:2]
    x, y, w, h = bbox

    # 1. Head pose score (0-35)
    yaw_dev = abs(attention.yaw)
    pitch_dev = abs(attention.pitch)
    yaw_penalty = max(0.0, yaw_dev - 15.0) / 30.0     # 0 ≤ yaw ≤ 15° → no penalty
    pitch_penalty = max(0.0, pitch_dev - 10.0) / 20.0  # 0 ≤ pitch ≤ 10° → no penalty
    pose_score = 35.0 * (1.0 - min(1.0, yaw_penalty * 0.6 + pitch_penalty * 0.4))

    # 2. EAR score (0-25): open ≈ 0.30, closed < 0.15
    avg_ear = (attention.ear_left + attention.ear_right) / 2.0
    ear_score = 25.0 * float(np.clip((avg_ear - 0.15) / 0.10, 0.0, 1.0))

    # 3. Position score (0-15)
    center_x = x + w / 2.0
    center_y = y + h / 2.0
    dist_x = abs(center_x - width / 2.0) / max(width / 2.0, 1.0)
    dist_y = abs(center_y - height / 2.0) / max(height / 2.0, 1.0)
    pos_score = max(0.0, 15.0 - (dist_x * 8.0 + dist_y * 7.0))

    # 4. Size score (0-15)
    face_ratio = (w * h) / max(1, width * height)
    size_score = min(15.0, face_ratio * 600.0)

    # 5. Base
    base = 8.0 if attention.has_face else 0.0

    total = base + pose_score + ear_score + pos_score + size_score
    return round(float(np.clip(total, 8.0, 98.0)), 1)


def focus_level(score: float) -> str:
    if score >= 80:
        return "high"
    if score >= 60:
        return "medium"
    return "low"


class FocusTracker:
    """Per-person EMA focus score tracker with sustained-low detection.

    Smooths raw per-frame scores via exponential moving average and only
    flags 'focus_low' after *sustained_low_frames* consecutive low readings,
    preventing momentary head turns from triggering false alerts.
    """

    def __init__(self, alpha: float = 0.35, sustained_low_frames: int = 3) -> None:
        self._ema: float | None = None
        self._alpha = alpha
        self._low_streak = 0
        self._sustained_threshold = sustained_low_frames

    def update(self, raw_score: float, focus_threshold: float) -> tuple[float, bool]:
        """Feed a raw score, return (smoothed_score, is_sustained_low)."""
        if self._ema is None:
            self._ema = raw_score
        else:
            self._ema = self._alpha * raw_score + (1.0 - self._alpha) * self._ema

        if self._ema < focus_threshold:
            self._low_streak += 1
        else:
            self._low_streak = 0

        return round(self._ema, 1), self._low_streak >= self._sustained_threshold

    def reset(self) -> None:
        self._ema = None
        self._low_streak = 0


def open_capture(source: str) -> cv2.VideoCapture:
    if not source.strip():
        return cv2.VideoCapture()

    if source.isdigit():
        return cv2.VideoCapture(int(source), cv2.CAP_DSHOW)

    cam_map = _get_camera_map()

    # 1) 精确匹配
    for entry in cam_map:
        if entry["source"] == source or entry["label"] == source:
            device_index = int(entry.get("device_index", 0))
            cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()

    # 2) 模糊匹配：保存的名称可能是设备名称的子串或反之
    source_lower = source.lower()
    for entry in cam_map:
        label_lower = entry["label"].lower()
        source_lower_cmp = entry["source"].lower()
        if (source_lower in label_lower or label_lower in source_lower
                or source_lower in source_lower_cmp or source_lower_cmp in source_lower):
            device_index = int(entry.get("device_index", 0))
            cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()

    return cv2.VideoCapture(source)


def _find_camera_index_by_label(label: str) -> int | None:
    cam_map = _get_camera_map()
    # 精确匹配
    for entry in cam_map:
        if entry["source"] == label or entry["label"] == label:
            return int(entry.get("device_index", 0))
    # 模糊匹配
    label_lower = label.lower()
    for entry in cam_map:
        entry_label = entry["label"].lower()
        entry_source = entry["source"].lower()
        if (label_lower in entry_label or entry_label in label_lower
                or label_lower in entry_source or entry_source in label_lower):
            return int(entry.get("device_index", 0))
    return None


def list_local_cameras() -> list[dict[str, str]]:
    return _get_camera_map()


def capture_snapshot(source: str) -> bytes | None:
    capture = open_capture(source)
    if not capture.isOpened():
        capture.release()
        return None

    frame_ok, frame = capture.read()
    capture.release()
    if not frame_ok or frame is None:
        return None

    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        return None
    return encoded.tobytes()
