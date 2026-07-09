from __future__ import annotations

import ctypes
import logging
import os
import sys


def _preload_cuda_libs():
    """在 Linux 上预加载 pip 安装的 NVIDIA CUDA 库，确保 onnxruntime 能找到它们。"""
    if not sys.platform.startswith("linux"):
        return

    lib_dirs = []
    for pkg in ("cudnn", "cublas", "cuda_nvrtc", "cuda_runtime"):
        try:
            mod = __import__(f"nvidia.{pkg}", fromlist=["__path__"])
            if hasattr(mod, "__path__") and mod.__path__:
                lib_dir = os.path.join(mod.__path__[0], "lib")
            elif hasattr(mod, "__file__") and mod.__file__:
                lib_dir = os.path.join(os.path.dirname(mod.__file__), "lib")
            else:
                continue
            if os.path.isdir(lib_dir):
                lib_dirs.append(lib_dir)
        except (ImportError, AttributeError):
            pass

    # 更新 LD_LIBRARY_PATH 供后续子进程使用
    if lib_dirs:
        current = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + (":" + current if current else "")

    # 预加载关键库（解决 onnxruntime 启动时找不到 libcudnn.so.9 的问题）
    for lib_name in ("libcudnn.so.9", "libcublas.so.12", "libcublasLt.so.12"):
        for lib_dir in lib_dirs:
            lib_path = os.path.join(lib_dir, lib_name)
            if os.path.exists(lib_path):
                try:
                    ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


_preload_cuda_libs()

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Iterable

import cv2
import numpy as np

from insightface.app import FaceAnalysis

from .models import Person


_INSIGHTFACE_LOCK = Lock()
_ANALYZER: FaceAnalysis | None = None
_PROVIDER_INFO_PRINTED = False  # 避免重复打印


def _log_provider_info(analyzer: FaceAnalysis, logger: logging.Logger) -> None:
    """输出每个模型 session 实际使用的执行提供者信息。"""
    global _PROVIDER_INFO_PRINTED
    if _PROVIDER_INFO_PRINTED:
        return
    _PROVIDER_INFO_PRINTED = True

    using_cuda = False
    print("\n" + "=" * 60)
    print("[ClassFocus] 人脸分析引擎初始化完成")
    print("=" * 60)

    # 检查所有模型 session（analyzer.models 包含模型包装器对象）
    models = getattr(analyzer, "models", {})
    if isinstance(models, dict):
        for model_name, model_wrapper in models.items():
            try:
                # 每个模型包装器有 .session 属性（onnxruntime.InferenceSession）
                session = getattr(model_wrapper, "session", None)
                if session is not None:
                    providers = session.get_providers()
                    is_cuda = "CUDAExecutionProvider" in providers
                    if is_cuda:
                        using_cuda = True
                    icon = "✅ GPU" if is_cuda else "⚠️ CPU"
                    print(f"  {icon}  {model_name} ({type(model_wrapper).__name__}): {providers}")
                    if is_cuda:
                        logger.info("✅ %s 使用 GPU 加速 (CUDA)", model_name)
                    else:
                        logger.warning("⚠️ %s 使用 CPU 计算 (Providers: %s)", model_name, providers)
                else:
                    print(f"  ❓ {model_name}: 无 session 属性")
            except Exception as e:
                print(f"  ❓ {model_name}: 无法获取 provider 信息 ({e})")
    else:
        # 回退：检查 analyzer.session（检测模型）
        try:
            providers = analyzer.session.get_providers()
            using_cuda = "CUDAExecutionProvider" in providers
            icon = "✅ GPU" if using_cuda else "⚠️ CPU"
            print(f"  {icon}  detection: {providers}")
        except Exception:
            print("  ❓ 无法获取 provider 信息")

    print("=" * 60)
    if using_cuda:
        print("[ClassFocus] 🎉 人脸分析引擎使用 GPU 加速 (CUDA)")
        logger.info("✅ 人脸分析引擎使用 GPU 加速 (CUDAExecutionProvider)")
    else:
        print("[ClassFocus] ⚠️ 人脸分析引擎使用 CPU 计算")
        logger.warning("⚠️ 人脸分析引擎使用 CPU 计算")
    print("=" * 60 + "\n")


def _get_analyzer() -> FaceAnalysis:
    global _ANALYZER
    if _ANALYZER is not None:
        return _ANALYZER

    with _INSIGHTFACE_LOCK:
        if _ANALYZER is not None:
            return _ANALYZER

        # 优先使用 GPU 加速，回退到 CPU
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ctx_id = 0  # GPU 设备 ID，0 表示第一张 GPU

        analyzer = FaceAnalysis(
            name="buffalo_l",
            providers=providers,
            allowed_modules=["detection", "recognition", "landmark_3d_68"],
        )
        analyzer.prepare(ctx_id=ctx_id, det_size=(320, 320))
        _ANALYZER = analyzer

        # 输出实际使用的执行提供者（确认 GPU/CPU）
        logger = logging.getLogger("classfocus.vision")
        _log_provider_info(analyzer, logger)

    return _ANALYZER


@dataclass
class FaceMatch:
    person: Person | None
    similarity: float


@dataclass
class FaceInfo:
    """Single-call face detection result: bbox + embedding + landmarks."""
    bbox: tuple[int, int, int, int]
    embedding: np.ndarray | None
    landmarks: np.ndarray | None
    det_score: float


class AvatarMatcher:
    def __init__(self) -> None:
        self._embeddings: dict[int, tuple[str, np.ndarray]] = {}

    def refresh(self, people: Iterable[Person], base_dir: Path) -> None:
        analyzer = _get_analyzer()
        active_ids: set[int] = set()
        for person in people:
            if not person.id or not person.avatar_path:
                continue
            avatar_file = base_dir / Path(person.avatar_path.lstrip("/"))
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

    def has_embeddings(self) -> bool:
        return len(self._embeddings) > 0

    def match_embedding(self, embedding: np.ndarray | None, people_by_id: dict[int, Person]) -> FaceMatch:
        """Match a pre-computed embedding against avatar DB (no analyzer call)."""
        if embedding is None or not self._embeddings:
            return FaceMatch(person=None, similarity=0.0)
        best_person: Person | None = None
        best_score = 0.0
        for pid, (_, emb) in self._embeddings.items():
            person = people_by_id.get(pid)
            if person is None:
                continue
            similarity = float(np.dot(embedding, emb))
            if similarity > best_score:
                best_score = similarity
                best_person = person
        if best_score < 0.22:
            return FaceMatch(person=None, similarity=best_score)
        return FaceMatch(person=best_person, similarity=best_score)

    def match(self, face_image: np.ndarray, people_by_id: dict[int, Person]) -> FaceMatch:
        analyzer = _get_analyzer()
        faces = analyzer.get(face_image)
        if not faces or not self._embeddings:
            return FaceMatch(person=None, similarity=0.0)
        return self.match_embedding(faces[0].normed_embedding, people_by_id)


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


def detect_faces_full(frame: np.ndarray) -> list[FaceInfo]:
    """Single analyzer.get() returning bbox + embedding + landmarks for all faces.

    Replaces the old pattern of calling analyzer.get() 3 times per face
    (1x detection + 1x recognition + 1x landmarks). Now ONE call total.
    """
    analyzer = _get_analyzer()
    faces = analyzer.get(frame)
    results = [
        FaceInfo(
            bbox=(
                max(0, int(face.bbox[0])),
                max(0, int(face.bbox[1])),
                int(face.bbox[2] - face.bbox[0]),
                int(face.bbox[3] - face.bbox[1]),
            ),
            embedding=getattr(face, "normed_embedding", None),
            landmarks=getattr(face, "landmark_3d_68", None),
            det_score=float(getattr(face, "det_score", 0.0)),
        )
        for face in faces
    ]
    return sorted(results, key=lambda f: f.bbox[0])


# ---------------------------------------------------------------------------
# Body detection: YOLO person detector (with HOG fallback)
# ---------------------------------------------------------------------------

_HOG_DESCRIPTOR: cv2.HOGDescriptor | None = None
_YOLO_MODEL: Any = None  # ultralytics YOLO model (lazy load)
_YOLO_LOAD_ERROR: str | None = None  # track why YOLO failed to load


def _get_hog() -> cv2.HOGDescriptor:
    global _HOG_DESCRIPTOR
    if _HOG_DESCRIPTOR is not None:
        return _HOG_DESCRIPTOR
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    _HOG_DESCRIPTOR = hog
    return hog


def _get_yolo() -> Any | None:
    """Lazy-load YOLO model for person detection. Returns None on failure."""
    global _YOLO_MODEL, _YOLO_LOAD_ERROR
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL
    if _YOLO_LOAD_ERROR is not None:
        return None
    try:
        from ultralytics import YOLO
        model = YOLO("yolo11n.pt")
        _YOLO_MODEL = model
        logger = logging.getLogger("classfocus.vision")
        logger.info("✅ YOLO person detector loaded (yolo11n.pt)")
        return model
    except Exception as exc:
        _YOLO_LOAD_ERROR = str(exc)
        logger = logging.getLogger("classfocus.vision")
        logger.warning("⚠️ YOLO model unavailable, falling back to HOG: %s", exc)
        return None


def detect_bodies(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect human bodies (including from behind / seated / sleeping).

    Priority: YOLOv11 nano → HOG fallback.
    Returns list of (x, y, w, h) bounding boxes.
    """
    yolo = _get_yolo()
    if yolo is not None:
        return _detect_bodies_yolo(frame, yolo)
    return _detect_bodies_hog(frame)


def _detect_bodies_yolo(frame: np.ndarray, model: Any) -> list[tuple[int, int, int, int]]:
    """YOLO-based person detection — handles all postures."""
    results = model(frame, classes=[0], verbose=False, conf=0.35)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []
    xywh = boxes.xywh.cpu().numpy()
    h, w = frame.shape[:2]
    out = []
    for cx, cy, bw, bh in xywh:
        x = max(0, int(cx - bw / 2))
        y = max(0, int(cy - bh / 2))
        bw_i = min(int(bw), w - x)
        bh_i = min(int(bh), h - y)
        if bw_i * bh_i < 2000:
            continue
        out.append((x, y, bw_i, bh_i))
    return out


def _detect_bodies_hog(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """HOG-based body detection (legacy fallback)."""
    h, w = frame.shape[:2]
    scale = 1.0
    if w > 640:
        scale = 640.0 / w
        small = cv2.resize(frame, (640, int(h * scale)))
    else:
        small = frame

    hog = _get_hog()
    rects, _ = hog.detectMultiScale(
        small, winStride=(8, 8), padding=(4, 4), scale=1.05,
    )
    if rects is None or len(rects) == 0:
        return []

    results = []
    for rx, ry, rw, rh in rects:
        ow = int(rw / scale)
        oh = int(rh / scale)
        if ow * oh < 2000:
            continue
        results.append((int(rx / scale), int(ry / scale), ow, oh))
    return results


def expand_face_to_body(
    face_bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    """Estimate body region from face bbox (expand downward & sideways)."""
    fx, fy, fw, fh = face_bbox
    h, w = frame_shape[:2]
    cx = fx + fw // 2
    bw = int(fw * 2.2)
    bh = int(fh * 4.0)
    bx = max(0, cx - bw // 2)
    by = max(0, fy - int(fh * 0.3))
    bx2 = min(w, bx + bw)
    by2 = min(h, by + bh)
    return (bx, by, bx2 - bx, by2 - by)


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute IoU between two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = box_a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = box_b
    bx2, by2 = bx1 + bw, by1 + bh
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1)


def associate_faces_to_bodies(
    faces: list[FaceInfo],
    bodies: list[tuple[int, int, int, int]],
) -> list[tuple[FaceInfo | None, tuple[int, int, int, int] | None]]:
    """Associate faces with bodies. Returns (face|None, body|None) pairs."""
    if not faces and not bodies:
        return []
    matched_bodies: set[int] = set()
    pairs: list[tuple[FaceInfo | None, tuple[int, int, int, int] | None]] = []

    for face in faces:
        best_bi = -1
        best_iou = 0.0
        for bi, body in enumerate(bodies):
            if bi in matched_bodies:
                continue
            fx, fy, fw, fh = face.bbox
            fcx = fx + fw / 2
            fcy = fy + fh / 2
            bx, by, bw, bh = body
            # Face center inside body? Or decent IoU?
            if bx <= fcx <= bx + bw and by <= fcy <= by + bh:
                iou = _iou(face.bbox, body)
                if iou >= best_iou:
                    best_iou = iou
                    best_bi = bi
            elif best_bi < 0:
                iou = _iou(face.bbox, body)
                if iou > 0.01 and iou >= best_iou:
                    best_iou = iou
                    best_bi = bi
        if best_bi >= 0:
            matched_bodies.add(best_bi)
            pairs.append((face, bodies[best_bi]))
        else:
            pairs.append((face, None))

    for bi, body in enumerate(bodies):
        if bi not in matched_bodies:
            pairs.append((None, body))
    return pairs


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
    return analyze_face_attention_from_landmarks(landmarks, face_image.shape)


def analyze_face_attention_from_landmarks(
    landmarks: np.ndarray | None,
    frame_shape: tuple[int, ...],
) -> FaceAttention:
    """Extract attention from pre-computed landmarks (no analyzer call)."""
    if landmarks is None or landmarks.shape != (68, 3):
        return FaceAttention(0.22, 0.22, 0.0, 0.0, 0.0, has_face=True)
    ear_l = _compute_ear(landmarks, _LEFT_EYE_68)
    ear_r = _compute_ear(landmarks, _RIGHT_EYE_68)
    pose = _estimate_head_pose(landmarks, frame_shape)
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

    Per-component signals & weights:
      Head pose (yaw/pitch)   35 pts  – looking away / looking down penalised
      Eye openness (EAR)      25 pts  – closed / drowsy eyes penalised
      Face position           15 pts  – centred in frame scores higher
      Face size               15 pts  – reasonable face area scores higher
      Base (face detected)     8 pts

    Global attention penalties (applied after per-component sum):
      Looking away/down  ×(1 − pose_penalty×0.4)
        – Ensures that significant head deviation alone (yaw > 15° or pitch > 10°)
          can push the score below the default threshold of 60.
      Closed eyes        ×0.6
        – Ensures that drowsiness (EAR < 0.15) alone triggers low focus,
          regardless of head pose or position.
    """
    height, width = frame_shape[:2]
    x, y, w, h = bbox

    # 1. Head pose score (0-35)
    yaw_dev = abs(attention.yaw)
    pitch_dev = abs(attention.pitch)
    yaw_penalty = max(0.0, yaw_dev - 15.0) / 30.0     # 0 ≤ yaw ≤ 15° → no penalty
    pitch_penalty = max(0.0, pitch_dev - 10.0) / 20.0  # 0 ≤ pitch ≤ 10° → no penalty
    pose_penalty = min(1.0, yaw_penalty * 0.6 + pitch_penalty * 0.4)
    pose_score = 35.0 * (1.0 - pose_penalty)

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

    # ── Global attention penalties ──────────────────────────────────────
    # Single abnormal signal now has enough impact to push the score below
    # the default focus_threshold (60), so that looking away OR closed eyes
    # OR extreme head pitch alone triggers a low-focus alert.

    # Head-pose global penalty: looking away / looking down reduces all
    # signal contributions, not just the pose component.
    if pose_penalty > 0:
        total *= (1.0 - pose_penalty * 0.4)

    # Closed-eyes global penalty: drowsiness is a strong negative signal
    # that overrides other positive signals (position, size, etc.).
    if avg_ear < 0.15:
        total *= 0.6

    return round(float(np.clip(total, 8.0, 98.0)), 1)


def focus_level(score: float) -> str:
    if score >= 80:
        return "high"
    if score >= 60:
        return "medium"
    return "low"


def estimate_focus_score_no_face(
    body_bbox: tuple[int, int, int, int] | None,
    frame_shape: tuple[int, ...],
) -> float:
    """Focus score when a person's body is visible but face is not.

    Looking down / back-turned / face occluded are all low-attention signals.
    Returns a low score (10-25) that increases sustained_low streaks.
    """
    base = 12.0  # Very low base — face not visible is a strong negative signal
    if body_bbox is not None:
        # Body still in frame — person is present but inattentive
        x, y, w, h = body_bbox
        height, width = frame_shape[:2]
        body_ratio = (w * h) / max(1, width * height)
        # Larger body = closer = more confident the person is there
        size_bonus = min(8.0, body_ratio * 400.0)
        return round(float(np.clip(base + size_bonus, 10.0, 25.0)), 1)
    # No body detected either — shouldn't reach here normally
    return 5.0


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
    """Open a video capture from a URL string, digit index, or device path.

    Supports RTSP, HTTP, and local V4L2 sources on Linux.
    Uses FFMPEG backend for network streams with minimal buffer for low latency.
    """
    if not source.strip():
        return cv2.VideoCapture()

    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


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
