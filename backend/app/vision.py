from __future__ import annotations

import ctypes
import logging
import os
import sys
from collections import deque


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

        # Prefer CUDA on the deployment server, but allow CPU fallback for
        # development machines unless CLASSFOCUS_REQUIRE_CUDA=1 is set.
        try:
            import onnxruntime as ort
            cuda_provider_available = "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            cuda_provider_available = False

        if os.getenv("CLASSFOCUS_REQUIRE_CUDA", "0") == "1" and not cuda_provider_available:
            try:
                raise RuntimeError("CUDAExecutionProvider is not available")
            except Exception as exc:
                raise RuntimeError(
                    "CLASSFOCUS_REQUIRE_CUDA=1 but onnxruntime-gpu CUDA provider "
                    "is unavailable. Check NVIDIA driver, CUDA/cuDNN packages, and "
                    "onnxruntime-gpu installation."
                ) from exc

        # 优先使用 GPU 加速，回退到 CPU
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ctx_id = int(os.getenv("CLASSFOCUS_FACE_DEVICE_ID", "0"))
        default_det_size = "960" if cuda_provider_available else "640"
        det_size = int(os.getenv("CLASSFOCUS_FACE_DET_SIZE", default_det_size))

        analyzer = FaceAnalysis(
            name="buffalo_l",
            providers=providers,
            allowed_modules=["detection", "recognition", "landmark_3d_68"],
        )
        analyzer.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
        _ANALYZER = analyzer

        # 输出实际使用的执行提供者（确认 GPU/CPU）
        logger = logging.getLogger("classfocus.vision")
        _log_provider_info(analyzer, logger)

    return _ANALYZER


@dataclass
class FaceMatch:
    person: Person | None
    similarity: float
    margin: float = 0.0
    ambiguous: bool = False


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
        self._threshold = float(os.getenv("CLASSFOCUS_FACE_MATCH_THRESHOLD", "0.42"))
        self._min_margin = float(os.getenv("CLASSFOCUS_FACE_MATCH_MARGIN", "0.06"))

    def refresh(self, people: Iterable[Person], base_dir: Path) -> None:
        analyzer = _get_analyzer()
        active_ids: set[int] = set()
        for person in people:
            if not person.id or not person.avatar_path:
                continue
            avatar_file = base_dir / Path(person.avatar_path.lstrip("/"))
            if not avatar_file.exists():
                active_ids.add(person.id)
                self._embeddings.pop(person.id, None)
                continue

            active_ids.add(person.id)
            avatar_key = f"{avatar_file.as_posix()}:{avatar_file.stat().st_mtime_ns}"
            cached = self._embeddings.get(person.id)
            if cached and cached[0] == avatar_key:
                continue

            image = cv2.imread(str(avatar_file))
            if image is None:
                self._embeddings.pop(person.id, None)
                continue

            faces = analyzer.get(image)
            if len(faces) != 1:
                self._embeddings.pop(person.id, None)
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

        candidates: list[tuple[float, Person]] = []
        for pid, (_, emb) in self._embeddings.items():
            person = people_by_id.get(pid)
            if person is None:
                continue
            similarity = float(np.dot(embedding, emb))
            candidates.append((similarity, person))

        if not candidates:
            return FaceMatch(person=None, similarity=0.0)

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_person = candidates[0]
        second_score = candidates[1][0] if len(candidates) > 1 else 0.0
        margin = best_score - second_score

        if best_score < self._threshold:
            return FaceMatch(person=None, similarity=best_score, margin=margin)
        if len(candidates) > 1 and margin < self._min_margin:
            return FaceMatch(person=None, similarity=best_score, margin=margin, ambiguous=True)
        return FaceMatch(person=best_person, similarity=best_score, margin=margin)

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
_YOLO_DEVICE: str | None = None


def _cuda_device_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _default_yolo_model_ref() -> str:
    configured = os.getenv("CLASSFOCUS_YOLO_MODEL")
    if configured:
        return configured

    # On the 5090 deployment server prefer a stronger model. On lightweight
    # local machines keep the repository's nano model to avoid surprise downloads.
    if _cuda_device_available():
        return "yolo11m.pt"

    local_model = Path(__file__).resolve().parent.parent / "yolo11n.pt"
    return str(local_model) if local_model.exists() else "yolo11n.pt"


def _get_yolo_device() -> str:
    global _YOLO_DEVICE
    if _YOLO_DEVICE is not None:
        return _YOLO_DEVICE
    configured = os.getenv("CLASSFOCUS_YOLO_DEVICE")
    if configured:
        _YOLO_DEVICE = configured
    else:
        _YOLO_DEVICE = "cuda:0" if _cuda_device_available() else "cpu"
    return _YOLO_DEVICE


def runtime_acceleration_status() -> dict[str, Any]:
    """Return lightweight provider/device diagnostics without loading models."""
    try:
        import onnxruntime as ort
        onnx_providers = list(ort.get_available_providers())
    except Exception as exc:
        onnx_providers = [f"unavailable: {exc}"]

    torch_cuda = False
    torch_device_name: str | None = None
    try:
        import torch
        torch_cuda = bool(torch.cuda.is_available())
        if torch_cuda:
            torch_device_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "onnxProviders": onnx_providers,
        "onnxCuda": "CUDAExecutionProvider" in onnx_providers,
        "torchCuda": torch_cuda,
        "torchDeviceName": torch_device_name,
        "yoloDevice": _get_yolo_device(),
        "cudaRequired": os.getenv("CLASSFOCUS_REQUIRE_CUDA", "0") == "1",
    }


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
        model_ref = _default_yolo_model_ref()
        model = YOLO(model_ref)
        _YOLO_MODEL = model
        logger = logging.getLogger("classfocus.vision")
        logger.info("✅ YOLO person detector loaded (%s) on %s", model_ref, _get_yolo_device())
        return model
    except Exception as exc:
        _YOLO_LOAD_ERROR = str(exc)
        logger = logging.getLogger("classfocus.vision")
        logger.warning("⚠️ YOLO model unavailable, falling back to HOG: %s", exc)
        return None


def detect_bodies(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect human bodies (including from behind / seated / sleeping).

    Priority: YOLOv11/engine → HOG fallback.
    Returns list of (x, y, w, h) bounding boxes.
    """
    yolo = _get_yolo()
    if yolo is not None:
        return _detect_bodies_yolo(frame, yolo)
    return _detect_bodies_hog(frame)


def _detect_bodies_yolo(frame: np.ndarray, model: Any) -> list[tuple[int, int, int, int]]:
    """YOLO-based person detection — handles all postures."""
    device = _get_yolo_device()
    conf = float(os.getenv("CLASSFOCUS_YOLO_CONF", "0.35"))
    use_half = device.startswith("cuda") and os.getenv("CLASSFOCUS_YOLO_HALF", "1") != "0"
    default_imgsz = "960" if device.startswith("cuda") else "640"
    imgsz = int(os.getenv("CLASSFOCUS_YOLO_IMGSZ", default_imgsz))
    try:
        results = model.predict(
            frame, classes=[0], verbose=False, conf=conf,
            device=device, half=use_half, imgsz=imgsz,
        )
    except TypeError:
        results = model(frame, classes=[0], verbose=False, conf=conf)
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
        return FaceAttention(0.0, 0.0, 0.0, 0.0, 0.0, has_face=False)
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
    """Estimate attention from face-only signals.

    The old implementation penalized face position and face size, which made
    back-row/edge-seat students look "less focused" even when they were facing
    forward. This score intentionally uses only attention evidence:
    head yaw/pitch and eye openness. Temporal gating happens in
    AttentionStateTracker, so a single blink or short glance is not an alert.
    """
    _ = frame_shape, bbox  # kept for API compatibility with older callers
    if not attention.has_face:
        return 55.0

    yaw_dev = abs(attention.yaw)
    pitch_dev = abs(attention.pitch)
    avg_ear = (attention.ear_left + attention.ear_right) / 2.0

    def ramp(value: float, start: float, end: float) -> float:
        return float(np.clip((value - start) / max(end - start, 1e-6), 0.0, 1.0))

    yaw_penalty = ramp(yaw_dev, 24.0, 50.0) * 42.0
    pitch_penalty = ramp(pitch_dev, 24.0, 48.0) * 38.0

    if avg_ear >= 0.20:
        eye_penalty = 0.0
    elif avg_ear >= 0.16:
        eye_penalty = ramp(0.20 - avg_ear, 0.0, 0.04) * 22.0
    else:
        eye_penalty = 38.0 + ramp(0.16 - avg_ear, 0.0, 0.06) * 17.0

    total = 92.0 - yaw_penalty - pitch_penalty - eye_penalty

    if yaw_dev < 14.0 and pitch_dev < 14.0 and avg_ear >= 0.22:
        total += 4.0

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
    """Neutral placeholder score when body is visible but face is not.

    A hidden face is an observability problem, not proof of low focus. The
    analysis engine now uses a dedicated face-hidden timer and does not feed
    this value into low-focus detection.
    """
    _ = body_bbox, frame_shape
    return 62.0


@dataclass
class AttentionDecision:
    focus_score: float
    is_low: bool
    evidence: str | None
    evidence_seconds: float


class AttentionStateTracker:
    """Time-based anti-false-positive state machine per student.

    It separates observable behavior from final alerting:
    - looking away/down and closed eyes are evidence labels;
    - only sustained evidence becomes focus_low;
    - face hidden is tracked separately and never becomes low focus by itself.
    """

    def __init__(self, alpha: float = 0.25) -> None:
        self._ema: float | None = None
        self._alpha = alpha
        self._evidence: str | None = None
        self._evidence_since: float | None = None
        self._normal_since: float | None = None
        self._face_hidden_since: float | None = None
        self._pose_samples: deque[tuple[float, float]] = deque(maxlen=12)
        self._baseline_yaw = 0.0
        self._baseline_pitch = 0.0
        self._pose_calibrated = False
        self._pose_calibration_started_at: float | None = None

    @property
    def current_score(self) -> float | None:
        return round(self._ema, 1) if self._ema is not None else None

    @property
    def face_hidden_since(self) -> float | None:
        return self._face_hidden_since

    @property
    def pose_calibrated(self) -> bool:
        return self._pose_calibrated

    def normalize_attention(self, attention: FaceAttention, *, now: float) -> FaceAttention:
        """Remove the student's small, stable camera/seat pose offset.

        Only near-forward, open-eye samples participate. Large turns and clear
        downward poses are deliberately excluded so inattentive behavior cannot
        become the learned baseline.
        """
        if not attention.has_face:
            return attention

        avg_ear = (attention.ear_left + attention.ear_right) / 2.0
        if not self._pose_calibrated:
            if avg_ear >= 0.18 and abs(attention.yaw) <= 30.0 and abs(attention.pitch) <= 20.0:
                if self._pose_calibration_started_at is None:
                    self._pose_calibration_started_at = now
                self._pose_samples.append((attention.yaw, attention.pitch))
            else:
                self._pose_samples.clear()
                self._pose_calibration_started_at = None
            calibration_elapsed = (
                now - self._pose_calibration_started_at
                if self._pose_calibration_started_at is not None
                else 0.0
            )
            if len(self._pose_samples) >= self._pose_samples.maxlen and calibration_elapsed >= 8.0:
                samples = np.asarray(self._pose_samples, dtype=np.float32)
                self._baseline_yaw = float(np.clip(np.median(samples[:, 0]), -20.0, 20.0))
                self._baseline_pitch = float(np.clip(np.median(samples[:, 1]), -12.0, 12.0))
                self._pose_calibrated = True
        else:
            relative_yaw = attention.yaw - self._baseline_yaw
            relative_pitch = attention.pitch - self._baseline_pitch
            if avg_ear >= 0.18 and abs(relative_yaw) <= 10.0 and abs(relative_pitch) <= 8.0:
                adapt = 0.01
                self._baseline_yaw = float(np.clip(
                    (1.0 - adapt) * self._baseline_yaw + adapt * attention.yaw, -20.0, 20.0,
                ))
                self._baseline_pitch = float(np.clip(
                    (1.0 - adapt) * self._baseline_pitch + adapt * attention.pitch, -12.0, 12.0,
                ))

        return FaceAttention(
            ear_left=attention.ear_left,
            ear_right=attention.ear_right,
            yaw=attention.yaw - self._baseline_yaw,
            pitch=attention.pitch - self._baseline_pitch,
            roll=attention.roll,
            has_face=attention.has_face,
        )

    def update_face(
        self,
        raw_score: float,
        focus_threshold: float,
        attention: FaceAttention,
        *,
        now: float,
        low_duration_seconds: int,
        allow_alert: bool = True,
    ) -> AttentionDecision:
        self._face_hidden_since = None
        if self._ema is None:
            self._ema = raw_score
        else:
            self._ema = self._alpha * raw_score + (1.0 - self._alpha) * self._ema

        if not allow_alert:
            self._evidence = None
            self._evidence_since = None
            self._normal_since = now
            return AttentionDecision(round(self._ema, 1), False, None, 0.0)

        evidence = self._dominant_evidence(raw_score, focus_threshold, attention)
        if evidence is None:
            if self._normal_since is None:
                self._normal_since = now
            if now - self._normal_since >= 2.0:
                self._evidence = None
                self._evidence_since = None
            return AttentionDecision(round(self._ema, 1), False, None, 0.0)

        self._normal_since = None
        if evidence != self._evidence:
            self._evidence = evidence
            self._evidence_since = now

        evidence_since = self._evidence_since if self._evidence_since is not None else now
        elapsed = now - evidence_since
        required = self._required_seconds(evidence, low_duration_seconds)
        return AttentionDecision(
            focus_score=round(self._ema, 1),
            is_low=elapsed >= required,
            evidence=evidence,
            evidence_seconds=round(elapsed, 1),
        )

    def update_face_hidden(self, *, now: float, grace_seconds: int) -> tuple[str, float]:
        self._evidence = None
        self._evidence_since = None
        self._normal_since = None
        if not self._pose_calibrated:
            self._pose_samples.clear()
            self._pose_calibration_started_at = None
        if self._face_hidden_since is None:
            self._face_hidden_since = now
        elapsed = now - self._face_hidden_since
        if elapsed >= grace_seconds:
            return "face_not_visible", round(elapsed, 1)
        return "temporarily_unobservable", round(elapsed, 1)

    def reset(self) -> None:
        self._ema = None
        self._evidence = None
        self._evidence_since = None
        self._normal_since = None
        self._face_hidden_since = None
        if not self._pose_calibrated:
            self._pose_samples.clear()
            self._pose_calibration_started_at = None

    @staticmethod
    def _dominant_evidence(
        raw_score: float,
        focus_threshold: float,
        attention: FaceAttention,
    ) -> str | None:
        avg_ear = (attention.ear_left + attention.ear_right) / 2.0
        yaw_dev = abs(attention.yaw)
        pitch_dev = abs(attention.pitch)

        if avg_ear < 0.145:
            return "eyes_closed"
        if yaw_dev >= 36.0:
            return "looking_away"
        if pitch_dev >= 34.0:
            return "looking_down"
        if raw_score < focus_threshold:
            return "low_face_score"
        return None

    @staticmethod
    def _required_seconds(evidence: str, low_duration_seconds: int) -> float:
        base = max(8.0, float(low_duration_seconds))
        if evidence == "eyes_closed":
            return max(8.0, base * 0.6)
        if evidence == "looking_away":
            return max(12.0, base * 0.75)
        if evidence == "looking_down":
            return max(18.0, base)
        return base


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
        cap = None
        if os.getenv("CLASSFOCUS_OPENCV_HW_ACCEL", "1") != "0":
            hw_accel_prop = getattr(cv2, "CAP_PROP_HW_ACCELERATION", None)
            hw_accel_any = getattr(cv2, "VIDEO_ACCELERATION_ANY", None)
            if hw_accel_prop is not None and hw_accel_any is not None:
                try:
                    cap = cv2.VideoCapture(
                        source,
                        cv2.CAP_FFMPEG,
                        [int(hw_accel_prop), int(hw_accel_any)],
                    )
                except (TypeError, cv2.error):
                    cap = None
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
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
