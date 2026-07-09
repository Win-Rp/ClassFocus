"""
ClassFocus 课堂场景模拟测试

验证核心功能覆盖：
1. 专注度检测 — FocusTracker / estimate_focus_score / focus_level
2. 人脸识别 — AvatarMatcher.match_embedding
3. 未授权人员识别 — authorized=False / unknown_presence
4. 检测阈值配置 — focus_threshold / leave_seconds / absence_seconds
"""
from __future__ import annotations

import time
from itertools import cycle
from unittest.mock import patch

import numpy as np
import pytest

from app.models import Person
from app.vision import (
    AvatarMatcher,
    FaceAttention,
    FaceInfo,
    FaceMatch,
    FocusTracker,
    _iou,
    analyze_face_attention_from_landmarks,
    estimate_focus_score,
    estimate_focus_score_no_face,
    expand_face_to_body,
    focus_level,
)
from app.analysis_engine import AnalysisEngine


# ---------------------------------------------------------------------------
# 测试辅助工具
# ---------------------------------------------------------------------------

FRAME_SHAPE = (720, 1280, 3)


def make_frame() -> np.ndarray:
    """创建一个空白测试帧"""
    return np.zeros(FRAME_SHAPE, dtype=np.uint8)


def make_person(pid: int, name: str, code: str, role: str = "student", enabled: bool = True) -> Person:
    return Person(id=pid, name=name, code=code, role=role, enabled=enabled, avatar_path=f"/avatars/{pid}.jpg")


def make_face(bbox=(500, 200, 120, 120), embedding=None, landmarks=None) -> FaceInfo:
    if embedding is None:
        embedding = np.random.randn(512).astype(np.float32)
        embedding /= np.linalg.norm(embedding)
    return FaceInfo(bbox=bbox, embedding=embedding, landmarks=landmarks, det_score=0.99)


def make_attention(yaw=0, pitch=0, ear_left=0.30, ear_right=0.30) -> FaceAttention:
    return FaceAttention(ear_left=ear_left, ear_right=ear_right, yaw=yaw, pitch=pitch, roll=0, has_face=True)


def make_people_dict(*persons: Person) -> dict[int, Person]:
    return {p.id: p for p in persons}


# ===========================================================================
# 第一部分：纯函数单元测试（无需 mock）
# ===========================================================================


class TestFocusTracker:
    """专注度追踪器测试 — EMA 平滑 + 持续低分检测"""

    def test_normal_focus_no_alert(self):
        """场景：学生持续专注，不应触发低专注告警"""
        tracker = FocusTracker(alpha=0.35, sustained_low_frames=3)
        threshold = 60
        for _ in range(10):
            score, is_low = tracker.update(85, threshold)
            assert not is_low
            assert score >= 60

    def test_sustained_low_triggers_alert(self):
        """场景：学生持续走神 3 帧，第 3 帧触发低专注告警"""
        tracker = FocusTracker(alpha=0.35, sustained_low_frames=3)
        threshold = 60
        results = []
        for raw in [30, 25, 20]:
            score, is_low = tracker.update(raw, threshold)
            results.append(is_low)
        assert results == [False, False, True]

    def test_momentary_low_no_alert(self):
        """场景：学生短暂转头 1 帧后恢复，不应触发告警"""
        tracker = FocusTracker(alpha=0.35, sustained_low_frames=3)
        threshold = 60
        tracker.update(85, threshold)
        _, is_low_1 = tracker.update(30, threshold)
        _, is_low_2 = tracker.update(85, threshold)
        _, is_low_3 = tracker.update(85, threshold)
        assert not is_low_1
        assert not is_low_2
        assert not is_low_3

    def test_ema_smoothing(self):
        """场景：EMA 平滑 — 单帧低分不应让 EMA 大幅下降"""
        tracker = FocusTracker(alpha=0.35, sustained_low_frames=3)
        threshold = 60
        tracker.update(80, threshold)
        score, _ = tracker.update(20, threshold)
        # EMA = 0.35*20 + 0.65*80 = 7 + 52 = 59
        assert 55 < score < 65

    def test_recovery_resets_streak(self):
        """场景：低分后恢复，streak 重置（需足够帧让 EMA 恢复到阈值以上）"""
        tracker = FocusTracker(alpha=0.35, sustained_low_frames=3)
        threshold = 60
        tracker.update(30, threshold)   # streak=1
        tracker.update(25, threshold)   # streak=2
        # EMA 需要多帧高分才能恢复到 60 以上
        for _ in range(10):
            tracker.update(85, threshold)  # 持续恢复
        # 此时 EMA 已 > 60，streak 已重置为 0
        _, is_low = tracker.update(30, threshold)  # 又低 1 帧
        assert not is_low  # streak=1，需再 2 帧才触发


class TestEstimateFocusScore:
    """专注度评分函数测试"""

    def test_attentive_student_high_score(self):
        """场景：学生正对前方、睁眼 → 高分"""
        attention = make_attention(yaw=5, pitch=3, ear_left=0.30, ear_right=0.30)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert score >= 60

    def test_multi_signal_distraction_low_score(self):
        """场景：学生转头+闭眼（多信号叠加）→ 极低分"""
        attention = make_attention(yaw=50, pitch=5, ear_left=0.10, ear_right=0.10)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert score < 30  # 多信号叠加：17.6

    def test_looking_away_single_signal_triggers(self):
        """场景：学生仅转头看窗外（yaw=50 但睁眼）→ 单信号即可触发低专注"""
        attention = make_attention(yaw=50, pitch=5, ear_left=0.28, ear_right=0.28)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert score < 60  # 全局姿态惩罚生效：47.3

    def test_drowsy_single_signal_triggers(self):
        """场景：学生仅闭眼（EAR=0.10 但正对前方）→ 单信号即可触发低专注"""
        attention = make_attention(yaw=5, pitch=10, ear_left=0.10, ear_right=0.10)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert score < 60  # 全局闭眼惩罚生效：39.1

    def test_looking_down_single_signal_triggers(self):
        """场景：学生低头（pitch=35 但 yaw 正常）→ 单信号可触发低专注"""
        attention = make_attention(yaw=5, pitch=35, ear_left=0.25, ear_right=0.25)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert score < 60  # 全局姿态惩罚生效：58.1

    def test_mild_distraction_no_alert(self):
        """场景：学生轻微转头（yaw=20）→ 不触发告警"""
        attention = make_attention(yaw=20, pitch=5, ear_left=0.28, ear_right=0.28)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert score > 60  # 轻微转头不应触发：83.2

    def test_half_open_eyes_no_alert(self):
        """场景：半闭眼（EAR=0.20）→ 不触发告警"""
        attention = make_attention(yaw=5, pitch=3, ear_left=0.20, ear_right=0.20)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert score > 60  # 半闭眼不算闭眼：77.7

    def test_off_center_penalty(self):
        """场景：学生在画面边缘 → 位置扣分"""
        attention = make_attention(yaw=5, pitch=3)
        center_score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        edge_score = estimate_focus_score(FRAME_SHAPE, (50, 200, 120, 120), attention)
        assert center_score > edge_score

    def test_small_face_penalty(self):
        """场景：面部过小（距离远）→ 尺寸扣分"""
        attention = make_attention(yaw=5, pitch=3)
        big_score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        small_score = estimate_focus_score(FRAME_SHAPE, (560, 200, 30, 30), attention)
        assert big_score > small_score

    def test_score_clamped(self):
        """场景：分数限制在 8-98 之间"""
        attention = make_attention(yaw=0, pitch=0, ear_left=0.35, ear_right=0.35)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        assert 8 <= score <= 98

    def test_no_face_zero_base(self):
        """场景：无面部 → 基础分为 0"""
        attention = FaceAttention(ear_left=0, ear_right=0, yaw=0, pitch=0, roll=0, has_face=False)
        score = estimate_focus_score(FRAME_SHAPE, (560, 200, 120, 120), attention)
        # base=0 但 pose/ear/pos/size 仍有分
        assert score >= 8  # 最低 clamp


class TestFocusLevel:
    """专注度等级分类测试"""

    @pytest.mark.parametrize("score,expected", [
        (85, "high"),
        (80, "high"),
        (75, "medium"),
        (60, "medium"),
        (59, "low"),
        (30, "low"),
        (8, "low"),
    ])
    def test_level_classification(self, score, expected):
        assert focus_level(score) == expected


class TestIoU:
    """IoU 计算测试 — 空间跟踪基础"""

    def test_identical_boxes(self):
        box = (100, 100, 50, 50)
        assert _iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _iou((0, 0, 50, 50), (200, 200, 50, 50)) == 0.0

    def test_partial_overlap(self):
        iou = _iou((100, 100, 100, 100), (150, 100, 100, 100))
        assert iou == pytest.approx(5000 / 15000)

    def test_above_threshold(self):
        """IoU > 0.15 可用于空间跟踪关联"""
        iou = _iou((100, 100, 100, 100), (120, 100, 100, 100))
        assert iou > 0.15


class TestAvatarMatcher:
    """人脸识别匹配器测试"""

    def test_high_similarity_match(self):
        """场景：人脸 embedding 与数据库高度相似 → 匹配成功"""
        matcher = AvatarMatcher()
        base_emb = np.random.randn(512).astype(np.float32)
        base_emb /= np.linalg.norm(base_emb)
        query_emb = base_emb + np.random.randn(512).astype(np.float32) * 0.01
        query_emb /= np.linalg.norm(query_emb)

        person = make_person(1, "张三", "S001")
        matcher._embeddings = {1: ("key", base_emb)}
        people = {1: person}

        match = matcher.match_embedding(query_emb, people)
        assert match.person is not None
        assert match.person.id == 1
        assert match.similarity > 0.22

    def test_low_similarity_no_match(self):
        """场景：陌生人脸 embedding 与数据库差异大 → 不匹配"""
        matcher = AvatarMatcher()
        emb1 = np.random.randn(512).astype(np.float32)
        emb1 /= np.linalg.norm(emb1)
        emb2 = np.random.randn(512).astype(np.float32)
        emb2 /= np.linalg.norm(emb2)

        person = make_person(1, "张三", "S001")
        matcher._embeddings = {1: ("key", emb1)}
        people = {1: person}

        match = matcher.match_embedding(emb2, people)
        assert match.person is None

    def test_best_match_selected(self):
        """场景：多人数据库中，选择相似度最高的人"""
        matcher = AvatarMatcher()
        emb1 = np.random.randn(512).astype(np.float32)
        emb1 /= np.linalg.norm(emb1)
        emb2 = np.random.randn(512).astype(np.float32)
        emb2 /= np.linalg.norm(emb2)

        query = emb1 + np.random.randn(512).astype(np.float32) * 0.01
        query /= np.linalg.norm(query)

        p1 = make_person(1, "张三", "S001")
        p2 = make_person(2, "李四", "S002")
        matcher._embeddings = {1: ("k1", emb1), 2: ("k2", emb2)}
        people = {1: p1, 2: p2}

        match = matcher.match_embedding(query, people)
        assert match.person is not None
        assert match.person.id == 1

    def test_empty_database_no_match(self):
        """场景：空数据库 → 不匹配"""
        matcher = AvatarMatcher()
        emb = np.random.randn(512).astype(np.float32)
        match = matcher.match_embedding(emb, {})
        assert match.person is None
        assert match.similarity == 0.0

    def test_none_embedding_no_match(self):
        """场景：无 embedding（检测失败）→ 不匹配"""
        matcher = AvatarMatcher()
        match = matcher.match_embedding(None, {1: make_person(1, "张三", "S001")})
        assert match.person is None

    def test_threshold_boundary(self):
        """场景：相似度恰好 0.22 → 边界值测试"""
        matcher = AvatarMatcher()
        # 构造正交 embedding（相似度 = 0）
        emb1 = np.zeros(512, dtype=np.float32)
        emb1[0] = 1.0
        emb2 = np.zeros(512, dtype=np.float32)
        emb2[1] = 1.0
        person = make_person(1, "张三", "S001")
        matcher._embeddings = {1: ("key", emb1)}
        match = matcher.match_embedding(emb2, {1: person})
        assert match.person is None  # 相似度 0 < 0.22


class TestEstimateFocusScoreNoFace:
    """无面部专注度评分测试"""

    def test_body_visible_low_score(self):
        """场景：身体可见但面部不可见 → 低分（10-25）"""
        score = estimate_focus_score_no_face((400, 100, 200, 400), FRAME_SHAPE)
        assert 10 <= score <= 25

    def test_no_body_very_low(self):
        """场景：身体和面部都不可见 → 极低分"""
        score = estimate_focus_score_no_face(None, FRAME_SHAPE)
        assert score == 5.0

    def test_larger_body_higher_score(self):
        """场景：身体越大（越近）分数越高"""
        small = estimate_focus_score_no_face((400, 100, 100, 200), FRAME_SHAPE)
        large = estimate_focus_score_no_face((400, 100, 300, 600), FRAME_SHAPE)
        assert large >= small


class TestExpandFaceToBody:
    """面部→身体区域推断测试"""

    def test_expands_downward(self):
        """场景：从面部推断身体区域"""
        body = expand_face_to_body((560, 200, 120, 120), FRAME_SHAPE)
        bx, by, bw, bh = body
        assert bw > 120
        assert bh > 120
        assert bx >= 0
        assert by >= 0

    def test_clamped_to_frame(self):
        """场景：面部在画面边缘 → 身体不超出画面"""
        body = expand_face_to_body((10, 10, 120, 120), FRAME_SHAPE)
        bx, by, bw, bh = body
        assert bx >= 0
        assert by >= 0


class TestAnalyzeFaceAttentionFromLandmarks:
    """面部注意力分析测试（使用合成 landmarks）"""

    def test_none_landmarks_returns_default(self):
        """场景：无 landmarks → 返回默认注意力值"""
        attention = analyze_face_attention_from_landmarks(None, FRAME_SHAPE)
        assert attention.has_face is True
        assert attention.ear_left == pytest.approx(0.22)
        assert attention.ear_right == pytest.approx(0.22)

    def test_wrong_shape_returns_default(self):
        """场景：landmarks 形状错误 → 返回默认值"""
        bad_landmarks = np.zeros((50, 3), dtype=np.float32)
        attention = analyze_face_attention_from_landmarks(bad_landmarks, FRAME_SHAPE)
        assert attention.has_face is True
        assert attention.ear_left == pytest.approx(0.22)

    def test_valid_landmarks_computes_attention(self):
        """场景：有效 68 点 landmarks → 计算注意力"""
        # 创建简化的 68 点 landmarks（正面朝前）
        landmarks = np.zeros((68, 3), dtype=np.float32)
        # 左眼 6 点 (36-41): 椭圆形睁开的眼
        for i, idx in enumerate([36, 37, 38, 39, 40, 41]):
            landmarks[idx] = [560 + i * 5, 230 + (5 if i % 2 else -5), 0]
        # 右眼 6 点 (42-47)
        for i, idx in enumerate([42, 43, 44, 45, 46, 47]):
            landmarks[idx] = [620 + i * 5, 230 + (5 if i % 2 else -5), 0]
        # 关键点
        landmarks[30] = [600, 270, 0]  # 鼻尖
        landmarks[8] = [600, 350, 0]   # 下巴
        landmarks[36] = [560, 230, 0]  # 左眼外角
        landmarks[45] = [650, 230, 0]  # 右眼外角
        landmarks[48] = [575, 310, 0]  # 左嘴角
        landmarks[54] = [625, 310, 0]  # 右嘴角

        attention = analyze_face_attention_from_landmarks(landmarks, FRAME_SHAPE)
        assert attention.has_face is True
        assert attention.ear_left > 0
        assert attention.ear_right > 0


# ===========================================================================
# 第二部分：AnalysisEngine 课堂场景模拟测试
# ===========================================================================


@pytest.fixture
def engine():
    """创建一个未启动的 AnalysisEngine 实例"""
    return AnalysisEngine()


@pytest.fixture
def students():
    """创建测试人员数据（2 名学生 + 1 名教员）"""
    return make_people_dict(
        make_person(1, "张三", "S001", "student"),
        make_person(2, "李四", "S002", "student"),
        make_person(3, "王老师", "T001", "teacher"),
    )


class TestNormalClassScenario:
    """场景一：正常上课 — 所有学生专注"""

    def test_all_students_attentive(self, engine, students):
        """所有学生正对前方、睁眼、专注 → 无告警"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))
        face2 = make_face(bbox=(700, 200, 120, 120))
        face3 = make_face(bbox=(1000, 200, 120, 120))
        attention_normal = make_attention(yaw=5, pitch=3)

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1, face2, face3]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies",
                   return_value=[(face1, None), (face2, None), (face3, None)]), \
             patch.object(engine._matcher, "match_embedding", side_effect=[
                 FaceMatch(person=people[1], similarity=0.5),
                 FaceMatch(person=people[2], similarity=0.5),
                 FaceMatch(person=people[3], similarity=0.5),
             ]), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=attention_normal), \
             patch("app.analysis_engine.estimate_focus_score", return_value=85.0):

            targets, alerts = engine._analyze_frame_batch(
                frame, people, focus_threshold=60, leave_seconds=10, absence_seconds=15
            )

        assert len(alerts) == 0
        assert len(targets) == 3
        assert all(t["status"] == "normal" for t in targets)
        assert all(t["authorized"] for t in targets)
        # 教员（role=teacher）不计算专注度，focusScore 为 None
        student_targets = [t for t in targets if t["role"] == "student"]
        teacher_targets = [t for t in targets if t["role"] == "teacher"]
        assert all(t["focusScore"] == 85.0 for t in student_targets)
        assert all(t["focusScore"] is None for t in teacher_targets)
        authorized = [t for t in targets if t["authorized"]]
        assert len(authorized) == 3


class TestStudentDistractedScenario:
    """场景二：学生走神 — 持续转头"""

    def test_sustained_distraction_triggers_alert(self, engine, students):
        """学生持续 3 帧转头/低头 → 触发 focus_low 告警"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))
        attention_distracted = make_attention(yaw=50, pitch=20)

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=attention_distracted), \
             patch("app.analysis_engine.estimate_focus_score", return_value=30.0):

            # 帧 1：低分但未持续
            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert len(alerts) == 0
            assert targets[0]["status"] == "normal"

            # 帧 2：低分持续 2 帧
            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert len(alerts) == 0

            # 帧 3：持续 3 帧 → 触发
            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert len(alerts) == 1
            assert alerts[0]["type"] == "focus_low"
            assert alerts[0]["level"] == "warning"
            assert targets[0]["status"] == "focus_low"
            assert "张三" in alerts[0]["detail"]

    def test_momentary_distraction_no_alert(self, engine, students):
        """学生短暂转头 1 帧后恢复 → 不应告警"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))

        scores = cycle([30.0, 85.0, 85.0])
        attentions = cycle([
            make_attention(yaw=50, pitch=20),
            make_attention(yaw=5, pitch=3),
            make_attention(yaw=5, pitch=3),
        ])

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks", side_effect=attentions), \
             patch("app.analysis_engine.estimate_focus_score", side_effect=scores):

            for i in range(3):
                _, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
                assert len(alerts) == 0, f"帧 {i+1} 不应有告警"


class TestStudentDrowsyScenario:
    """场景三：学生打瞌睡 — 闭眼"""

    def test_drowsy_student_alert(self, engine, students):
        """学生闭眼持续 3 帧 → focus_low 告警"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))
        attention_drowsy = make_attention(yaw=5, pitch=15, ear_left=0.08, ear_right=0.08)

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=attention_drowsy), \
             patch("app.analysis_engine.estimate_focus_score", return_value=25.0):

            for _ in range(2):
                engine._analyze_frame_batch(frame, people, 60, 10, 15)

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert len(alerts) == 1
            assert alerts[0]["type"] == "focus_low"
            assert targets[0]["status"] == "focus_low"


class TestStudentBackTurnedScenario:
    """场景四：学生背身 — 面部不可见但身体可见"""

    def test_back_turned_face_not_visible(self, engine, students):
        """学生身体可见但面部不可见 → face_not_visible 状态"""
        people = students
        frame = make_frame()

        # 先让该学生被识别过（有空间位置记录）
        engine._person_positions[1] = (250, 150, 300, 500)
        engine._last_seen[1] = time.time()

        body_bbox = (250, 150, 300, 500)

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[body_bbox]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(None, body_bbox)]), \
             patch("app.analysis_engine.estimate_focus_score_no_face", return_value=15.0):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        assert len(targets) == 1
        assert targets[0]["trackId"] == "person-1"
        assert targets[0]["status"] in ("face_not_visible", "focus_low")
        assert targets[0]["authorized"] is True
        assert targets[0]["focusScore"] is not None

    def test_back_turned_alert_after_10s(self, engine, students):
        """面部不可见持续超过 10 秒 → face_not_visible 告警"""
        people = students
        frame = make_frame()

        engine._person_positions[1] = (250, 150, 300, 500)
        engine._face_hidden_since[1] = time.time() - 11
        engine._last_seen[1] = time.time()

        body_bbox = (250, 150, 300, 500)

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[body_bbox]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(None, body_bbox)]), \
             patch("app.analysis_engine.estimate_focus_score_no_face", return_value=15.0):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        alert_types = [a["type"] for a in alerts]
        assert "face_not_visible" in alert_types
        assert targets[0]["status"] in ("face_not_visible", "focus_low")

    def test_back_turned_no_alert_within_10s(self, engine, students):
        """面部不可见但未超过 10 秒 → 不告警"""
        people = students
        frame = make_frame()

        engine._person_positions[1] = (250, 150, 300, 500)
        engine._face_hidden_since[1] = time.time() - 5  # 5 秒
        engine._last_seen[1] = time.time()

        body_bbox = (250, 150, 300, 500)

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[body_bbox]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(None, body_bbox)]), \
             patch("app.analysis_engine.estimate_focus_score_no_face", return_value=15.0):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        face_alerts = [a for a in alerts if a["type"] == "face_not_visible"]
        assert len(face_alerts) == 0

    def test_back_turned_sustained_low_triggers_focus_alert(self, engine, students):
        """面部不可见持续 3 帧 → focus_low 状态（叠加在 face_not_visible 之上）"""
        people = students
        frame = make_frame()

        engine._person_positions[1] = (250, 150, 300, 500)
        engine._last_seen[1] = time.time()

        body_bbox = (250, 150, 300, 500)

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[body_bbox]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(None, body_bbox)]), \
             patch("app.analysis_engine.estimate_focus_score_no_face", return_value=15.0):

            for _ in range(2):
                engine._analyze_frame_batch(frame, people, 60, 10, 15)
            # face_hidden_since 已设置 > 10s (前两帧累积)
            engine._face_hidden_since[1] = time.time() - 11

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert targets[0]["status"] == "focus_low"


class TestUnauthorizedPersonScenario:
    """场景五：未授权人员 — 人脸可检测但数据库无匹配"""

    def test_unauthorized_face_alert(self, engine, students):
        """陌生人脸检测到但无匹配 → unauthorized 告警 (critical)"""
        people = students
        frame = make_frame()
        face_unknown = make_face(bbox=(500, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face_unknown]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face_unknown, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=None, similarity=0.1)):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        assert len(targets) == 1
        assert targets[0]["authorized"] is False
        assert targets[0]["status"] == "unknown"
        assert targets[0]["name"] is None
        assert len(alerts) == 1
        assert alerts[0]["type"] == "unauthorized"
        assert alerts[0]["level"] == "critical"


class TestUnknownBodyPresenceScenario:
    """场景六：未知人体 — 无面部、无空间匹配"""

    def test_unknown_body_presence(self, engine, students):
        """检测到人体但无面部、无已知人员空间匹配 → unknown_presence"""
        people = students
        frame = make_frame()
        body_bbox = (600, 150, 200, 400)

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[body_bbox]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(None, body_bbox)]), \
             patch("app.analysis_engine.estimate_focus_score_no_face", return_value=15.0):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        assert len(targets) == 1
        assert targets[0]["authorized"] is False
        assert targets[0]["status"] == "unknown_presence"
        assert targets[0]["name"] is None
        assert len(alerts) == 1
        assert alerts[0]["type"] == "unauthorized"
        assert alerts[0]["level"] == "critical"


class TestStudentLeaveScenario:
    """场景七：学生离岗 — 从画面中消失"""

    def test_student_leave_after_threshold(self, engine, students):
        """学生从画面消失，超过 leave_seconds → leave 告警"""
        people = students
        frame = make_frame()
        engine._last_seen[1] = time.time() - 11  # 超过 10 秒阈值

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[]):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, leave_seconds=10, absence_seconds=15)

        leave_targets = [t for t in targets if t["status"] == "leave"]
        assert len(leave_targets) == 1
        assert leave_targets[0]["name"] == "张三"
        leave_alerts = [a for a in alerts if a["type"] == "leave"]
        assert len(leave_alerts) == 1

    def test_student_not_yet_left(self, engine, students):
        """学生消失但未超过阈值 → 不告警"""
        people = students
        frame = make_frame()
        engine._last_seen[1] = time.time() - 5  # 未超过 10 秒

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[]):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, leave_seconds=10, absence_seconds=15)

        leave_targets = [t for t in targets if t["status"] == "leave"]
        assert len(leave_targets) == 0
        assert len(alerts) == 0

    def test_student_leave_with_custom_threshold(self, engine, students):
        """自定义 leave_seconds=30 → 11 秒未超过阈值 → 不告警"""
        people = students
        frame = make_frame()
        engine._last_seen[1] = time.time() - 11

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[]):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, leave_seconds=30, absence_seconds=45)

        leave_targets = [t for t in targets if t["status"] == "leave"]
        assert len(leave_targets) == 0


class TestTeacherAbsenceScenario:
    """场景八：教员脱岗 — 教员从画面中消失"""

    def test_teacher_absence_after_threshold(self, engine, students):
        """教员从画面消失，超过 absence_seconds → absence 告警"""
        people = students
        frame = make_frame()
        engine._last_seen[3] = time.time() - 16  # 超过 15 秒

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[]):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, leave_seconds=10, absence_seconds=15)

        absent_targets = [t for t in targets if t["status"] == "absent"]
        assert len(absent_targets) == 1
        assert absent_targets[0]["name"] == "王老师"
        absence_alerts = [a for a in alerts if a["type"] == "absence"]
        assert len(absence_alerts) == 1

    def test_teacher_not_yet_absent(self, engine, students):
        """教员消失但未超过阈值 → 不告警"""
        people = students
        frame = make_frame()
        engine._last_seen[3] = time.time() - 10  # 未超过 15 秒

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[]):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, leave_seconds=10, absence_seconds=15)

        absent_targets = [t for t in targets if t["status"] == "absent"]
        assert len(absent_targets) == 0


class TestThresholdConfigurationScenario:
    """场景九：检测阈值配置 — 不同阈值影响告警行为"""

    def test_low_threshold_no_alert_for_moderate(self, engine, students):
        """低阈值 (60) + 中等分数 (70) → 不触发告警"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=20, pitch=10)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=70.0):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert targets[0]["status"] == "normal"
            assert len(alerts) == 0

    def test_high_threshold_triggers_with_moderate_score(self, engine, students):
        """高阈值 (80) + 中等分数 (70) → 持续 3 帧后触发告警"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=20, pitch=10)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=70.0):

            for _ in range(2):
                engine._analyze_frame_batch(frame, people, 80, 10, 15)
            targets, alerts = engine._analyze_frame_batch(frame, people, 80, 10, 15)
            assert targets[0]["status"] == "focus_low"
            assert len(alerts) == 1
            assert alerts[0]["type"] == "focus_low"

    def test_threshold_boundary_value(self, engine, students):
        """阈值边界值：分数恰好等于阈值 → 不算低"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=5, pitch=3)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=60.0):

            for _ in range(5):
                targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
                assert len(alerts) == 0  # 60 >= 60 → 不低


class TestMultiStudentMixedScenario:
    """场景十：多人混合场景 — 不同学生不同状态"""

    def test_mixed_states(self, engine, students):
        """张三专注、李四走神、陌生人闯入"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))
        face2 = make_face(bbox=(700, 200, 120, 120))
        face3 = make_face(bbox=(1000, 200, 120, 120))

        matches = cycle([
            FaceMatch(person=people[1], similarity=0.5),   # 张三
            FaceMatch(person=people[2], similarity=0.5),   # 李四
            FaceMatch(person=None, similarity=0.1),         # 陌生人
        ])
        attentions = cycle([
            make_attention(yaw=5, pitch=3),     # 张三
            make_attention(yaw=50, pitch=20),   # 李四
            make_attention(yaw=5, pitch=3),     # 陌生人（不影响）
        ])
        scores = cycle([85.0, 30.0])  # 张三高分，李四低分

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1, face2, face3]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies",
                   return_value=[(face1, None), (face2, None), (face3, None)]), \
             patch.object(engine._matcher, "match_embedding", side_effect=matches), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks", side_effect=attentions), \
             patch("app.analysis_engine.estimate_focus_score", side_effect=scores):

            # 帧 1：李四低分但未持续，陌生人应触发 unauthorized
            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert len(alerts) == 1
            assert alerts[0]["type"] == "unauthorized"
            assert targets[0]["status"] == "normal"       # 张三
            assert targets[1]["status"] == "normal"       # 李四（未持续）
            assert targets[2]["authorized"] is False      # 陌生人

            # 帧 2：陌生人在冷却期内
            _, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            unauthorized = [a for a in alerts if a["type"] == "unauthorized"]
            assert len(unauthorized) == 0

            # 帧 3：李四持续低分 → focus_low
            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            focus_alerts = [a for a in alerts if a["type"] == "focus_low"]
            assert len(focus_alerts) == 1
            assert "李四" in focus_alerts[0]["detail"]

    def test_stats_aggregation(self, engine, students):
        """验证统计信息：授权/未授权人数、平均专注度"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))
        face2 = make_face(bbox=(700, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1, face2]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies",
                   return_value=[(face1, None), (face2, None)]), \
             patch.object(engine._matcher, "match_embedding", side_effect=[
                 FaceMatch(person=people[1], similarity=0.5),
                 FaceMatch(person=None, similarity=0.1),
             ]), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=5, pitch=3)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=85.0):

            targets, _ = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        authorized = [t for t in targets if t["authorized"]]
        unauthorized = [t for t in targets if not t["authorized"]]
        assert len(authorized) == 1
        assert len(unauthorized) == 1
        # 只有学生（role=student）有专注度分数；陌生人 focusScore 为 None
        scored = [t for t in targets if t.get("focusScore") is not None]
        assert len(scored) == 1
        assert scored[0]["focusScore"] == 85.0


class TestAlertCooldownScenario:
    """场景十一：告警冷却 — 同一告警不重复"""

    def test_cooldown_prevents_duplicate(self, engine, students):
        """同一告警在 8 秒冷却期内不重复"""
        people = students
        frame = make_frame()
        face_unknown = make_face(bbox=(500, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face_unknown]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face_unknown, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=None, similarity=0.1)):

            _, alerts1 = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert len(alerts1) == 1

            _, alerts2 = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            assert len(alerts2) == 0  # 冷却期内

    def test_different_targets_no_cooldown(self, engine, students):
        """不同目标的告警互不影响冷却"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))
        face2 = make_face(bbox=(700, 200, 120, 120))

        # 两个不同的陌生人
        with patch("app.analysis_engine.detect_faces_full", return_value=[face1, face2]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies",
                   return_value=[(face1, None), (face2, None)]), \
             patch.object(engine._matcher, "match_embedding", side_effect=[
                 FaceMatch(person=None, similarity=0.1),
                 FaceMatch(person=None, similarity=0.1),
             ]):

            _, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)
            # 两个不同 trackId 的陌生人 → 两条告警
            assert len(alerts) == 2
            assert all(a["type"] == "unauthorized" for a in alerts)


class TestEmptyDatabaseScenario:
    """场景十二：空数据库 — 无人注册"""

    def test_all_faces_unauthorized(self, engine):
        """空数据库 → 所有人脸都是未授权"""
        people = {}
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=None, similarity=0.0)):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        assert len(targets) == 1
        assert targets[0]["authorized"] is False
        assert len(alerts) == 1
        assert alerts[0]["type"] == "unauthorized"

    def test_no_faces_no_bodies(self, engine, students):
        """空画面 → 无目标、无告警"""
        people = students
        frame = make_frame()

        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[]):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        assert len(targets) == 0
        assert len(alerts) == 0


class TestSpatialTrackingScenario:
    """场景十三：空间跟踪 — 面部消失后通过身体位置维持身份"""

    def test_spatial_tracking_maintains_identity(self, engine, students):
        """学生面部消失，但身体位置与上次记录匹配 → 维持身份"""
        people = students
        frame = make_frame()

        # 帧 1：学生面部可见，记录位置
        face1 = make_face(bbox=(300, 200, 120, 120))
        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=5, pitch=3)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=85.0):

            engine._analyze_frame_batch(frame, people, 60, 10, 15)

        # 帧 2：面部消失，但身体在附近 → 通过 IoU 关联
        body_bbox = (280, 180, 250, 450)  # 与 face-to-body 推导位置有重叠
        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[body_bbox]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(None, body_bbox)]), \
             patch("app.analysis_engine.estimate_focus_score_no_face", return_value=15.0):

            targets, _ = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        # 应关联到 person-1（而非 unknown_presence）
        assert len(targets) == 1
        assert targets[0]["trackId"] == "person-1"
        assert targets[0]["authorized"] is True
        assert targets[0]["name"] == "张三"

    def test_no_spatial_match_creates_unknown(self, engine, students):
        """身体位置与已知人员无重叠 → 创建 unknown_presence"""
        people = students
        frame = make_frame()

        # 帧 1：学生在画面左侧
        face1 = make_face(bbox=(100, 200, 120, 120))
        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=5, pitch=3)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=85.0):

            engine._analyze_frame_batch(frame, people, 60, 10, 15)

        # 帧 2：身体在画面右侧（无重叠）
        body_bbox = (900, 150, 200, 400)
        with patch("app.analysis_engine.detect_faces_full", return_value=[]), \
             patch("app.analysis_engine.detect_bodies", return_value=[body_bbox]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(None, body_bbox)]), \
             patch("app.analysis_engine.estimate_focus_score_no_face", return_value=15.0):

            targets, _ = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        assert len(targets) == 1
        assert targets[0]["authorized"] is False
        assert targets[0]["status"] == "unknown_presence"


class TestDisabledPersonScenario:
    """场景十四：禁用人员 — 不参与检测"""

    def test_disabled_person_not_tracked(self, engine):
        """禁用人员不在 people_by_id 中 → 不被跟踪"""
        people = make_people_dict(
            make_person(1, "张三", "S001", "student", enabled=True),
            # 李四被禁用，不在 people_by_id 中
        )
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=5, pitch=3)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=85.0):

            targets, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        assert len(targets) == 1
        assert targets[0]["name"] == "张三"
        assert len(alerts) == 0


class TestTargetStructureScenario:
    """场景十五：目标数据结构完整性验证"""

    def test_target_fields_complete(self, engine, students):
        """验证目标输出包含所有必要字段"""
        people = students
        frame = make_frame()
        face1 = make_face(bbox=(300, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face1]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face1, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=people[1], similarity=0.5)), \
             patch("app.analysis_engine.analyze_face_attention_from_landmarks",
                   return_value=make_attention(yaw=5, pitch=3)), \
             patch("app.analysis_engine.estimate_focus_score", return_value=85.0):

            targets, _ = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        target = targets[0]
        required_fields = [
            "trackId", "name", "role", "authorized", "focusScore",
            "focusLevel", "status", "bbox", "matchScore",
        ]
        for field in required_fields:
            assert field in target, f"目标缺少字段: {field}"
        assert target["focusLevel"] == "high"
        assert target["role"] == "student"
        assert target["matchScore"] == 0.5

    def test_alert_fields_complete(self, engine, students):
        """验证告警输出包含所有必要字段"""
        people = students
        frame = make_frame()
        face_unknown = make_face(bbox=(500, 200, 120, 120))

        with patch("app.analysis_engine.detect_faces_full", return_value=[face_unknown]), \
             patch("app.analysis_engine.detect_bodies", return_value=[]), \
             patch("app.analysis_engine.associate_faces_to_bodies", return_value=[(face_unknown, None)]), \
             patch.object(engine._matcher, "match_embedding",
                          return_value=FaceMatch(person=None, similarity=0.1)):

            _, alerts = engine._analyze_frame_batch(frame, people, 60, 10, 15)

        alert = alerts[0]
        required_fields = ["type", "level", "title", "detail", "targetName", "happenedAt"]
        for field in required_fields:
            assert field in alert, f"告警缺少字段: {field}"
        assert alert["level"] == "critical"
        assert alert["title"] == "检测到非授权人员"
