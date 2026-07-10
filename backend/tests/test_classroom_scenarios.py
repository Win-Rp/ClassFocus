"""Policy-level tests for identity continuity and attention decisions.

These tests intentionally avoid camera/model initialization. They exercise the
time state machines and matching policy with deterministic synthetic inputs.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.analysis_engine import AnalysisEngine
from app.models import Person
from app.vision import (
    AttentionStateTracker,
    AvatarMatcher,
    FaceAttention,
    analyze_face_attention_from_landmarks,
    estimate_focus_score,
    estimate_focus_score_no_face,
)


FRAME_SHAPE = (1080, 1920, 3)
FACE_BOX = (800, 260, 160, 190)


def attention(*, yaw: float = 0.0, pitch: float = 0.0, ear: float = 0.28) -> FaceAttention:
    return FaceAttention(
        ear_left=ear,
        ear_right=ear,
        yaw=yaw,
        pitch=pitch,
        roll=0.0,
        has_face=True,
    )


def decision(
    tracker: AttentionStateTracker,
    signal: FaceAttention,
    now: float,
    *,
    duration: int = 20,
):
    score = estimate_focus_score(FRAME_SHAPE, FACE_BOX, signal)
    return tracker.update_face(
        score,
        60,
        signal,
        now=now,
        low_duration_seconds=duration,
    )


class TestAttentionStateMachine:
    def test_single_blink_is_not_low_focus(self):
        tracker = AttentionStateTracker()
        assert not decision(tracker, attention(ear=0.10), 0.0).is_low
        assert not decision(tracker, attention(ear=0.10), 1.0).is_low
        recovered = decision(tracker, attention(), 2.0)
        assert not recovered.is_low
        assert recovered.evidence is None

    def test_sustained_closed_eyes_requires_real_time(self):
        tracker = AttentionStateTracker()
        assert not decision(tracker, attention(ear=0.10), 0.0).is_low
        assert not decision(tracker, attention(ear=0.10), 11.9).is_low
        result = decision(tracker, attention(ear=0.10), 12.0)
        assert result.is_low
        assert result.evidence == "eyes_closed"

    def test_sustained_looking_away_uses_its_own_duration(self):
        tracker = AttentionStateTracker()
        assert not decision(tracker, attention(yaw=45), 0.0).is_low
        assert not decision(tracker, attention(yaw=45), 14.9).is_low
        result = decision(tracker, attention(yaw=45), 15.0)
        assert result.is_low
        assert result.evidence == "looking_away"

    def test_short_downward_action_is_not_low_focus(self):
        tracker = AttentionStateTracker()
        assert not decision(tracker, attention(pitch=40), 0.0).is_low
        assert not decision(tracker, attention(pitch=40), 8.0).is_low
        recovered = decision(tracker, attention(), 9.0)
        assert not recovered.is_low

    def test_sustained_looking_down_is_low_focus(self):
        tracker = AttentionStateTracker()
        assert not decision(tracker, attention(pitch=40), 0.0).is_low
        assert not decision(tracker, attention(pitch=40), 19.9).is_low
        result = decision(tracker, attention(pitch=40), 20.0)
        assert result.is_low
        assert result.evidence == "looking_down"

    def test_hidden_face_is_observability_not_low_score(self):
        tracker = AttentionStateTracker()
        status, elapsed = tracker.update_face_hidden(now=10.0, grace_seconds=20)
        assert status == "temporarily_unobservable"
        assert elapsed == 0.0

        status, elapsed = tracker.update_face_hidden(now=30.0, grace_seconds=20)
        assert status == "face_not_visible"
        assert elapsed == 20.0
        assert estimate_focus_score_no_face((10, 10, 100, 200), FRAME_SHAPE) == 62.0

    def test_alerting_can_be_disabled_during_pose_calibration(self):
        tracker = AttentionStateTracker()
        score = estimate_focus_score(FRAME_SHAPE, FACE_BOX, attention(yaw=45))
        result = tracker.update_face(
            score,
            60,
            attention(yaw=45),
            now=100.0,
            low_duration_seconds=20,
            allow_alert=False,
        )
        assert not result.is_low
        assert result.evidence is None


class TestPoseBaseline:
    def test_small_stable_camera_offset_is_calibrated_after_eight_seconds(self):
        tracker = AttentionStateTracker()
        normalized = attention(yaw=12, pitch=7)
        for now in np.arange(0.0, 8.25, 0.25):
            normalized = tracker.normalize_attention(attention(yaw=12, pitch=7), now=float(now))

        assert tracker.pose_calibrated
        assert normalized.yaw == pytest.approx(0.0, abs=0.5)
        assert normalized.pitch == pytest.approx(0.0, abs=0.5)

    def test_large_turn_is_never_learned_as_baseline(self):
        tracker = AttentionStateTracker()
        for now in np.arange(0.0, 20.25, 0.25):
            tracker.normalize_attention(attention(yaw=48), now=float(now))
        assert not tracker.pose_calibrated

    def test_downward_pose_is_never_learned_as_baseline(self):
        tracker = AttentionStateTracker()
        for now in np.arange(0.0, 20.25, 0.25):
            tracker.normalize_attention(attention(pitch=38), now=float(now))
        assert not tracker.pose_calibrated


class TestFocusScoring:
    def test_missing_landmarks_are_not_treated_as_normal_attention(self):
        signal = analyze_face_attention_from_landmarks(None, FRAME_SHAPE)
        assert not signal.has_face

    def test_seat_position_and_face_size_do_not_change_attention_score(self):
        signal = attention()
        near_center = estimate_focus_score(FRAME_SHAPE, (800, 250, 220, 260), signal)
        far_edge = estimate_focus_score(FRAME_SHAPE, (40, 80, 60, 70), signal)
        assert near_center == far_edge

    def test_closed_eyes_score_lower_than_open_eyes(self):
        open_score = estimate_focus_score(FRAME_SHAPE, FACE_BOX, attention())
        closed_score = estimate_focus_score(FRAME_SHAPE, FACE_BOX, attention(ear=0.10))
        assert closed_score < open_score


class TestIdentityMatching:
    def test_close_top_two_candidates_are_rejected_as_ambiguous(self):
        matcher = AvatarMatcher()
        matcher._threshold = 0.30
        matcher._min_margin = 0.05
        matcher._embeddings = {
            1: ("one", np.array([1.0, 0.0], dtype=np.float32)),
            2: ("two", np.array([0.999, 0.045], dtype=np.float32)),
        }
        people = {
            1: Person(id=1, name="甲", code="S001", role="student"),
            2: Person(id=2, name="乙", code="S002", role="student"),
        }

        result = matcher.match_embedding(np.array([1.0, 0.0], dtype=np.float32), people)
        assert result.person is None
        assert result.ambiguous

    def test_clear_candidate_is_matched(self):
        matcher = AvatarMatcher()
        matcher._threshold = 0.30
        matcher._min_margin = 0.05
        matcher._embeddings = {
            1: ("one", np.array([1.0, 0.0], dtype=np.float32)),
            2: ("two", np.array([0.0, 1.0], dtype=np.float32)),
        }
        people = {
            1: Person(id=1, name="甲", code="S001", role="student"),
            2: Person(id=2, name="乙", code="S002", role="student"),
        }

        result = matcher.match_embedding(np.array([1.0, 0.0], dtype=np.float32), people)
        assert result.person is people[1]
        assert not result.ambiguous


class TestUnknownPresencePolicy:
    @staticmethod
    def engine() -> AnalysisEngine:
        engine = AnalysisEngine.__new__(AnalysisEngine)
        engine._unknown_tracks = {}
        engine._body_track_id = 0
        engine._cooldowns = {}
        return engine

    def test_interrupted_unknown_track_starts_new_confirmation_window(self):
        engine = self.engine()
        first = engine._track_unknown_presence((10, 10, 100, 200), tracker_id=7, now=0.0)
        continued = engine._track_unknown_presence((12, 10, 100, 200), tracker_id=7, now=1.0)
        restarted = engine._track_unknown_presence((12, 10, 100, 200), tracker_id=7, now=4.0)

        assert first.first_seen == continued.first_seen == 0.0
        assert continued.hits == 2
        assert restarted.first_seen == 4.0
        assert restarted.hits == 1

    def test_unconfirmed_unknown_does_not_alert(self):
        engine = self.engine()
        target = {
            "trackId": "unknown-tracker-7",
            "name": None,
            "authorized": False,
            "status": "unknown_presence",
            "presenceSeconds": 2.0,
        }
        assert engine._build_alerts([target], 60) == []

    def test_confirmed_unknown_generates_critical_alert(self):
        engine = self.engine()
        target = {
            "trackId": "unknown-tracker-7",
            "name": None,
            "authorized": False,
            "status": "unauthorized_confirmed",
            "presenceSeconds": 5.0,
        }
        alerts = engine._build_alerts([target], 60)
        assert len(alerts) == 1
        assert alerts[0]["type"] == "unauthorized"
        assert alerts[0]["level"] == "critical"


class TestClassSchedule:
    def test_disabled_schedule_is_always_in_class(self):
        settings = SimpleNamespace(class_schedule_enabled=False)
        assert AnalysisEngine._is_in_class_time(settings)

    def test_invalid_schedule_fails_open(self):
        settings = SimpleNamespace(
            class_schedule_enabled=True,
            class_start_time="25:99",
            class_end_time="18:00",
        )
        assert AnalysisEngine._is_in_class_time(settings)
