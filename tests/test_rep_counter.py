import math

import numpy as np
import pytest

from src.backend.rep_counter import (
    ExerciseRepCounter,
    calculate_angle,
    L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE,
)


def make_squat_frame(knee_angle_deg: float) -> np.ndarray:
    """Build a 99-float landmark frame whose knee angles equal knee_angle_deg.

    Knee at a fixed point, ankle straight below it; the hip is placed so the
    hip-knee-ankle angle is exactly the requested value.
    """
    landmarks = np.zeros(99)
    theta = math.radians(knee_angle_deg)

    for hip_idx, knee_idx, ankle_idx, x in (
        (L_HIP, L_KNEE, L_ANKLE, 0.45),
        (R_HIP, R_KNEE, R_ANKLE, 0.55),
    ):
        knee = (x, 0.5, 0.0)
        ankle = (x, 0.6, 0.0)  # straight down from the knee (image y grows down)
        hip = (x + 0.1 * math.sin(theta), 0.5 + 0.1 * math.cos(theta), 0.0)
        for idx, point in ((hip_idx, hip), (knee_idx, knee), (ankle_idx, ankle)):
            landmarks[idx * 3:idx * 3 + 3] = point

    return landmarks


def test_calculate_angle_basic():
    assert calculate_angle((0, 1, 0), (0, 0, 0), (1, 0, 0)) == pytest.approx(90.0)
    assert calculate_angle((0, 1, 0), (0, 0, 0), (0, -1, 0)) == pytest.approx(180.0)


def test_make_squat_frame_produces_requested_angle():
    frame = make_squat_frame(120.0)
    hip = frame[L_HIP * 3:L_HIP * 3 + 3]
    knee = frame[L_KNEE * 3:L_KNEE * 3 + 3]
    ankle = frame[L_ANKLE * 3:L_ANKLE * 3 + 3]
    assert calculate_angle(hip, knee, ankle) == pytest.approx(120.0, abs=0.1)


def test_squat_rep_cycle_counts_one_rep():
    counter = ExerciseRepCounter()
    # Stand -> deep squat -> stand
    sweep = [170, 160, 140, 119, 110, 104, 95, 104, 110, 130, 156, 170]

    phases_seen = []
    rep_feedback = None
    for angle in sweep:
        count, phase, feedback, primary_angle = counter.process_landmarks(
            make_squat_frame(angle), 'squats')
        phases_seen.append(phase)
        if 'Rep' in feedback:
            rep_feedback = feedback
        assert primary_angle == pytest.approx(angle, abs=0.5)

    assert count == 1
    assert 'down' in phases_seen
    assert phases_seen[-1] == 'neutral'
    assert rep_feedback == 'Rep 1! Great job!'


def test_shallow_squat_still_counts_with_warning():
    counter = ExerciseRepCounter()
    # Crosses the 120 start threshold but never reaches the 105 depth mark
    rep_feedback = None
    for angle in [170, 119, 112, 119, 156, 170]:
        count, phase, feedback, _ = counter.process_landmarks(
            make_squat_frame(angle), 'squats')
        if 'Rep' in feedback:
            rep_feedback = feedback
    assert count == 1
    assert 'deeper' in rep_feedback


def test_partial_motion_does_not_count():
    counter = ExerciseRepCounter()
    # Dips below the start threshold but never returns to standing
    for angle in [170, 119, 110, 112, 115]:
        count, _, _, _ = counter.process_landmarks(make_squat_frame(angle), 'squats')
    assert count == 0


def test_short_landmarks_are_rejected():
    counter = ExerciseRepCounter()
    count, phase, feedback, angle = counter.process_landmarks(np.zeros(10), 'squats')
    assert (count, phase, angle) == (0, 'neutral', 0.0)


def test_unknown_exercise_is_rejected():
    counter = ExerciseRepCounter()
    count, phase, feedback, _ = counter.process_landmarks(make_squat_frame(120), 'yoga')
    assert count == 0
    assert 'Unknown exercise' in feedback


def test_seed_restores_counts():
    counter = ExerciseRepCounter()
    counter.seed({'Squats': 7, 'push-ups': 3})
    assert counter.counts['squats'] == 7
    assert counter.counts['push-ups'] == 3


def test_seed_ignores_invalid_entries():
    counter = ExerciseRepCounter()
    counter.seed({'bogus': 5, 'squats': 'not-a-number', 'push-ups': -2})
    assert counter.counts['squats'] == 0
    assert counter.counts['push-ups'] == 0
    assert 'bogus' not in counter.counts


def test_seeded_count_keeps_incrementing():
    counter = ExerciseRepCounter()
    counter.seed({'squats': 5})
    for angle in [170, 119, 95, 156, 170]:
        count, _, _, _ = counter.process_landmarks(make_squat_frame(angle), 'squats')
    assert count == 6


def test_reset_clears_counts_and_phases():
    counter = ExerciseRepCounter()
    counter.seed({'squats': 5})
    counter.process_landmarks(make_squat_frame(110), 'squats')  # enter 'down'
    counter.reset()
    assert counter.counts['squats'] == 0
    assert counter.phases['squats'] == 'neutral'
    assert counter.depths['squats'] is False
