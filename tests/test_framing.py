"""Tests for shot scoring and aspect-preserving framing. Pure geometry on synthetic
musicians/boxes; the OpenCV-backed apply_zoom is checked only for shape."""

from __future__ import annotations

import numpy as np
import pytest

from posedet import InstrumentDetection, Musician, PersonPose
from posedet.framing import (
    Shot,
    apply_zoom,
    choose_shot,
    crossfade_zoom,
    fit_aspect,
    lerp_box,
    score_musician,
    select_target,
    shot_identity,
    smoothstep,
)
from posedet.poseclass import PoseClassification

FRAME_W, FRAME_H = 1920, 1080
ASPECT = FRAME_W / FRAME_H


def _musician(box, *, posture="standing", arms="down", conf=0.9, instrument=False):
    pose = PersonPose(
        keypoints=np.zeros((17, 2), dtype=float),
        scores=np.ones(17, dtype=float),
        box=np.asarray(box, dtype=float),
    )
    instr = (
        InstrumentDetection("guitar", 0.8, np.asarray(box, dtype=float))
        if instrument
        else None
    )
    return Musician(
        pose=pose,
        posture=PoseClassification(posture, arms, conf),
        instrument=instr,
        role="guitarist" if instrument else "musician",
    )


def test_soloist_scores_higher_than_seated_bystander():
    soloist = _musician(
        (0, 0, FRAME_W * 0.5, FRAME_H * 0.5),
        posture="standing",
        arms="raised",
        instrument=True,
    )
    bystander = _musician((0, 0, 50, 50), posture="sitting", arms="down")
    assert score_musician(soloist, FRAME_W, FRAME_H) > score_musician(
        bystander, FRAME_W, FRAME_H
    )


def test_fit_aspect_preserves_frame_aspect_ratio():
    crop = fit_aspect((900, 400, 100, 80), FRAME_W, FRAME_H)
    assert abs(crop[2] / crop[3] - ASPECT) < 1e-6
    # Inside the frame bounds.
    assert crop[0] >= 0 and crop[1] >= 0
    assert crop[0] + crop[2] <= FRAME_W + 1e-6
    assert crop[1] + crop[3] <= FRAME_H + 1e-6


def test_fit_aspect_expands_tall_target_to_aspect():
    crop = fit_aspect((900, 200, 50, 600), FRAME_W, FRAME_H)
    assert abs(crop[2] / crop[3] - ASPECT) < 1e-6
    assert crop[2] > 50  # widened to match the aspect ratio


def test_fit_aspect_respects_max_zoom_floor():
    crop = fit_aspect((10, 10, 10, 10), FRAME_W, FRAME_H, max_zoom=2.0)
    # Never zooms in past frame / max_zoom in either dimension.
    assert crop[2] >= FRAME_W / 2.0 - 1e-6
    assert crop[3] >= FRAME_H / 2.0 - 1e-6


def test_fit_aspect_huge_target_returns_full_frame():
    crop = fit_aspect((0, 0, FRAME_W - 5, FRAME_H - 5), FRAME_W, FRAME_H)
    np.testing.assert_allclose(crop, [0, 0, FRAME_W, FRAME_H])


def test_select_target_isolates_dominant_soloist():
    soloist = _musician(
        (100, 100, 400, 600), posture="standing", arms="raised", instrument=True
    )
    weak = _musician((1500, 800, 80, 80), posture="sitting", arms="down")
    _target, indices, _top = select_target([soloist, weak], FRAME_W, FRAME_H)
    assert indices == (0,)


def test_select_target_groups_near_equal_performers():
    a = _musician((100, 100, 300, 500), posture="standing", instrument=True)
    b = _musician((1400, 100, 300, 500), posture="standing", instrument=True)
    _target, indices, _top = select_target([a, b], FRAME_W, FRAME_H)
    assert indices == (0, 1)


def test_choose_shot_with_no_musicians_is_full_frame():
    shot = choose_shot([], FRAME_W, FRAME_H)
    assert isinstance(shot, Shot)
    np.testing.assert_allclose(shot.box, [0, 0, FRAME_W, FRAME_H])
    assert shot.score == 0.0
    assert shot.musician_indices == ()


def test_choose_shot_frames_single_musician_with_correct_aspect():
    musician = _musician((800, 300, 300, 500), posture="standing", instrument=True)
    shot = choose_shot([musician], FRAME_W, FRAME_H)
    assert shot.musician_indices == (0,)
    assert abs(shot.box[2] / shot.box[3] - ASPECT) < 1e-6


def test_apply_zoom_keeps_frame_size():
    pytest.importorskip("cv2")
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    out = apply_zoom(frame, (10, 10, 50, 50))
    assert out.shape == frame.shape


def test_smoothstep_endpoints_clamp_and_monotonic():
    assert smoothstep(0.0) == 0.0
    assert smoothstep(1.0) == 1.0
    assert smoothstep(0.5) == 0.5
    assert smoothstep(-2.0) == 0.0
    assert smoothstep(3.0) == 1.0
    samples = [smoothstep(t) for t in np.linspace(0.0, 1.0, 21)]
    assert all(b >= a for a, b in zip(samples, samples[1:], strict=False))


def test_lerp_box_endpoints_and_midpoint():
    a = np.array([0.0, 0.0, 100.0, 50.0])
    b = np.array([200.0, 100.0, 300.0, 150.0])
    np.testing.assert_allclose(lerp_box(a, b, 0.0), a)
    np.testing.assert_allclose(lerp_box(a, b, 1.0), b)
    np.testing.assert_allclose(lerp_box(a, b, 0.5), (a + b) / 2.0)


def test_shot_identity_ignores_the_box():
    box_a = np.array([0.0, 0.0, 100.0, 50.0])
    box_b = np.array([500.0, 300.0, 200.0, 120.0])
    shot_a = Shot(box=box_a, score=0.5, musician_indices=(1,), shot_type="medium")
    shot_b = Shot(box=box_b, score=0.9, musician_indices=(1,), shot_type="medium")
    assert shot_identity(shot_a) == shot_identity(shot_b)
    other = Shot(box=box_a, score=0.5, musician_indices=(2,), shot_type="medium")
    assert shot_identity(shot_a) != shot_identity(other)


def test_choose_shot_hold_key_pins_the_held_candidate():
    big = _musician((100, 100, 600, 600))
    small = _musician((1500, 800, 80, 80))
    free = choose_shot([big, small], FRAME_W, FRAME_H)
    assert free.musician_indices == (0,)

    held_key = (free.description, free.shot_type, (1,))
    held = choose_shot([big, small], FRAME_W, FRAME_H, hold_key=held_key)
    assert shot_identity(held) == held_key
    assert held.musician_indices == (1,)


def test_choose_shot_vanished_hold_key_falls_back_to_normal_choice():
    big = _musician((100, 100, 600, 600))
    free = choose_shot([big], FRAME_W, FRAME_H)
    gone = ("saxophonist mouthpiece", "close_up", (7,))
    shot = choose_shot([big], FRAME_W, FRAME_H, hold_key=gone)
    assert shot_identity(shot) == shot_identity(free)
    np.testing.assert_allclose(shot.box, free.box)


def test_select_target_accepts_precomputed_scores():
    musicians = [_musician((100, 100, 600, 600)), _musician((1500, 800, 80, 80))]
    scores = [score_musician(m, FRAME_W, FRAME_H) for m in musicians]
    without = select_target(musicians, FRAME_W, FRAME_H)
    with_scores = select_target(musicians, FRAME_W, FRAME_H, scores=scores)
    np.testing.assert_allclose(with_scores[0], without[0])
    assert with_scores[1:] == without[1:]


def test_crossfade_zoom_blends_between_the_two_crops():
    cv2 = pytest.importorskip("cv2")
    del cv2
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    box_a = (0, 0, 80, 60)
    box_b = (80, 60, 80, 60)

    np.testing.assert_array_equal(
        crossfade_zoom(frame, box_a, box_b, 0.0), apply_zoom(frame, box_a)
    )
    np.testing.assert_array_equal(
        crossfade_zoom(frame, box_a, box_b, 1.0), apply_zoom(frame, box_b)
    )
    mid = crossfade_zoom(frame, box_a, box_b, 0.5)
    expected = (
        apply_zoom(frame, box_a).astype(float) + apply_zoom(frame, box_b).astype(float)
    ) / 2.0
    assert np.max(np.abs(mid.astype(float) - expected)) <= 1.0
