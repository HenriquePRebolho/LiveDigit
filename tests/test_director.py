"""Tests for the auto-shot director. Fake runner/instrument-detector drive the
composition, striding, and shot-smoothing logic without any model weights."""

from __future__ import annotations

import numpy as np
import pytest

from posedet import InstrumentDetection, PersonPose
from posedet.director import DirectorFrame, ShotDirector
from posedet.framing import choose_shot, lerp_box, shot_identity

# process() builds a PIL image on instrument-update frames.
pytest.importorskip("PIL")

FRAME_W, FRAME_H = 1920, 1080


def _frame():
    return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)


def _pose(box):
    return PersonPose(
        keypoints=np.zeros((17, 2), dtype=float),
        scores=np.ones(17, dtype=float),
        box=np.asarray(box, dtype=float),
    )


class FakeRunner:
    def __init__(self, pose_lists):
        self.pose_lists = pose_lists
        self.calls = 0

    def process(self, frame_bgr):
        poses = self.pose_lists[min(self.calls, len(self.pose_lists) - 1)]
        self.calls += 1
        return poses


class FakeInstrumentDetector:
    def __init__(self, instruments):
        self.instruments = instruments
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return self.instruments


def test_instrument_striding_and_runner_calls():
    runner = FakeRunner([[_pose((100, 100, 200, 400))]])
    instruments = FakeInstrumentDetector([])
    director = ShotDirector(
        runner=runner, instrument_detector=instruments, instrument_stride=2
    )

    for _ in range(3):
        director.process(_frame())

    assert runner.calls == 3  # pose runner every frame
    assert instruments.calls == 2  # instrument detector on frames 0 and 2


def test_process_returns_labeled_musicians_and_shot():
    pose = _pose((800, 300, 300, 500))
    instr = InstrumentDetection("guitar", 0.8, np.array([820.0, 600.0, 200.0, 200.0]))
    director = ShotDirector(
        runner=FakeRunner([[pose]]),
        instrument_detector=FakeInstrumentDetector([instr]),
        shot_smoothing=0.0,
    )

    result = director.process(_frame())

    assert isinstance(result, DirectorFrame)
    assert len(result.musicians) == 1
    assert result.instruments == [instr]
    # No smoothing -> shot equals the raw framing of the labeled musicians.
    expected = choose_shot(result.musicians, FRAME_W, FRAME_H)
    np.testing.assert_allclose(result.shot.box, expected.box)


def test_unassociated_instruments_are_not_exposed_for_overlay():
    pose = _pose((800, 300, 300, 500))
    near = InstrumentDetection("guitar", 0.8, np.array([820.0, 600.0, 200.0, 200.0]))
    far = InstrumentDetection("saxophone", 0.9, np.array([20.0, 20.0, 40.0, 40.0]))
    director = ShotDirector(
        runner=FakeRunner([[pose]]),
        instrument_detector=FakeInstrumentDetector([near, far]),
        shot_smoothing=0.0,
    )

    result = director.process(_frame())

    assert result.instruments == [near]
    assert result.musicians[0].instrument is near


def test_shot_smoothing_blends_with_previous_frame():
    runner = FakeRunner([[_pose((100, 100, 200, 400))], [_pose((1500, 400, 300, 500))]])
    director = ShotDirector(
        runner=runner,
        instrument_detector=FakeInstrumentDetector([]),
        shot_smoothing=0.9,
        instrument_stride=100,  # keep instruments out of the way
    )

    first = director.process(_frame())
    second = director.process(_frame())

    raw_second = choose_shot(second.musicians, FRAME_W, FRAME_H)
    expected = 0.9 * first.shot.box + 0.1 * raw_second.box
    np.testing.assert_allclose(second.shot.box, expected)
    # Smoothing actually moved the box away from the raw framing.
    assert not np.allclose(second.shot.box, raw_second.box)


def test_invalid_instrument_stride_raises():
    with pytest.raises(ValueError):
        ShotDirector(
            runner=FakeRunner([[]]),
            instrument_detector=FakeInstrumentDetector([]),
            instrument_stride=0,
        )


# --- Shot hold + transitions ---------------------------------------------------
#
# Two musicians are always on stage; their box sizes swap at a stimulus frame so
# the free-running chooser flips from framing musician 0 to musician 1. The hold
# and transition machinery is asserted against that flip.

_BIG_A = _pose((100, 100, 600, 600))
_SMALL_B = _pose((1500, 800, 80, 80))
_SMALL_A = _pose((100, 100, 80, 80))
_BIG_B = _pose((1400, 300, 600, 600))


def _switch_director(pose_lists, **kwargs):
    return ShotDirector(
        runner=FakeRunner(pose_lists),
        instrument_detector=FakeInstrumentDetector([]),
        shot_smoothing=0.0,
        instrument_stride=100,
        **kwargs,
    )


def _run(director, frames):
    return [director.process(_frame()) for _ in range(frames)]


def _swap_at(stimulus_frame):
    """Pose lists where the dominant musician flips at ``stimulus_frame``."""
    return [[_BIG_A, _SMALL_B]] * stimulus_frame + [[_SMALL_A, _BIG_B]]


def test_without_hold_the_shot_flips_at_the_stimulus_frame():
    director = _switch_director(_swap_at(3))
    frames = _run(director, 6)
    identities = [shot_identity(f.shot) for f in frames]
    assert identities[0] == identities[2]
    assert identities[3] != identities[2]
    assert all(f.transition is None for f in frames)


def test_shot_hold_defers_the_switch_until_the_hold_expires():
    director = _switch_director(_swap_at(3), shot_hold_frames=8)
    frames = _run(director, 12)
    identities = [shot_identity(f.shot) for f in frames]
    assert len(set(identities[:9])) == 1  # held through frame 8
    assert identities[9] != identities[0]  # released once the hold expired
    assert len(set(identities[9:])) == 1  # and committed to the new shot


def test_held_shot_keeps_tracking_its_subject():
    # Musician 0 shrinks at frame 2 but stays committed; the crop must follow the
    # fresh (smaller) box rather than freezing the frame-0 geometry.
    director = _switch_director(_swap_at(2), shot_hold_frames=20)
    frames = _run(director, 5)
    identities = [shot_identity(f.shot) for f in frames]
    assert len(set(identities)) == 1
    assert not np.allclose(frames[1].shot.box, frames[3].shot.box)


def test_crossfade_transition_reports_progress_and_outgoing_box():
    director = _switch_director(
        _swap_at(1),
        shot_hold_frames=2,
        transition_frames=4,
        transition_style="crossfade",
    )
    frames = _run(director, 9)
    # Hold of 2 frames -> the switch commits on frame 3; 4 transition frames.
    assert [f.transition is not None for f in frames] == [
        False, False, False, True, True, True, True, False, False,
    ]  # fmt: skip
    active = [f.transition for f in frames[3:7]]
    progresses = [t.progress for t in active]
    assert all(b > a for a, b in zip(progresses, progresses[1:], strict=False))
    assert progresses[-1] == 1.0
    assert all(t.style == "crossfade" for t in active)
    np.testing.assert_allclose(active[0].from_box, frames[2].shot.box)
    # Crossfade leaves the shot box on the incoming crop; the renderer blends.
    np.testing.assert_allclose(frames[6].shot.box, frames[7].shot.box)


def test_glide_transition_interpolates_the_shot_box():
    director = _switch_director(
        _swap_at(1),
        shot_hold_frames=2,
        transition_frames=4,
        transition_style="glide",
    )
    frames = _run(director, 9)
    active = [f for f in frames if f.transition is not None]
    assert len(active) == 4
    for f in active:
        expected = lerp_box(
            f.transition.from_box, director._shot_box, f.transition.progress
        )
        # _shot_box (the EMA target) is static here, so each glide frame must sit
        # exactly on the eased segment between the outgoing and incoming crops.
        np.testing.assert_allclose(f.shot.box, expected)
    np.testing.assert_allclose(active[-1].shot.box, director._shot_box)


def test_losing_all_subjects_forces_a_switch_despite_the_hold():
    pose_lists = [[_BIG_A, _SMALL_B]] * 3 + [[]]
    director = _switch_director(pose_lists, shot_hold_frames=50, transition_frames=3)
    frames = _run(director, 6)
    identities = [shot_identity(f.shot) for f in frames]
    assert identities[3] != identities[2]  # forced despite the 50-frame hold
    assert frames[3].transition is not None  # and the change is animated


def test_invalid_transition_style_raises():
    with pytest.raises(ValueError):
        ShotDirector(
            runner=FakeRunner([[]]),
            instrument_detector=FakeInstrumentDetector([]),
            transition_style="wipe",
        )
