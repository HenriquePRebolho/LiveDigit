"""Stateful auto-shot director: the top-level loop that turns a frame stream into
framed shots.

It composes the pieces built in earlier stages and owns the *temporal* concerns that
make an automatic camera watchable:

- **Pose** — delegated to ``VideoPoseRunner`` (which already handles detector/pose
  striding and box smoothing).
- **Instruments** — ``InstrumentDetector`` is expensive (OWLv2 on CPU), so it runs
  only every ``instrument_stride`` frames; the last instruments are reused between.
- **Labeling** — ``label_musicians`` ties instruments to poses and assigns roles.
- **Framing** — ``choose_shot`` picks the aspect-correct crop, and the director
  **smooths that crop across frames** (EMA) so the shot pans/zooms instead of
  snapping. Drawing and file I/O stay with the caller.
- **Shot hold & transitions** — optionally, a committed shot is held for a minimum
  number of frames before the director may cut away, and shot changes can be
  animated (crossfade or camera glide) instead of hard-cutting. Both are disabled
  by default, so the director behaves exactly as before unless asked.

The runner and instrument detector are injectable, so the whole loop is testable with
fakes and no model weights, and the deployment team can swap either component.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from .config import Config
from .framing import (
    Shot,
    TransitionInfo,
    choose_shot,
    lerp_box,
    shot_identity,
    smoothstep,
)

_TRANSITION_STYLES = ("crossfade", "glide")


@dataclass
class DirectorFrame:
    """The director's output for one frame.

    Attributes:
        musicians: Labeled musicians (pose + posture + instrument + role).
        instruments: Instruments associated with musicians this frame. Raw detections
            are still used internally for association, but unassigned boxes are not
            exposed to the overlay/shot layer.
        shot: The smoothed ``Shot`` to crop to (see ``framing``).
        transition: Progress of an in-flight shot change, or ``None`` outside one.
            For ``"glide"`` the shot box already carries the interpolated camera
            position; for ``"crossfade"`` the renderer blends ``transition.from_box``
            with ``shot.box`` at ``transition.progress``.
    """

    musicians: list
    instruments: list
    shot: Shot
    transition: TransitionInfo | None = None


class ShotDirector:
    """Drive pose + instrument + framing over a frame stream, with temporal state.

    Args:
        config: Model / selection configuration. A default ``Config`` is used if
            omitted.
        instrument_stride: Run instrument detection every Nth processed frame,
            reusing the previous instruments in between. ``1`` runs it every frame.
        shot_smoothing: EMA blend of the crop box with the previous frame's, in
            ``[0, 0.95]``; ``0`` disables smoothing (the shot snaps each frame).
        margin, max_zoom, group_ratio: Framing knobs forwarded to ``choose_shot``.
        min_association: Threshold forwarded to ``label_musicians``.
        shot_hold_frames: Minimum frames a committed shot is held before the
            director may switch to a different shot. ``0`` (default) disables the
            hold — the shot choice may change every frame, as before.
        transition_frames: Frames over which a shot change is animated. ``0``
            (default) disables transitions (hard cuts).
        transition_style: ``"crossfade"`` (renderer blends outgoing/incoming crops)
            or ``"glide"`` (the shot box travels from the old crop to the new one).
        runner: Optional object with ``.process(frame_bgr) -> [PersonPose]``.
            Defaults to ``VideoPoseRunner(config)``. Injectable for testing/swapping.
        instrument_detector: Optional object with ``.detect(image) ->
            [InstrumentDetection]``. Defaults to ``InstrumentDetector(config)``.
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        instrument_stride: int = 15,
        shot_smoothing: float = 0.8,
        margin: float = 0.15,
        max_zoom: float = 2.5,
        group_ratio: float = 0.8,
        min_association: float = 0.1,
        shot_hold_frames: int = 0,
        transition_frames: int = 0,
        transition_style: str = "crossfade",
        runner=None,
        instrument_detector=None,
    ) -> None:
        if instrument_stride < 1:
            raise ValueError("instrument_stride must be >= 1")
        if shot_hold_frames < 0:
            raise ValueError("shot_hold_frames must be >= 0")
        if transition_frames < 0:
            raise ValueError("transition_frames must be >= 0")
        if transition_style not in _TRANSITION_STYLES:
            raise ValueError(f"transition_style must be one of {_TRANSITION_STYLES}")

        self.config = config or Config()
        self.instrument_stride = instrument_stride
        self.shot_smoothing = min(max(shot_smoothing, 0.0), 0.95)
        self.margin = margin
        self.max_zoom = max_zoom
        self.group_ratio = group_ratio
        self.min_association = min_association
        self.shot_hold_frames = shot_hold_frames
        self.transition_frames = transition_frames
        self.transition_style = transition_style

        if runner is None:
            from .runner import VideoPoseRunner

            runner = VideoPoseRunner(self.config)
        self.runner = runner

        if instrument_detector is None:
            from .instruments import InstrumentDetector

            instrument_detector = InstrumentDetector(self.config)
        self.instrument_detector = instrument_detector

        self.reset()

    def reset(self) -> None:
        """Clear temporal state so the next frame starts a fresh sequence."""
        self._frame_index = 0
        self._last_instruments: list = []
        self._shot_box: np.ndarray | None = None
        self._shot_history: list[str] = []
        self._committed_key: tuple[str, str, tuple[int, ...]] | None = None
        self._frames_since_commit = 0
        self._transition_from: np.ndarray | None = None
        self._transition_elapsed = 0

    def _smooth_shot(self, shot: Shot) -> Shot:
        """EMA-blend the new crop box with the previous frame's to damp shot motion."""
        if self.shot_smoothing <= 0.0 or self._shot_box is None:
            self._shot_box = np.asarray(shot.box, dtype=float)
            return shot
        blended = self.shot_smoothing * self._shot_box + (
            1.0 - self.shot_smoothing
        ) * np.asarray(shot.box, dtype=float)
        self._shot_box = blended
        return Shot(
            box=blended,
            score=shot.score,
            musician_indices=shot.musician_indices,
            shot_type=shot.shot_type,
            description=shot.description,
        )

    def process(self, frame_bgr: np.ndarray) -> DirectorFrame:
        """Process one BGR frame and return the labeled musicians and smoothed shot.

        Frames must be fed in order; the internal counters drive instrument striding
        and shot smoothing.
        """
        from PIL import Image

        from .musicians import label_musicians

        poses = self.runner.process(frame_bgr)

        if self._frame_index % self.instrument_stride == 0:
            image = Image.fromarray(frame_bgr[:, :, ::-1])  # BGR -> RGB
            self._last_instruments = self.instrument_detector.detect(image)
        instruments = self._last_instruments

        musicians = label_musicians(
            poses,
            instruments,
            min_association=self.min_association,
            kpt_threshold=self.config.kpt_threshold,
        )
        associated_instruments = [
            musician.instrument for musician in musicians if musician.instrument
        ]

        height, width = frame_bgr.shape[:2]
        commit_machine_on = self.shot_hold_frames > 0 or self.transition_frames > 0
        holding = (
            commit_machine_on
            and self._committed_key is not None
            and self._frames_since_commit < self.shot_hold_frames
        )
        raw_shot = choose_shot(
            musicians,
            width,
            height,
            margin=self.margin,
            max_zoom=self.max_zoom,
            group_ratio=self.group_ratio,
            kpt_threshold=self.config.kpt_threshold,
            shot_history=self._shot_history,
            hold_key=self._committed_key if holding else None,
        )

        transition: TransitionInfo | None = None
        if commit_machine_on:
            key = shot_identity(raw_shot)
            if key != self._committed_key:
                # Commit a switch: first frame, hold expiry, or the held shot
                # vanished. Freeze the outgoing crop for the transition and re-seed
                # the EMA so the incoming shot starts from its own raw box (a cut).
                if self._committed_key is not None and self._shot_box is not None:
                    if self.transition_frames > 0:
                        self._transition_from = self._shot_box.copy()
                        self._transition_elapsed = 0
                    self._shot_box = None
                self._committed_key = key
                self._frames_since_commit = 0
            else:
                self._frames_since_commit += 1

        shot = self._smooth_shot(raw_shot)

        if self._transition_from is not None:
            progress = smoothstep(
                (self._transition_elapsed + 1) / self.transition_frames
            )
            if self.transition_style == "glide":
                # The camera travels; the EMA state keeps tracking the destination.
                shot = Shot(
                    box=lerp_box(self._transition_from, shot.box, progress),
                    score=shot.score,
                    musician_indices=shot.musician_indices,
                    shot_type=shot.shot_type,
                    description=shot.description,
                )
            transition = TransitionInfo(
                from_box=self._transition_from,
                progress=progress,
                style=self.transition_style,
            )
            self._transition_elapsed += 1
            if self._transition_elapsed >= self.transition_frames:
                self._transition_from = None

        # Update history every ~1 second (assuming 30fps) to avoid rapid switching
        # but still encourage variety over time. Skip frame 0 so the first shots
        # are chosen without a variety penalty (keeps early smoothing predictable).
        if self._frame_index > 0 and self._frame_index % 30 == 0:
            self._shot_history.append(raw_shot.description)
            if len(self._shot_history) > 20:
                self._shot_history.pop(0)

        self._frame_index += 1
        return DirectorFrame(
            musicians=musicians,
            instruments=associated_instruments,
            shot=shot,
            transition=transition,
        )

    def run(
        self, frames: Iterable[tuple[int, np.ndarray]]
    ) -> Iterator[tuple[int, np.ndarray, DirectorFrame]]:
        """Yield ``(index, frame_bgr, DirectorFrame)`` for each ``(index, frame)`` in.

        Pairs with ``iter_video_frames``; the caller draws overlays and/or applies the
        zoom and writes the result.
        """
        for index, frame_bgr in frames:
            yield index, frame_bgr, self.process(frame_bgr)
