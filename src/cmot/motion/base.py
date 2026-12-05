"""Motion model interfaces shared by all trackers.

Two levels:

* ``MotionModel`` - one instance per track (SORT, OC-SORT). Owns the state,
  predicts it forward and corrects it with observations. Works in its own
  measurement space ``z`` (for ``kf_cv_xysr``: ``z = [cx, cy, area, aspect]``).
  ByteTrack instead predicts all tracks at once with a batch filter
  (``kf_cv_xyah.KFConstantVelocityXYAH``).
* ``InteractionModel`` - one instance per tracker. Before the prediction step it
  receives the centres and velocities of all tracks and returns a per-track
  control input, a centre acceleration (e.g. boids). The default returns no
  control, which is the original tracker.
"""
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class MotionModel(ABC):
    """Per-track motion model."""

    @abstractmethod
    def __init__(self, box_xyxy: np.ndarray, **params: Any) -> None:
        """Initialise the state from the first observed box."""

    # --- measurement space -------------------------------------------------
    @abstractmethod
    def box_to_measurement(self, box_xyxy: np.ndarray) -> np.ndarray:
        """Box ``[x1, y1, x2, y2]`` -> measurement column vector ``z``."""

    @abstractmethod
    def measurement_to_cxcywh(self, z: np.ndarray) -> tuple[float, float, float, float]:
        """Measurement -> ``(cx, cy, w, h)``; used to build ORU virtual trajectories."""

    @abstractmethod
    def cxcywh_to_measurement(self, cx: float, cy: float, w: float, h: float) -> np.ndarray:
        """``(cx, cy, w, h)`` -> measurement column vector."""

    # --- filtering ---------------------------------------------------------
    @abstractmethod
    def predict(self, control: np.ndarray | None = None, guard: bool = True) -> None:
        """Advance the state by one frame.

        ``guard`` applies model-specific safety clamps (e.g. keeping the area
        positive). OC-SORT's ORU replay calls ``predict(guard=False)`` because
        the reference implementation steps the bare filter there.
        """

    @abstractmethod
    def update(self, z: np.ndarray | None) -> None:
        """Correct the state with measurement ``z``; ``None`` marks a missed frame."""

    @abstractmethod
    def box(self) -> np.ndarray:
        """Current state as a box ``[x1, y1, x2, y2]``, shape ``(4,)``."""

    def centre(self) -> np.ndarray:
        """Box centre ``(cx, cy)`` in pixels (for interaction models)."""
        x1, y1, x2, y2 = self.box()
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

    def velocity(self) -> np.ndarray:
        """Centre velocity ``(vx, vy)`` in pixels per frame (for interaction models)."""
        raise NotImplementedError

    # --- ORU support -------------------------------------------------------
    @abstractmethod
    def snapshot(self) -> Any:
        """Return an opaque copy of everything needed to roll the state back."""

    @abstractmethod
    def restore(self, snap: Any) -> None:
        """Roll the state back to a previous ``snapshot()``."""


class InteractionModel(ABC):
    """Scene-level hook that gives each track a control input before prediction.

    ``centres`` and ``velocities`` are ``(n, 2)`` arrays in pixels and pixels per
    frame, one row per track, taken from the estimates before any track is predicted.
    """

    @abstractmethod
    def compute_controls(self, centres: np.ndarray, velocities: np.ndarray) -> list[np.ndarray | None]:
        """Return one ``(2, 1)`` control per track (``None`` = no control for that track)."""

    def compute_oru_controls(self, centres: np.ndarray, velocities: np.ndarray) -> list[np.ndarray | None]:
        """Controls a lost track records for OC-SORT's ORU re-update (``None`` = linear ORU)."""
        return [None] * len(centres)


class NoInteraction(InteractionModel):
    """Independent tracks, as in the original trackers."""

    def compute_controls(self, centres, velocities):
        return [None] * len(centres)
