"""A single Hybrid-SORT track (official ``KalmanBoxTracker`` with a pluggable motion model)."""
from typing import Callable

import numpy as np

from cmot.motion.base import MotionModel
from cmot.trackers.hybridsort.oru import ConfidenceORU

NO_OBSERVATION = np.array([-1, -1, -1, -1, -1])


def k_previous_obs(observations: dict, cur_age: int, k: int):
    if len(observations) == 0:
        return [-1, -1, -1, -1, -1]
    for i in range(k):
        dt = k - i
        if cur_age - dt in observations:
            return observations[cur_age - dt]
    return observations[max(observations.keys())]


def corner_direction(box1: np.ndarray, box2: np.ndarray, ix: int, iy: int) -> np.ndarray:
    """Normalised direction (dy, dx) between the same corner of two boxes."""
    x1, y1, x2, y2 = box1[ix], box1[iy], box2[ix], box2[iy]
    speed = np.array([y2 - y1, x2 - x1])
    norm = np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2) + 1e-6
    return speed / norm


CORNERS = {"lt": (0, 1), "rt": (0, 3), "lb": (2, 1), "rb": (2, 3)}


class HybridSortTrack:
    def __init__(self, det: np.ndarray, track_id: int, motion_factory: Callable[[np.ndarray], MotionModel],
                 delta_t: int = 3):
        self.id = track_id
        self.motion = motion_factory(det)
        self.oru = ConfidenceORU(self.motion)
        self.delta_t = delta_t
        self.time_since_update = 0
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.last_observation = NO_OBSERVATION
        self.observations: dict[int, np.ndarray] = {}
        self.velocities: dict[str, np.ndarray | None] = {c: None for c in CORNERS}  # per-corner direction
        self.confidence_pre = None
        self.confidence = det[-1]

    def predict(self, control, track_thresh: float):
        """Advance one frame; returns (box, Kalman-predicted confidence, extrapolated confidence)."""
        self.motion.predict(control)
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        kalman_score = np.clip(self.motion.confidence(), track_thresh, 1.0)
        if not self.confidence_pre:
            simple_score = np.clip(self.confidence, 0.1, track_thresh)
        else:
            simple_score = np.clip(self.confidence - (self.confidence_pre - self.confidence), 0.1, track_thresh)
        return self.motion.box(), kalman_score, simple_score

    def update(self, det: np.ndarray | None) -> None:
        if det is None:
            self.oru.update(None)
            self.confidence_pre = None
            return
        if self.last_observation.sum() >= 0:  # has a previous observation
            # Unlike OC-SORT, the directions to *all* observations of the last delta_t
            # frames are summed (not normalised again).
            summed = None
            for i in range(self.delta_t):
                previous_box = self.observations.get(self.age - i - 1)
                if previous_box is None:
                    continue
                step = {c: corner_direction(previous_box, det, *CORNERS[c]) for c in CORNERS}
                summed = step if summed is None else {c: summed[c] + step[c] for c in CORNERS}
            if summed is None:
                summed = {c: corner_direction(self.last_observation, det, *CORNERS[c]) for c in CORNERS}
            self.velocities = summed
        self.last_observation = det
        self.observations[self.age] = det
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.oru.update(self.motion.box_to_measurement(det))
        self.confidence_pre = self.confidence
        self.confidence = det[-1]

    def state_box(self) -> np.ndarray:
        return self.motion.box()
