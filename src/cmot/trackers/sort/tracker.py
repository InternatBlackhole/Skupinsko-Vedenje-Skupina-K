"""SORT (Bewley et al., ICIP 2016, arXiv:1602.00763).

A port of the official ``Sort.update`` (abewley/sort, ``sort.py``). Per frame:

    1. every track predicts its box with a constant-velocity Kalman filter
    2. detections are matched to the predicted boxes by IoU (Hungarian algorithm)
    3. matched tracks are updated; unmatched detections start new tracks
    4. tracks with at least ``min_hits`` consecutive hits (or all tracks in the
       first ``min_hits`` frames) are reported; tracks unmatched for more than
       ``max_age`` frames are deleted

All detections are used, whatever their score. Reported boxes are the Kalman
state. The official global id counter is replaced by a per-tracker one, so
ids restart at 1 for every sequence.

The motion model is pluggable (``cmot.motion``): an interaction model such as
boids may add an acceleration to every track's prediction as a control input.
Without one (the default), or with all its weights zero, the outputs match the
official code exactly.
"""
import numpy as np

from cmot.motion import build_interaction, build_motion_factory
from cmot.trackers.base import Tracker
from cmot.trackers.sort.association import associate
from cmot.trackers.sort.config import SORTConfig


class SORTTrack:
    """The official ``KalmanBoxTracker`` with a pluggable motion model."""

    def __init__(self, bbox: np.ndarray, track_id: int, motion_factory):
        self.motion = motion_factory(bbox[:4])
        self.id = track_id
        self.time_since_update = 0
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def predict(self, control: np.ndarray | None = None) -> np.ndarray:
        self.motion.predict(control)
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.motion.box()

    def update(self, bbox: np.ndarray) -> None:
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.motion.update(self.motion.box_to_measurement(bbox))

    def box(self) -> np.ndarray:
        return self.motion.box()


class SORT(Tracker):
    def __init__(self, cfg: SORTConfig | None = None):
        self.cfg = cfg or SORTConfig()
        self.motion_factory = build_motion_factory(self.cfg.motion)
        self.interaction = build_interaction(self.cfg.motion)
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict) -> "SORT":
        return cls(SORTConfig.from_dict(cfg))

    def reset(self) -> None:
        self.tracks: list[SORTTrack] = []
        self.frame_count = 0
        self._next_id = 0

    def update(self, dets: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        self.frame_count += 1
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)

        centres = np.array([t.motion.centre() for t in self.tracks]).reshape(-1, 2)
        velocities = np.array([t.motion.velocity() for t in self.tracks]).reshape(-1, 2)
        controls = self.interaction.compute_controls(centres, velocities)
        trks = np.zeros((len(self.tracks), 5))
        to_del = []
        for t, track in enumerate(self.tracks):
            pos = track.predict(controls[t])
            trks[t] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.tracks.pop(t)

        matched, unmatched_dets, _ = associate(dets, trks, cfg.iou_threshold)
        for d, t in matched:
            self.tracks[t].update(dets[d, :])
        for d in unmatched_dets:
            self.tracks.append(SORTTrack(dets[d, :], self._next_id, self.motion_factory))
            self._next_id += 1

        ret = []
        i = len(self.tracks)
        for track in reversed(self.tracks):
            if track.time_since_update < 1 and (
                track.hit_streak >= cfg.min_hits or self.frame_count <= cfg.min_hits
            ):
                ret.append(np.concatenate((track.box(), [track.id + 1])).reshape(1, -1))  # MOT ids start at 1
            i -= 1
            if track.time_since_update > cfg.max_age:
                self.tracks.pop(i)
        if ret:
            return np.concatenate(ret)
        return np.empty((0, 5))
