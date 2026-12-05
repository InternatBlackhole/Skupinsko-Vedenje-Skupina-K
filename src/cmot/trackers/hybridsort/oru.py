"""Observation-centric re-update (ORU) of Hybrid-SORT.

As in OC-SORT (see ``trackers/ocsort/oru.py``): when a lost track is found
again, its filter is rolled back to the moment it was lost and the gap is
replayed with a linear virtual trajectory between the last observation and the
new one. Hybrid-SORT's measurement also holds the detection confidence c, which
is interpolated linearly along the trajectory as well (official
``KalmanFilterNew_score_new.unfreeze``).
"""
import numpy as np

from cmot.motion.base import MotionModel


class ConfidenceORU:
    """Wraps a track's motion model and routes every per-frame update through ORU."""

    def __init__(self, motion: MotionModel):
        self.motion = motion
        self.history: list[np.ndarray | None] = []  # one measurement (or None) per update call
        self.observed = False
        self._saved = None  # (motion snapshot, history) taken when the track got lost

    def update(self, z: np.ndarray | None) -> None:
        self.history.append(z)
        if z is None:
            if self.observed:
                self._saved = (self.motion.snapshot(), list(self.history))
            self.observed = False
            self.motion.update(None)
            return
        if not self.observed:
            self._re_update()
        self.observed = True
        self.motion.update(z)

    def _re_update(self) -> None:
        if self._saved is None:
            return
        new_history = self.history
        snap, saved_history = self._saved
        self._saved = None
        self.motion.restore(snap)
        self.history = saved_history[:-1]

        observed_at = [i for i, z in enumerate(new_history) if z is not None]
        index1, index2 = observed_at[-2], observed_at[-1]
        x1, y1, s1, c1, r1 = np.asarray(new_history[index1]).flatten()
        x2, y2, s2, c2, r2 = np.asarray(new_history[index2]).flatten()
        w1, h1 = np.sqrt(s1 * r1), np.sqrt(s1 / r1)
        w2, h2 = np.sqrt(s2 * r2), np.sqrt(s2 / r2)
        gap = index2 - index1
        dx, dy = (x2 - x1) / gap, (y2 - y1) / gap
        dw, dh = (w2 - w1) / gap, (h2 - h1) / gap
        dc = (c2 - c1) / gap
        for i in range(gap):
            x, y = x1 + (i + 1) * dx, y1 + (i + 1) * dy
            w, h = w1 + (i + 1) * dw, h1 + (i + 1) * dh
            c = c1 + (i + 1) * dc
            virtual = np.array([x, y, w * h, c, w / float(h)]).reshape((5, 1))
            self.history.append(virtual)
            self.motion.update(virtual)
            if i != gap - 1:
                self.motion.predict(guard=False)
