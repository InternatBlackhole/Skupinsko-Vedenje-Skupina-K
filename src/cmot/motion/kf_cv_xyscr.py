"""Constant-velocity Kalman filter in (cx, cy, area, confidence, aspect) space (Hybrid-SORT).

Hybrid-SORT's ``KalmanFilterNew_score_new`` with the matrices of its
``KalmanBoxTracker``: OC-SORT's filter with the detection confidence c added as
a fifth measurement and a sixth state with its own velocity, so the filter also
predicts how confident the next detection of the track will be:

    state       x = [cx, cy, s, c, r, vcx, vcy, vs, vc]     s = w*h (area), r = w/h
    measurement z = [cx, cy, s, c, r]

The predict / update steps are those of ``kalman.KalmanFilter`` (identical to
the official code). As in ``kf_cv_xysr``, an interaction model may pass a centre
acceleration a as a control input, x = F x + B a: the centre moves by a/2 and its
velocity changes by a. Without a control the prediction is the original one.
"""
import numpy as np

from cmot.motion.base import MotionModel
from cmot.motion.kalman import KalmanFilter

_F = np.array(
    [
        [1, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1],
    ],
    dtype=np.float64,
)
_B = np.zeros((9, 2))
_B[[0, 1], [0, 1]] = 0.5
_B[[5, 6], [0, 1]] = 1.0
_H = np.eye(5, 9)


def det_to_z(det: np.ndarray, aspect_eps: float = 1e-6) -> np.ndarray:
    """[x1, y1, x2, y2, score] -> [cx, cy, s, c, r] (official ``convert_bbox_to_z``)."""
    w = det[2] - det[0]
    h = det[3] - det[1]
    x = det[0] + w / 2.0
    y = det[1] + h / 2.0
    s = w * h
    r = w / float(h + aspect_eps)
    return np.array([x, y, s, det[4], r]).reshape((5, 1))


def x_to_box(x: np.ndarray) -> np.ndarray:
    """State -> [x1, y1, x2, y2] (official ``convert_x_to_bbox``)."""
    w = np.sqrt(x[2] * x[4])
    h = x[2] / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]).reshape(4)


class KFConstantVelocityXYSCR(MotionModel):
    def __init__(
        self,
        det: np.ndarray,
        r_scale_scr: float = 10.0,
        p_scale_velocity: float = 1000.0,
        p_scale: float = 10.0,
        q_scale_vc: float = 0.01,
        q_scale_vs: float = 0.01,
        q_scale_velocity: float = 0.01,
        aspect_eps: float = 1e-6,
    ):
        kf = KalmanFilter(dim_x=9, dim_z=5)
        kf.F = _F
        kf.B = _B
        kf.H = _H
        kf.R[2:, 2:] *= r_scale_scr         # area / confidence / aspect measurements are noisier
        kf.P[5:, 5:] *= p_scale_velocity    # velocities are unobserved at birth
        kf.P *= p_scale
        kf.Q[-1, -1] *= q_scale_vc
        kf.Q[-2, -2] *= q_scale_vs
        kf.Q[5:, 5:] *= q_scale_velocity
        kf.x[:5] = det_to_z(det, aspect_eps)
        self.kf = kf
        self.aspect_eps = aspect_eps

    def box_to_measurement(self, det):
        """Detection ``[x1, y1, x2, y2, score]`` -> ``z`` (the score is measured too)."""
        return det_to_z(det, self.aspect_eps)

    def measurement_to_cxcywh(self, z):
        cx, cy, s, _, r = np.asarray(z).flatten()
        return cx, cy, np.sqrt(s * r), np.sqrt(s / r)

    def cxcywh_to_measurement(self, cx, cy, w, h):
        raise NotImplementedError("z includes the confidence; Hybrid-SORT's ORU interpolates it")

    def predict(self, control=None, guard=True):
        # Keep the predicted area non-negative (official KalmanBoxTracker.predict).
        if guard and (self.kf.x[7] + self.kf.x[2]) <= 0:
            self.kf.x[7] *= 0.0
        self.kf.predict(control)

    def update(self, z):
        self.kf.update(z)

    def box(self):
        return x_to_box(self.kf.x)

    def centre(self):
        return self.kf.x[0:2, 0].copy()

    def velocity(self):
        return self.kf.x[5:7, 0].copy()

    def confidence(self) -> np.ndarray:
        """Predicted detection confidence, shape ``(1,)`` as in the official code."""
        return self.kf.x[3].copy()

    def snapshot(self):
        return self.kf.snapshot()

    def restore(self, snap):
        self.kf.restore(snap)
