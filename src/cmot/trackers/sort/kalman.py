"""Constant-velocity Kalman filter of SORT in (cx, cy, area, aspect) space.

The official code uses filterpy's ``KalmanFilter``; this is the same predict / update
with the same operation order (Joseph-form covariance update, ``np.linalg.inv``),
so the results are bit-identical:

    state       x = [cx, cy, s, r, vcx, vcy, vs]     s = w*h (area), r = w/h
    measurement z = [cx, cy, s, r]
"""
import numpy as np

_F = np.array(
    [
        [1, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1],
    ],
    dtype=np.float64,
)
_H = np.array(
    [
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ],
    dtype=np.float64,
)


def bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """[x1, y1, x2, y2] -> [cx, cy, s, r] as a (4, 1) column (no epsilon, unlike OC-SORT)."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    return np.array([cx, cy, w * h, w / float(h)]).reshape((4, 1))


def x_to_bbox(x: np.ndarray) -> np.ndarray:
    """State -> [x1, y1, x2, y2]."""
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]).reshape(4)


class KalmanBoxFilter:
    def __init__(self, bbox: np.ndarray):
        self.x = np.zeros((7, 1))
        self.F = _F
        self.H = _H
        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0          # area / aspect measurements are noisier
        self.P = np.eye(7)
        self.P[4:, 4:] *= 1000.0        # velocities are unobserved at birth
        self.P *= 10.0
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.x[:4] = bbox_to_z(bbox)
        self._I = np.eye(7)

    def predict(self) -> None:
        # Keep the predicted area non-negative.
        if (self.x[6] + self.x[2]) <= 0:
            self.x[6] *= 0.0
        self.x = np.dot(self.F, self.x)
        self.P = 1.0 * np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

    def update(self, z: np.ndarray) -> None:
        y = z - np.dot(self.H, self.x)
        PHT = np.dot(self.P, self.H.T)
        S = np.dot(self.H, PHT) + self.R
        K = np.dot(PHT, np.linalg.inv(S))
        self.x = self.x + np.dot(K, y)
        I_KH = self._I - np.dot(K, self.H)
        self.P = np.dot(np.dot(I_KH, self.P), I_KH.T) + np.dot(np.dot(K, self.R), K.T)
