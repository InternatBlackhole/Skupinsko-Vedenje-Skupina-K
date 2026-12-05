"""Constant-velocity Kalman filter in (cx, cy, aspect, height) space (from DeepSORT).

A port of the official ByteTrack ``yolox/tracker/kalman_filter.py`` with the same
operations in the same order, so the results are bit-identical:

    state       x = [cx, cy, a, h, vcx, vcy, va, vh]     a = w / h
    measurement z = [cx, cy, a, h]

Unlike SORT / OC-SORT, the noise is not fixed: the position and velocity
standard deviations are proportional to the box height h.

One filter object serves all tracks: ByteTrack keeps each track's mean and
covariance and predicts all tracks at once (``multi_predict``). As in
``kf_cv_xysr``, an interaction model may add a centre acceleration a per track
as a control input, x = F x + B a: the centre moves by a/2 and its velocity
changes by a (both states keep the centre at indices 0, 1 and its velocity at
4, 5). Without controls the prediction is the original one.
"""
import numpy as np
import scipy.linalg


# Control matrix: centre acceleration -> displacement a/2 and velocity change a (dt = 1).
_B = np.array(
    [
        [0.5, 0],
        [0, 0.5],
        [0, 0],
        [0, 0],
        [1, 0],
        [0, 1],
        [0, 0],
        [0, 0],
    ],
    dtype=np.float64,
)


class KFConstantVelocityXYAH:
    def __init__(self, std_weight_position: float = 1.0 / 20, std_weight_velocity: float = 1.0 / 160):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._control_mat = _B
        self._std_weight_position = std_weight_position
        self._std_weight_velocity = std_weight_velocity

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """New track from an unassociated measurement; velocities start at zero."""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]
        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """State distribution -> measurement space, plus the measurement noise."""
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov

    def multi_predict(
        self, mean: np.ndarray, covariance: np.ndarray, controls: list[np.ndarray | None] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict ``(N, 8)`` means and ``(N, 8, 8)`` covariances one frame ahead.

        ``controls`` holds one ``(2, 1)`` centre acceleration (or ``None``) per track.
        """
        std_pos = [
            self._std_weight_position * mean[:, 3],
            self._std_weight_position * mean[:, 3],
            1e-2 * np.ones_like(mean[:, 3]),
            self._std_weight_position * mean[:, 3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[:, 3],
            self._std_weight_velocity * mean[:, 3],
            1e-5 * np.ones_like(mean[:, 3]),
            self._std_weight_velocity * mean[:, 3],
        ]
        sqr = np.square(np.r_[std_pos, std_vel]).T
        motion_cov = np.asarray([np.diag(sqr[i]) for i in range(len(mean))])
        mean = np.dot(mean, self._motion_mat.T)
        if controls is not None:
            for i, a in enumerate(controls):
                if a is not None:
                    mean[i] = mean[i] + np.dot(self._control_mat, a).ravel()
        left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
        covariance = np.dot(left, self._motion_mat.T) + motion_cov
        return mean, covariance

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Correct the state with a measurement (Cholesky solve, as in the official code)."""
        projected_mean, projected_cov = self.project(mean, covariance)
        chol_factor, lower = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower), np.dot(covariance, self._update_mat.T).T, check_finite=False
        ).T
        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((kalman_gain, projected_cov, kalman_gain.T))
        return new_mean, new_covariance

    @staticmethod
    def centre(mean: np.ndarray) -> np.ndarray:
        """Box centre ``(cx, cy)`` of a state mean."""
        return mean[0:2].copy()

    @staticmethod
    def velocity(mean: np.ndarray) -> np.ndarray:
        """Centre velocity ``(vcx, vcy)`` of a state mean, pixels per frame."""
        return mean[4:6].copy()
