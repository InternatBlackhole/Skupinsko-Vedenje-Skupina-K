"""Persistent turning walker (Gautrais et al. 2012, PLoS Comput. Biol. 8: e1002678).

A model fitted to trajectories of schooling fish: a fish keeps its speed and
relaxes its turning speed towards a target set by its neighbours (Eqs. 1, 3, 6
of the paper; the wall-avoidance term is left out)::

    Omega_i = 1/n_i sum_j ( k_A d_ij sin(beta_ij) + k_O |v_i| sin(gamma_ij) )

beta_ij: angle from the heading of i to the direction of j (attraction, zero for
a neighbour straight ahead, growing with its distance); gamma_ij: angle from the
heading of i to the heading of j (alignment, growing with the swimming speed).
With the scalar cross product, d_ij sin(beta_ij) = d_i x (c_j - c_i) and
sin(gamma_ij) = d_i x d_j. The neighbours are those within ``radius`` and the
field of view, as in the boids model.

The Kalman state holds no turning speed, so we take the limit of fast relaxation
(turning speed = target) and leave the random term to the process noise: the
track turns by Omega_i per frame, with the control a = (R(Omega_i) - I) v that
keeps its speed. Without neighbours there is no control.
"""
import numpy as np

from cmot.motion.base import InteractionModel


def _normalise(x: np.ndarray) -> np.ndarray:
    """Row-wise ``x / |x|``; rows with zero norm stay zero."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Scalar 2D cross product a_x b_y - a_y b_x (positive: b is counter-clockwise of a)."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class PersistentTurningWalker(InteractionModel):
    def __init__(
        self,
        radius: float = 400.0,
        fov_deg: float = 90.0,
        k_attraction: float = 5e-4,
        k_alignment: float = 0.01,
    ):
        self.radius = radius                          # r_v, pixels
        self.cos_fov = np.cos(np.deg2rad(fov_deg))    # phi, half-angle from the heading
        self.k_attraction = k_attraction              # k_A, radians / (frame * pixel)
        self.k_alignment = k_alignment                # k_O, radians / pixel (times the speed: radians / frame)

    def compute_controls(self, centres: np.ndarray, velocities: np.ndarray) -> list[np.ndarray | None]:
        n = len(centres)
        if n < 2:
            return [None] * n
        c = np.asarray(centres, dtype=np.float64).reshape(n, 2)
        v = np.asarray(velocities, dtype=np.float64).reshape(n, 2)
        heading = _normalise(v)
        speed = np.linalg.norm(v, axis=1)

        offset = c[None, :, :] - c[:, None, :]                 # offset[i, j] = c_j - c_i
        dist = np.linalg.norm(offset, axis=2)
        direction = np.divide(offset, dist[..., None], out=np.zeros_like(offset), where=dist[..., None] > 0)
        in_view = np.einsum("ijk,ik->ij", direction, heading) > self.cos_fov
        np.fill_diagonal(in_view, False)
        neighbours = in_view & (dist <= self.radius)
        count = neighbours.sum(axis=1)

        attraction = _cross(heading[:, None, :], offset)                    # d_ij sin(beta_ij)
        alignment = _cross(heading[:, None, :], heading[None, :, :])        # sin(gamma_ij)
        terms = self.k_attraction * attraction + self.k_alignment * speed[:, None] * alignment
        omega = np.where(count > 0, (neighbours * terms).sum(axis=1) / np.maximum(count, 1), 0.0)

        controls: list[np.ndarray | None] = []
        for i in range(n):
            if count[i] == 0:
                controls.append(None)
                continue
            rot = np.array([[np.cos(omega[i]), -np.sin(omega[i])], [np.sin(omega[i]), np.cos(omega[i])]])
            controls.append(((rot - np.eye(2)) @ v[i]).reshape(2, 1))
        return controls
