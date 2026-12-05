"""Boids interaction model (Reynolds 1987; formulation of Reynolds 1999).

Before every prediction, each track perceives the other tracks within a radius
``radius`` and a field of view ``fov_deg`` around its heading, and its
neighbours exert three unit-length drives:

    attraction  F_A = norm(mean(c_j) - c_i)                  (cohesion)
    repulsion   F_R = norm(sum((c_i - c_j) / |c_i - c_j|^2))  (separation)
    alignment   F_P = norm(mean(v_j) - v_i)

where c and v are the centre and velocity of each track's estimate at t-1 and
norm(x) = x / |x| (0 for x = 0). Their weighted sum is the acceleration

    a_i = w_A F_A + w_R F_R + w_P F_P     (0 without neighbours)

in pixels per frame^2, which the Kalman filter applies as a control input. All
accelerations are computed from the same estimates before any track is
predicted, so the result does not depend on the order of the tracks.

With ``k_nearest`` set, the neighbourhood is topological instead (Ballerini et al.
2008): the k nearest tracks in the field of view, whatever their distance, and
``radius`` is not used.

A second set of weights (``oru_w_*``, zero by default) gives the accelerations
used by OC-SORT's ORU to re-update a re-found track (see
``trackers/ocsort/oru.py``); the neighbourhood is the same.
"""
import numpy as np

from cmot.motion.base import InteractionModel


def _normalise(x: np.ndarray) -> np.ndarray:
    """Row-wise ``x / |x|``; rows with zero norm stay zero."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


class BoidsInteraction(InteractionModel):
    def __init__(
        self,
        radius: float = 300.0,
        fov_deg: float = 150.0,
        w_attraction: float = 0.1,
        w_repulsion: float = 0.1,
        w_alignment: float = 0.1,
        oru_w_attraction: float = 0.0,
        oru_w_repulsion: float = 0.0,
        oru_w_alignment: float = 0.0,
        k_nearest: int | None = None,
    ):
        self.radius = radius                          # r_v, pixels
        self.cos_fov = np.cos(np.deg2rad(fov_deg))    # phi, half-angle from the heading
        self.w_attraction = w_attraction              # w_A, pixels / frame^2
        self.w_repulsion = w_repulsion                # w_R
        self.w_alignment = w_alignment                # w_P
        self.oru_weights = (oru_w_attraction, oru_w_repulsion, oru_w_alignment)
        self.k_nearest = k_nearest                    # topological neighbourhood (None = metric)

    def compute_controls(self, centres: np.ndarray, velocities: np.ndarray) -> list[np.ndarray | None]:
        return self._controls(centres, velocities, (self.w_attraction, self.w_repulsion, self.w_alignment))

    def compute_oru_controls(self, centres: np.ndarray, velocities: np.ndarray) -> list[np.ndarray | None]:
        if not any(self.oru_weights):
            return [None] * len(centres)
        return self._controls(centres, velocities, self.oru_weights)

    def _controls(self, centres, velocities, weights: tuple[float, float, float]) -> list[np.ndarray | None]:
        n = len(centres)
        if n < 2:
            return [None] * n
        w_attraction, w_repulsion, w_alignment = weights
        c = np.asarray(centres, dtype=np.float64).reshape(n, 2)
        v = np.asarray(velocities, dtype=np.float64).reshape(n, 2)
        heading = _normalise(v)

        offset = c[None, :, :] - c[:, None, :]                 # offset[i, j] = c_j - c_i
        dist = np.linalg.norm(offset, axis=2)
        direction = np.divide(offset, dist[..., None], out=np.zeros_like(offset), where=dist[..., None] > 0)
        in_view = np.einsum("ijk,ik->ij", direction, heading) > self.cos_fov
        np.fill_diagonal(in_view, False)
        if self.k_nearest is None:
            neighbours = (dist <= self.radius) & in_view
        else:
            # The k nearest tracks in view; all of them if fewer than k are in view.
            d_view = np.where(in_view, dist, np.inf)
            k = min(self.k_nearest, n - 1)
            kth = np.partition(d_view, k - 1, axis=1)[:, k - 1]
            neighbours = in_view & (d_view <= kth[:, None])

        count = neighbours.sum(axis=1)
        has = count > 0
        safe_count = np.maximum(count, 1)[:, None]
        mask = neighbours[..., None]

        mean_c = (mask * c[None, :, :]).sum(axis=1) / safe_count
        mean_v = (mask * v[None, :, :]).sum(axis=1) / safe_count
        # Repulsion: each neighbour pushes away with magnitude 1 / distance; coincident centres push nowhere.
        push = np.divide(-offset, (dist**2)[..., None], out=np.zeros_like(offset), where=dist[..., None] > 0)
        repulsion = (mask * push).sum(axis=1)

        accel = (
            w_attraction * _normalise(mean_c - c)
            + w_repulsion * _normalise(repulsion)
            + w_alignment * _normalise(mean_v - v)
        )
        return [accel[i].reshape(2, 1) if has[i] else None for i in range(n)]
