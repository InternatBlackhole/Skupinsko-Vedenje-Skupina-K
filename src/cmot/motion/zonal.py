"""Zonal interaction model (Aoki 1982; Couzin et al. 2002, lecture L8 slide 2).

Each track perceives the other tracks in a field of view ``fov_deg`` around its
heading and divides them by distance into three non-overlapping zones:

    repulsion    d < r_r          D_R = -sum (c_j - c_i) / d_ij
    orientation  r_r <= d < r_o   D_O =  sum v_j / |v_j|
    attraction   r_o <= d < r_a   D_A =  sum (c_j - c_i) / d_ij

The desired direction D is selected by priority: D_R if any track is in the
zone of repulsion, otherwise D_O, D_A or (D_O + D_A) / 2 depending on which
zones are occupied; with all zones empty the track keeps its heading.

The model gives a direction, not a force: an individual keeps its speed and
turns towards D by at most ``max_turn_deg`` per frame. The control is the
velocity change performing this turn, a = (R(delta) - I) v, so the predicted
velocity keeps its speed; once the heading points along D the control is zero.
All controls are computed from the same estimates before any track is predicted.
"""
import numpy as np

from cmot.motion.base import InteractionModel


def _normalise(x: np.ndarray) -> np.ndarray:
    """Row-wise ``x / |x|``; rows with zero norm stay zero."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


class ZonalInteraction(InteractionModel):
    def __init__(
        self,
        r_repulsion: float = 20.0,
        r_orientation: float = 100.0,
        r_attraction: float = 400.0,
        fov_deg: float = 150.0,
        max_turn_deg: float = 5.0,
    ):
        self.r_repulsion = r_repulsion                  # r_r, pixels
        self.r_orientation = r_orientation              # r_o
        self.r_attraction = r_attraction                # r_a
        self.cos_fov = np.cos(np.deg2rad(fov_deg))      # phi, half-angle from the heading
        self.max_turn = np.deg2rad(max_turn_deg)        # theta, radians per frame

    def compute_controls(self, centres: np.ndarray, velocities: np.ndarray) -> list[np.ndarray | None]:
        n = len(centres)
        if n < 2:
            return [None] * n
        c = np.asarray(centres, dtype=np.float64).reshape(n, 2)
        v = np.asarray(velocities, dtype=np.float64).reshape(n, 2)
        heading = _normalise(v)

        offset = c[None, :, :] - c[:, None, :]                 # offset[i, j] = c_j - c_i
        dist = np.linalg.norm(offset, axis=2)
        direction = np.divide(offset, dist[..., None], out=np.zeros_like(offset), where=dist[..., None] > 0)
        in_view = np.einsum("ijk,ik->ij", direction, heading) > self.cos_fov
        np.fill_diagonal(in_view, False)
        repulsion = in_view & (dist < self.r_repulsion)
        orientation = in_view & (dist >= self.r_repulsion) & (dist < self.r_orientation)
        attraction = in_view & (dist >= self.r_orientation) & (dist < self.r_attraction)

        d_r = -(repulsion[..., None] * direction).sum(axis=1)
        d_o = (orientation[..., None] * heading[None, :, :]).sum(axis=1)
        d_a = (attraction[..., None] * direction).sum(axis=1)
        has_r, has_o, has_a = repulsion.any(1), orientation.any(1), attraction.any(1)

        controls: list[np.ndarray | None] = []
        for i in range(n):
            if has_r[i]:
                desired = d_r[i]
            elif has_o[i] and has_a[i]:
                desired = (d_o[i] + d_a[i]) / 2
            elif has_o[i]:
                desired = d_o[i]
            elif has_a[i]:
                desired = d_a[i]
            else:
                controls.append(None)                           # keep the heading: no control
                continue
            # Signed angle from the velocity to the desired direction, limited to the maximal turn.
            alpha = np.arctan2(v[i, 0] * desired[1] - v[i, 1] * desired[0], v[i] @ desired)
            delta = np.sign(alpha) * min(abs(alpha), self.max_turn)
            rot = np.array([[np.cos(delta), -np.sin(delta)], [np.sin(delta), np.cos(delta)]])
            controls.append(((rot - np.eye(2)) @ v[i]).reshape(2, 1))
        return controls
