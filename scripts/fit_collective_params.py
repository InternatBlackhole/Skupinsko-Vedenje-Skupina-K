"""Derive the collective motion parameters from fish trajectories, not from tracking scores.

Both interaction models get their parameters from the ground-truth trajectories of
the tuning half of SweetFish (train_half); no tracker is run and the test split is
never read. Per-frame kinematics use central differences of the annotated centres:

    v(t) = (c(t+1) - c(t-1)) / 2        a(t) = c(t+1) - 2 c(t) + c(t-1)

Derived quantities:

* neighbourhood (both models): outer radius = 90th percentile of the distance between
  any two fish (the extent of the group); field of view as given (``--fov-deg``)
* zonal model:
  - max turn per frame = median turn of a moving fish per frame
  - orientation radius = largest distance at which neighbours are more aligned than
    the average pair in view (mean cosine of the heading difference)
  - repulsion radius = largest distance at which fish on average accelerate away
    from a neighbour in view (0 if they never do)
* boids model: the weights of the three unit drives are fitted to the measured
  accelerations by non-negative least squares, a = w_A F_A + w_R F_R + w_P F_P
  (the drives as in ``cmot.motion.boids``, neighbourhood ``--fit-radius`` /
  ``--fit-fov-deg``)
* zonal model: zone radii and maximal turn chosen on a grid to minimise the squared
  error between the turn the model predicts (``cmot.motion.zonal``) and the measured
  turn, field of view ``--fit-fov-deg``
* persistent turning walker: as in Gautrais et al. (2012), the attraction and
  alignment weights are fitted to the measured turning speeds by least squares,
  omega = k_A mean(d_ij sin beta_ij) + k_O |v_i| mean(sin gamma_ij), with the
  neighbourhood ``--ptw-radius`` / ``--ptw-fov-deg`` (as in ``cmot.motion.ptw``)

Example:
    python scripts/fit_collective_params.py --split train_half
"""
import argparse

import numpy as np
from scipy.optimize import nnls

from cmot.core.config import load_yaml
from cmot.core.paths import configs_root
from cmot.datasets import build_dataset


def _centres(split: str) -> np.ndarray:
    """``(frames, fish, 2)`` GT centres (NaN where a fish is not annotated)."""
    ds = build_dataset(load_yaml(configs_root() / "datasets" / "sweetfish.yaml"))
    seq = ds.sequences(split)[0]
    ids = {int(i): k for k, i in enumerate(np.unique(seq.gt[:, 1]))}
    c = np.full((seq.length, len(ids), 2), np.nan)
    for f, i, x, y, w, h in seq.gt:
        c[int(f) - 1, ids[int(i)]] = [x + w / 2, y + h / 2]
    return c


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train_half")
    parser.add_argument("--fov-deg", type=float, default=135.0, help="half-angle of the field of view")
    parser.add_argument("--min-speed", type=float, default=2.0, help="px/frame; slower fish have no reliable heading")
    parser.add_argument("--bin", type=float, default=10.0, help="distance bin width in px")
    parser.add_argument("--fit-radius", type=float, default=400.0,
                        help="neighbourhood radius for the boids and PTW fits (as configs/interaction/boids.yaml)")
    parser.add_argument("--fit-fov-deg", type=float, default=90.0,
                        help="field of view for the boids, zonal and PTW fits (as configs/interaction/boids.yaml)")
    args = parser.parse_args()

    c = _centres(args.split)
    v = (c[2:] - c[:-2]) / 2                         # frames 1..T-2
    a = c[2:] - 2 * c[1:-1] + c[:-2]
    c = c[1:-1]
    speed = np.linalg.norm(v, axis=-1)
    heading = _unit(v)
    moving = speed > args.min_speed

    # --- group extent -> outer radius ------------------------------------------
    offset = c[:, None, :, :] - c[:, :, None, :]       # offset[t, i, j] = c_j - c_i
    dist = np.linalg.norm(offset, axis=-1)
    n = c.shape[1]
    off_diag = ~np.eye(n, dtype=bool)[None]
    pair = np.isfinite(dist) & off_diag
    r_outer = float(np.percentile(dist[pair], 90))

    # --- field of view ---------------------------------------------------------
    direction = _unit(np.nan_to_num(offset))
    cos_fov = np.cos(np.deg2rad(args.fov_deg))
    in_view = (np.einsum("tijk,tik->tij", direction, np.nan_to_num(heading)) > cos_fov) & pair & moving[:, :, None]

    # --- turn per frame --------------------------------------------------------
    h = np.arctan2(v[..., 1], v[..., 0])
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (h[1:] - h[:-1])))))
    ok = moving[1:] & moving[:-1]
    max_turn = float(np.median(turn[ok]))

    # --- alignment and radial acceleration vs distance --------------------------
    both_moving = moving[:, :, None] & moving[:, None, :] & in_view
    cos_heading = np.einsum("tik,tjk->tij", np.nan_to_num(heading), np.nan_to_num(heading))
    radial = np.einsum("tijk,tik->tij", direction, np.nan_to_num(a))   # > 0: towards neighbour j
    edges = np.arange(0, r_outer + args.bin, args.bin)
    centre_d, align, toward, count = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = both_moving & (dist >= lo) & (dist < hi)
        if sel.sum() < 200:
            continue
        centre_d.append((lo + hi) / 2)
        align.append(cos_heading[sel].mean())
        toward.append(radial[sel].mean())
        count.append(int(sel.sum()))
    centre_d, align, toward = map(np.array, (centre_d, align, toward))
    mean_align = float(cos_heading[both_moving & (dist <= r_outer)].mean())
    upper = centre_d + args.bin / 2
    r_orientation = float(upper[np.nonzero(align >= mean_align)[0].max()])
    away = np.nonzero(toward < 0)[0]
    r_repulsion = float(centre_d[away].max() + args.bin / 2) if len(away) and away[0] == 0 else 0.0

    # --- boids weights: non-negative least squares on the measured accelerations --
    cos_fit = np.cos(np.deg2rad(args.fit_fov_deg))
    view_fit = (np.einsum("tijk,tik->tij", direction, np.nan_to_num(heading)) > cos_fit) & pair & moving[:, :, None]
    nb = (dist <= args.fit_radius) & view_fit
    cnt = nb.sum(-1)
    has = (cnt > 0) & moving & np.isfinite(a).all(-1)
    safe = np.maximum(cnt, 1)[..., None]
    cc, vv = np.nan_to_num(c), np.nan_to_num(v)
    mean_c = (nb[..., None] * cc[:, None, :, :]).sum(2) / safe
    mean_v = (nb[..., None] * vv[:, None, :, :]).sum(2) / safe
    push = np.divide(-np.nan_to_num(offset), (dist**2)[..., None], out=np.zeros_like(offset),
                     where=np.nan_to_num(dist)[..., None] > 0)
    drives = np.stack([
        _unit(mean_c - cc),                                     # F_A cohesion
        _unit((nb[..., None] * np.nan_to_num(push)).sum(2)),    # F_R separation
        _unit(mean_v - vv),                                     # F_P alignment
    ], axis=-1)                                                 # (t, i, 2, 3)
    X = drives[has].reshape(-1, 3)                              # x and y rows stacked
    y = np.nan_to_num(a)[has].reshape(-1)
    weights, _ = nnls(X, y)
    r2 = 1 - ((y - X @ weights) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    # --- persistent turning walker: least squares on the measured turning speeds ---
    cos_ptw = np.cos(np.deg2rad(args.fit_fov_deg))
    view_ptw = (np.einsum("tijk,tik->tij", direction, np.nan_to_num(heading)) > cos_ptw) & pair & moving[:, :, None]
    nb_ptw = view_ptw & (dist <= args.fit_radius)
    cnt_ptw = nb_ptw.sum(-1)
    hh = np.nan_to_num(heading)
    attr = hh[:, :, None, 0] * np.nan_to_num(offset)[..., 1] - hh[:, :, None, 1] * np.nan_to_num(offset)[..., 0]
    alig = hh[:, :, None, 0] * hh[:, None, :, 1] - hh[:, :, None, 1] * hh[:, None, :, 0]
    mean_attr = (nb_ptw * attr).sum(-1) / np.maximum(cnt_ptw, 1)
    mean_alig = (nb_ptw * alig).sum(-1) / np.maximum(cnt_ptw, 1) * np.nan_to_num(speed)
    omega = np.full(h.shape, np.nan)
    omega[:-1] = np.angle(np.exp(1j * (h[1:] - h[:-1])))          # signed turn from t to t+1, radians
    use = (cnt_ptw > 0) & moving & np.isfinite(omega)
    use[:-1] &= moving[1:]
    A = np.column_stack([mean_attr[use], mean_alig[use]])
    k_ptw, *_ = np.linalg.lstsq(A, omega[use], rcond=None)
    r2_ptw = 1 - ((omega[use] - A @ k_ptw) ** 2).sum() / ((omega[use] - omega[use].mean()) ** 2).sum()
    turn_pred = np.degrees(np.abs(A @ k_ptw))

    # --- zonal model: grid search on the squared error of the predicted turns -------
    use_z = moving & np.isfinite(omega)
    use_z[:-1] &= moving[1:]
    use_z[-1] = False
    unit_off = direction
    hj = np.nan_to_num(heading)
    vv0 = np.nan_to_num(v)
    best_z = None
    for r_r in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 75.0, 100.0):
        for r_o in (50.0, 80.0, 120.0, 160.0, 200.0, 300.0, 400.0):
            for r_a in (200.0, 300.0, 400.0, 600.0):
                if not (r_r < r_o <= r_a):
                    continue
                zr = view_fit & (dist < r_r)
                zo = view_fit & (dist >= r_r) & (dist < r_o)
                za = view_fit & (dist >= r_o) & (dist < r_a)
                d_r = -(zr[..., None] * unit_off).sum(2)
                d_o = (zo[..., None] * hj[:, None, :, :]).sum(2)
                d_a = (za[..., None] * unit_off).sum(2)
                hr, ho, ha = zr.any(-1), zo.any(-1), za.any(-1)
                desired = np.where(hr[..., None], d_r, np.where((ho & ha)[..., None], (d_o + d_a) / 2,
                                   np.where(ho[..., None], d_o, d_a)))
                any_zone = hr | ho | ha
                alpha = np.arctan2(vv0[..., 0] * desired[..., 1] - vv0[..., 1] * desired[..., 0],
                                   (vv0 * desired).sum(-1))
                alpha = np.where(any_zone, alpha, 0.0)[use_z]
                for theta_deg in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0):
                    th = np.deg2rad(theta_deg)
                    pred = np.sign(alpha) * np.minimum(np.abs(alpha), th)
                    mse = float(((omega[use_z] - pred) ** 2).mean())
                    if best_z is None or mse < best_z[0]:
                        best_z = (mse, r_r, r_o, r_a, theta_deg)
    mse0 = float((omega[use_z] ** 2).mean())

    print(f"split {args.split}: {c.shape[0]} frames, {n} fish; median speed {np.nanmedian(speed):.1f} px/frame")
    print(f"group extent (90th pct. pair distance): r_outer = {r_outer:.0f} px")
    print(f"median turn per frame: max_turn = {max_turn:.1f} deg (75th pct {np.percentile(turn[ok], 75):.1f})")
    print("distance | mean cos(heading diff) | mean radial accel (+ towards) | pairs")
    for d, al, to, k in zip(centre_d, align, toward, count):
        print(f"  {d:5.0f}  | {al:+.3f}               | {to:+.4f}                    | {k}")
    print(f"orientation radius (alignment above the average pair, {mean_align:.3f}): r_orientation = {r_orientation:.0f} px")
    print(f"repulsion radius (closest bins with net acceleration away): r_repulsion = {r_repulsion:.0f} px")
    print(f"boids weights (NNLS, px/frame^2, r {args.fit_radius:.0f} px, fov {args.fit_fov_deg:.0f} deg): w_A = {weights[0]:.3f}, w_R = {weights[1]:.3f}, w_P = {weights[2]:.3f}"
          f"  (R^2 {r2:.3f}, {has.sum()} fish-frames)")
    print(f"zonal (grid, fov {args.fit_fov_deg:.0f} deg): r_repulsion = {best_z[1]:.0f}, r_orientation = {best_z[2]:.0f}, "
          f"r_attraction = {best_z[3]:.0f} px, max_turn = {best_z[4]:.2f} deg  "
          f"(turn error reduced by {(1 - best_z[0] / mse0) * 100:.1f}% vs. no turn, {use_z.sum()} fish-frames)")
    print(f"turning walker (least squares on turning speed, r {args.fit_radius:.0f} px, fov {args.fit_fov_deg:.0f} deg): "
          f"k_A = {k_ptw[0]:.2e} rad/(frame px), k_O = {k_ptw[1]:.2e} rad/px  (R^2 {r2_ptw:.3f}, {use.sum()} fish-frames; "
          f"predicted turn median {np.median(turn_pred):.2f} deg, 90th pct {np.percentile(turn_pred, 90):.2f} deg)")


if __name__ == "__main__":
    main()
