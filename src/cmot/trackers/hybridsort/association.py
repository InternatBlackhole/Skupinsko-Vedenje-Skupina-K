"""Association functions of Hybrid-SORT (official ``trackers/hybrid_sort_tracker/association.py``).

Hybrid-SORT extends OC-SORT's association with two "weak cues":

* velocity direction from all four box corners (``associate_4_points``): the
  OCM direction term of OC-SORT is computed for each corner and summed;
* confidence (TCM, track confidence modelling): ``|predicted track confidence -
  detection score|`` is subtracted from the matching score.

and optionally uses the Height-Modulated IoU (``hmiou``): IoU times the overlap
of the two boxes' vertical extents. The appearance (ReID) variants are not ported.
"""
import numpy as np


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """``(N, M)`` IoU of ``[x1, y1, x2, y2, ...]`` boxes."""
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    return wh / ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
                 + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh)


def hmiou(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """Height-Modulated IoU: IoU times (vertical overlap / vertical union) of the two boxes."""
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    yy11 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    yy12 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    yy21 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    yy22 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])
    o = (yy12 - yy11) / (yy22 - yy21)
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    o *= wh / ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
               + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh)
    return o


SIMILARITY_FUNCS = {"iou": iou_batch, "Height_Modulated_IoU": hmiou}


def score_dif(dets: np.ndarray, trks: np.ndarray, trk_col: int) -> np.ndarray:
    """``(N, M)`` ``|track confidence (column trk_col) - detection score|``."""
    return abs(np.expand_dims(trks, 0)[..., trk_col] - np.expand_dims(dets, 1)[..., 4])


def _corner_direction(dets: np.ndarray, tracks: np.ndarray, ix: int, iy: int):
    """Normalised direction (dy, dx) from each previous observation's corner to each detection's corner."""
    tracks = tracks[..., np.newaxis]
    dx = dets[:, ix] - tracks[:, ix]
    dy = dets[:, iy] - tracks[:, iy]
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    return dy / norm, dx / norm  # size: num_track x num_det


CORNERS = {"lt": (0, 1), "rt": (0, 3), "lb": (2, 1), "rb": (2, 3)}  # official corner naming


def cost_vel(Y, X, trackers, velocities, detections, previous_obs, vdc_weight):
    """OCM direction term for one corner (official ``cost_vel``)."""
    inertia_Y, inertia_X = velocities[:, 0], velocities[:, 1]
    inertia_Y = np.repeat(inertia_Y[:, np.newaxis], Y.shape[1], axis=1)
    inertia_X = np.repeat(inertia_X[:, np.newaxis], X.shape[1], axis=1)
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, a_min=-1, a_max=1)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0])
    valid_mask[np.where(previous_obs[:, 4] < 0)] = 0
    scores = np.repeat(detections[:, -1][:, np.newaxis], trackers.shape[0], axis=1)
    valid_mask = np.repeat(valid_mask[:, np.newaxis], X.shape[1], axis=1)
    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T
    return angle_diff_cost * scores


def linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """Minimum-cost assignment; returns ``(K, 2)`` array of ``[row, col]`` pairs."""
    import lap

    _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
    return np.array([[y[i], i] for i in x if i >= 0])


def associate_4_points(detections, trackers, iou_threshold, velocities, previous_obs, vdc_weight,
                       similarity, tcm_weight=None):
    """First round: similarity + four-corner direction term (+ TCM if ``tcm_weight`` is set).

    ``velocities`` maps corner name -> ``(M, 2)`` track directions; ``trackers``
    rows are ``[x1, y1, x2, y2, kalman_score, simple_score]``.
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

    costs = []
    for name in ("lt", "rt", "lb", "rb"):
        Y, X = _corner_direction(detections, previous_obs, *CORNERS[name])
        costs.append(cost_vel(Y, X, trackers, velocities[name], detections, previous_obs, vdc_weight))
    iou_matrix = similarity(detections, trackers)
    angle_diff_cost = costs[0] + costs[1] + costs[2] + costs[3]
    if tcm_weight is not None:
        angle_diff_cost -= score_dif(detections, trackers, 4) * tcm_weight

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-(iou_matrix + angle_diff_cost))
    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
    unmatched_trackers = [t for t in range(len(trackers)) if t not in matched_indices[:, 1]]
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
    matches = np.concatenate(matches, axis=0) if matches else np.empty((0, 2), dtype=int)
    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)
