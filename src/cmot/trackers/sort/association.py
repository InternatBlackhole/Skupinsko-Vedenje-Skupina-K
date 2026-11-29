"""IoU association of SORT (official ``sort.py``)."""
import numpy as np


def linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """Minimum-cost assignment; returns ``(K, 2)`` array of ``[row, col]`` pairs."""
    import lap

    _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
    return np.array([[y[i], i] for i in x if i >= 0])


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """``(N, M)`` IoU of ``[x1, y1, x2, y2]`` boxes."""
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h
    return intersection / (
        (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
        - intersection
    )


def associate(detections: np.ndarray, trackers: np.ndarray, iou_threshold: float):
    """Match detections to predicted boxes.

    When every detection and every track has at most one candidate above the
    threshold, those pairs are taken directly; otherwise the Hungarian algorithm
    maximises total IoU. Pairs below the threshold are then rejected. The order
    of the unmatched detections (which sets the order of new ids) follows the
    reference: never-assigned detections first, then rejected ones.
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)

    iou_matrix = iou_batch(detections, trackers)
    if min(iou_matrix.shape) > 0:
        valid_mask = (iou_matrix > iou_threshold).astype(np.int32)
        if valid_mask.sum(1).max() == 1 and valid_mask.sum(0).max() == 1:
            matched_indices = np.stack(np.where(valid_mask), axis=1)
        else:
            matched_indices = linear_assignment(-iou_matrix)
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
