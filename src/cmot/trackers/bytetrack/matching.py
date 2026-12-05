"""Association helpers of ByteTrack (official ``yolox/tracker/matching.py``).

* ``ious`` reproduces ``cython_bbox.bbox_overlaps``, which treats box corners as
  inclusive pixel indices: widths and heights are ``x2 - x1 + 1``.
* ``fuse_score`` multiplies the IoU similarity by the detection score.
* ``linear_assignment`` is ``lap.lapjv`` with ``cost_limit``: pairs costlier than
  the threshold are never matched (the matrix is padded rather than thresholded
  after the assignment, which can change the result).
"""
import lap
import numpy as np


def ious(atlbrs: np.ndarray, btlbrs: np.ndarray) -> np.ndarray:
    """``(N, K)`` IoU of ``[x1, y1, x2, y2]`` boxes with the +1 pixel convention."""
    a = np.asarray(atlbrs, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(btlbrs, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    b_area = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    a_area = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1
    overlap = (iw > 0) & (ih > 0)
    ua = a_area[:, None] + b_area[None, :] - iw * ih
    out = np.zeros_like(iw)
    out[overlap] = (iw * ih)[overlap] / ua[overlap]
    return out


def iou_distance(atracks: list, btracks: list) -> np.ndarray:
    """``1 - IoU`` between the current boxes of two lists of tracks."""
    return 1 - ious([t.tlbr for t in atracks], [t.tlbr for t in btracks])


def fuse_score(cost_matrix: np.ndarray, detections: list) -> np.ndarray:
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    return 1 - iou_sim * det_scores


def linear_assignment(cost_matrix: np.ndarray, thresh: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns ``(matches (K, 2), unmatched rows, unmatched columns)``."""
    if cost_matrix.size == 0:
        return (np.empty((0, 2), dtype=int), np.arange(cost_matrix.shape[0]),
                np.arange(cost_matrix.shape[1]))
    _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    matches = np.asarray([[ix, mx] for ix, mx in enumerate(x) if mx >= 0], dtype=int).reshape(-1, 2)
    return matches, np.where(x < 0)[0], np.where(y < 0)[0]
