"""A single ByteTrack track (official ``STrack`` / ``BaseTrack``)."""
from enum import IntEnum

import numpy as np

from cmot.motion.kf_cv_xyah import KFConstantVelocityXYAH


class TrackState(IntEnum):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class STrack:
    """A detection, or a track once ``activate`` gave it a Kalman state and an id."""

    def __init__(self, tlwh: np.ndarray, score: float):
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter: KFConstantVelocityXYAH | None = None
        self.mean: np.ndarray | None = None
        self.covariance: np.ndarray | None = None
        self.is_activated = False
        self.score = score
        self.tracklet_len = 0
        self.track_id = 0
        self.state = TrackState.New
        self.frame_id = 0
        self.start_frame = 0

    @property
    def end_frame(self) -> int:
        return self.frame_id

    @staticmethod
    def multi_predict(stracks: list["STrack"], kalman_filter: KFConstantVelocityXYAH, controls=None) -> None:
        """Predict all tracks one frame ahead; tracks not currently tracked keep a constant height.

        ``controls``: optional centre acceleration (or ``None``) per track."""
        if len(stracks) == 0:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][7] = 0
        multi_mean, multi_covariance = kalman_filter.multi_predict(multi_mean, multi_covariance, controls)
        for st, mean, cov in zip(stracks, multi_mean, multi_covariance):
            st.mean = mean
            st.covariance = cov

    def activate(self, kalman_filter: KFConstantVelocityXYAH, frame_id: int, track_id: int) -> None:
        """Start a new track; it is confirmed at once only on the first frame."""
        self.kalman_filter = kalman_filter
        self.track_id = track_id
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track: "STrack", frame_id: int) -> None:
        """A lost track found again (the official ``new_id`` option is never used)."""
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new_track.score

    def update(self, new_track: "STrack", frame_id: int) -> None:
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed

    @property
    def tlwh(self) -> np.ndarray:
        """Current box ``[x1, y1, w, h]``: the Kalman state, or the detection before activation."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self) -> np.ndarray:
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr: np.ndarray) -> np.ndarray:
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret
