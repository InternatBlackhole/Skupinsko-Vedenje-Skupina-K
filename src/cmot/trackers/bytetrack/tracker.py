"""ByteTrack (Zhang et al., ECCV 2022, arXiv:2110.06864).

A port of the official ``BYTETracker.update`` (FoundationVision/ByteTrack,
``yolox/tracker/byte_tracker.py``). Per frame:

    1. split detections by score: high (> track_thresh) and low (in (low_thresh, track_thresh))
    2. predict confirmed and lost tracks with the Kalman filter
    3. first round: high detections vs those tracks, IoU (times score) cost
    4. second round: low detections vs the still unmatched *tracked* tracks, IoU cost;
       tracks left over become lost
    5. unconfirmed tracks (born last frame) vs the remaining high detections;
       unmatched unconfirmed tracks are removed
    6. remaining high detections with score >= track_thresh + margin start new tracks
    7. lost tracks older than the buffer are removed; duplicates between the
       tracked and lost lists are resolved in favour of the older track

Reported boxes are the Kalman state of every confirmed, currently tracked track.
The motion model is pluggable (``cmot.motion``): an interaction model such as
boids may add an acceleration to the prediction of every track in step 2, with
the same tracks as neighbours (confirmed and lost tracks; tracks born in the
previous frame are not predicted, as in the official code). Without one (the
default), or with all its weights zero, the outputs match the official code.
The official tracker scales boxes by the input / image size ratio; here boxes are
already in image pixels. Its global id counter is replaced by a per-tracker one,
so ids restart at 1 for every sequence.
"""
import numpy as np

from cmot.motion import build_batch_motion, build_interaction
from cmot.trackers.base import Tracker
from cmot.trackers.bytetrack import matching
from cmot.trackers.bytetrack.config import ByteTrackConfig
from cmot.trackers.bytetrack.track import STrack, TrackState


class ByteTrack(Tracker):
    def __init__(self, cfg: ByteTrackConfig | None = None):
        self.cfg = cfg or ByteTrackConfig()
        self.det_thresh = self.cfg.track_thresh + self.cfg.new_track_margin
        self.max_time_lost = int(self.cfg.frame_rate / 30.0 * self.cfg.track_buffer)
        self.kalman_filter = build_batch_motion(self.cfg.motion)
        self.interaction = build_interaction(self.cfg.motion)
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict) -> "ByteTrack":
        return cls(ByteTrackConfig.from_dict(cfg))

    def reset(self) -> None:
        self.tracked_stracks: list[STrack] = []
        self.lost_stracks: list[STrack] = []
        self.removed_ids: set[int] = set()   # the official removed_stracks list, by id
        self.frame_id = 0
        self._count = 0

    def _next_id(self) -> int:
        self._count += 1
        return self._count

    def update(self, dets: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        self.frame_id += 1
        activated_stracks, refind_stracks, lost_stracks, removed_stracks = [], [], [], []

        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        scores, bboxes = dets[:, 4], dets[:, :4]
        remain_inds = scores > cfg.track_thresh
        inds_second = np.logical_and(scores > cfg.low_thresh, scores < cfg.track_thresh)
        detections = [STrack(STrack.tlbr_to_tlwh(b), s) for b, s in zip(bboxes[remain_inds], scores[remain_inds])]
        detections_second = [STrack(STrack.tlbr_to_tlwh(b), s)
                             for b, s in zip(bboxes[inds_second], scores[inds_second])]

        unconfirmed = [t for t in self.tracked_stracks if not t.is_activated]
        tracked_stracks = [t for t in self.tracked_stracks if t.is_activated]

        # --- first association: high-score detections --------------------------
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        centres = np.array([self.kalman_filter.centre(t.mean) for t in strack_pool]).reshape(-1, 2)
        velocities = np.array([self.kalman_filter.velocity(t.mean) for t in strack_pool]).reshape(-1, 2)
        controls = self.interaction.compute_controls(centres, velocities)
        STrack.multi_predict(strack_pool, self.kalman_filter, controls)
        dists = matching.iou_distance(strack_pool, detections)
        if cfg.fuse_score:
            dists = matching.fuse_score(dists, detections)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=cfg.match_thresh)
        for itracked, idet in matches:
            track, det = strack_pool[itracked], detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind_stracks.append(track)

        # --- second association: low-score detections ---------------------------
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        dists = matching.iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, _ = matching.linear_assignment(dists, thresh=cfg.second_match_thresh)
        for itracked, idet in matches:
            track, det = r_tracked_stracks[itracked], detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind_stracks.append(track)
        for it in u_track:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # --- unconfirmed tracks vs the remaining high-score detections ----------
        detections = [detections[i] for i in u_detection]
        dists = matching.iou_distance(unconfirmed, detections)
        if cfg.fuse_score:
            dists = matching.fuse_score(dists, detections)
        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=cfg.unconfirmed_match_thresh)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # --- new tracks ----------------------------------------------------------
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id, self._next_id())
            activated_stracks.append(track)

        # --- remove old lost tracks, update the lists -----------------------------
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, {t.track_id for t in self.tracked_stracks})
        self.lost_stracks.extend(lost_stracks)
        # As in the official code, tracks removed in this frame leave the lost list only
        # in the next frame (the removed list is extended after this subtraction).
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_ids)
        self.removed_ids.update(t.track_id for t in removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks, cfg.duplicate_thresh
        )

        out = [t for t in self.tracked_stracks if t.is_activated]
        if not out:
            return np.empty((0, 5))
        return np.array([[*t.tlbr, t.track_id] for t in out])


def joint_stracks(tlista: list[STrack], tlistb: list[STrack]) -> list[STrack]:
    """``tlista`` followed by the tracks of ``tlistb`` whose id is not in it yet."""
    exists = {t.track_id for t in tlista}
    res = list(tlista)
    for t in tlistb:
        if t.track_id not in exists:
            exists.add(t.track_id)
            res.append(t)
    return res


def sub_stracks(tlista: list[STrack], ids: set[int]) -> list[STrack]:
    """``tlista`` without the tracks whose id is in ``ids`` (keeping the last track per id)."""
    stracks = {t.track_id: t for t in tlista}
    for tid in ids:
        stracks.pop(tid, None)
    return list(stracks.values())


def remove_duplicate_stracks(stracksa: list[STrack], stracksb: list[STrack], thresh: float):
    """Of each tracked / lost pair that overlaps almost completely, drop the younger track."""
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < thresh)
    dupa, dupb = set(), set()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.add(q)
        else:
            dupa.add(p)
    return ([t for i, t in enumerate(stracksa) if i not in dupa],
            [t for i, t in enumerate(stracksb) if i not in dupb])
