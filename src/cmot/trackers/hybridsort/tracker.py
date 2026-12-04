"""Hybrid-SORT (Yang et al., AAAI 2024, arXiv:2308.00783), without ReID.

A port of the official ``Hybrid_Sort.update`` (ymzis69/HybridSORT,
``trackers/hybrid_sort_tracker/hybrid_sort.py``): OC-SORT with "weak cues". Per frame:

    1. split detections by score: high (> track_thresh) and low (in (low_thresh, track_thresh))
    2. predict every track with a Kalman filter that also tracks the detection
       confidence; each track gives its predicted box, its Kalman-predicted confidence
       (clipped to [track_thresh, 1]) and a linearly extrapolated confidence
       (clipped to [low_thresh, track_thresh])
    3. first round: high detections vs predicted boxes, similarity (IoU or
       Height-Modulated IoU) + four-corner direction term - TCM confidence term
    4. (optional) BYTE: low detections vs remaining predicted boxes, similarity -
       TCM term with the extrapolated confidence
    5. OCR: remaining high detections vs the last observations of remaining tracks
    6. unmatched tracks get a missed update (ORU freezes their state);
       unmatched high detections start new tracks
    7. report confirmed tracks (last observation as box), delete tracks lost for
       more than max_age frames

The motion model is pluggable (``cmot.motion``): an interaction model such as
boids may add an acceleration to every track's prediction as a control input.
Without one (the default), or with all its weights zero, the outputs match the
official code exactly. The official global id counter is replaced by a
per-tracker one, so ids restart at 1 for every sequence.
"""
import numpy as np

from cmot.motion import build_interaction, build_motion_factory
from cmot.trackers.base import Tracker
from cmot.trackers.hybridsort.association import (
    SIMILARITY_FUNCS, associate_4_points, linear_assignment, score_dif,
)
from cmot.trackers.hybridsort.config import HybridSortConfig
from cmot.trackers.hybridsort.track import CORNERS, HybridSortTrack, k_previous_obs


class HybridSort(Tracker):
    def __init__(self, cfg: HybridSortConfig | None = None):
        self.cfg = cfg or HybridSortConfig()
        if self.cfg.asso not in SIMILARITY_FUNCS:
            raise KeyError(f"Unsupported similarity {self.cfg.asso!r}; available: {sorted(SIMILARITY_FUNCS)}")
        self.similarity = SIMILARITY_FUNCS[self.cfg.asso]
        self.motion_factory = build_motion_factory(self.cfg.motion)
        self.interaction = build_interaction(self.cfg.motion)
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict) -> "HybridSort":
        return cls(HybridSortConfig.from_dict(cfg))

    def reset(self) -> None:
        self.tracks: list[HybridSortTrack] = []
        self.frame_count = 0
        self._next_id = 0

    def update(self, dets: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        self.frame_count += 1
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        scores = dets[:, 4]
        dets_second = dets[np.logical_and(scores > cfg.low_thresh, scores < cfg.track_thresh)]
        dets = dets[scores > cfg.track_thresh]

        # --- predict ----------------------------------------------------------
        centres = np.array([t.motion.centre() for t in self.tracks]).reshape(-1, 2)
        velocities = np.array([t.motion.velocity() for t in self.tracks]).reshape(-1, 2)
        controls = self.interaction.compute_controls(centres, velocities)
        trks = np.zeros((len(self.tracks), 6))
        to_del = []
        for t, track in enumerate(self.tracks):
            pos, kalman_score, simple_score = track.predict(controls[t], cfg.track_thresh)
            trks[t] = [pos[0], pos[1], pos[2], pos[3], kalman_score[0], simple_score]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.tracks.pop(t)

        corner_velocities = {
            c: np.array([t.velocities[c] if t.velocities[c] is not None else np.array((0, 0)) for t in self.tracks])
            for c in CORNERS
        }
        last_boxes = np.array([t.last_observation for t in self.tracks])
        k_observations = np.array([k_previous_obs(t.observations, t.age, cfg.delta_t) for t in self.tracks])

        # --- first round: similarity + four-corner directions (+ TCM) ---------
        matched, unmatched_dets, unmatched_trks = associate_4_points(
            dets, trks, cfg.iou_thresh, corner_velocities, k_observations, cfg.inertia, self.similarity,
            tcm_weight=cfg.tcm_first_step_weight if cfg.tcm_first_step else None,
        )
        for d, t in matched:
            self.tracks[t].update(dets[d, :])

        # --- BYTE: low-score detections (+ TCM) --------------------------------
        if cfg.use_byte and len(dets_second) > 0 and unmatched_trks.shape[0] > 0:
            u_trks = trks[unmatched_trks]
            iou_left = np.array(self.similarity(dets_second, u_trks))
            if iou_left.max() > cfg.iou_thresh:
                if cfg.tcm_byte_step:
                    iou_left -= np.array(score_dif(dets_second, u_trks, 5) * cfg.tcm_byte_step_weight)
                to_remove = []
                for d, t in linear_assignment(-iou_left):
                    if iou_left[d, t] < cfg.iou_thresh:
                        continue
                    self.tracks[unmatched_trks[t]].update(dets_second[d, :])
                    to_remove.append(unmatched_trks[t])
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove))

        # --- OCR: last observations vs remaining high-score detections --------
        if unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0:
            left_dets = dets[unmatched_dets]
            left_trks = last_boxes[unmatched_trks]
            iou_left = np.array(self.similarity(left_dets, left_trks))
            if iou_left.max() > cfg.iou_thresh:
                to_remove_det, to_remove_trk = [], []
                for d, t in linear_assignment(-iou_left):
                    det_ind, trk_ind = unmatched_dets[d], unmatched_trks[t]
                    if iou_left[d, t] < cfg.iou_thresh:
                        continue
                    self.tracks[trk_ind].update(dets[det_ind, :])
                    to_remove_det.append(det_ind)
                    to_remove_trk.append(trk_ind)
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(to_remove_det))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk))

        for t in unmatched_trks:
            self.tracks[t].update(None)
        for d in unmatched_dets:
            self.tracks.append(HybridSortTrack(dets[d, :], self._next_id, self.motion_factory, cfg.delta_t))
            self._next_id += 1

        # --- output and track deletion ---------------------------------------
        ret = []
        i = len(self.tracks)
        for track in reversed(self.tracks):
            box = track.state_box() if track.last_observation.sum() < 0 else track.last_observation[:4]
            if track.time_since_update < 1 and (
                track.hit_streak >= cfg.min_hits or self.frame_count <= cfg.min_hits
            ):
                ret.append(np.concatenate((box, [track.id + 1])).reshape(1, -1))  # MOT ids start at 1
            i -= 1
            if track.time_since_update > cfg.max_age:
                self.tracks.pop(i)
        if ret:
            return np.concatenate(ret)
        return np.empty((0, 5))
