"""ByteTrack parameters. Defaults are the official repository's MOT17 evaluation
defaults (tools/track.py); the remaining values are hard-coded there."""
from dataclasses import asdict, dataclass, field


@dataclass
class ByteTrackConfig:
    track_thresh: float = 0.6           # high-score detections (--track_thresh)
    low_thresh: float = 0.1             # lower bound for the second round's low-score detections
    new_track_margin: float = 0.1       # a new track needs score >= track_thresh + margin
    track_buffer: int = 30              # frames a lost track is kept at 30 FPS (--track_buffer)
    frame_rate: int = 30                # the buffer scales with frame_rate / 30
    match_thresh: float = 0.9           # max cost, first round (--match_thresh)
    second_match_thresh: float = 0.5    # max cost, second round (low-score detections)
    unconfirmed_match_thresh: float = 0.7  # max cost, unconfirmed tracks vs leftover detections
    fuse_score: bool = True             # IoU similarity times detection score (official: not --mot20)
    duplicate_thresh: float = 0.15      # tracked / lost pairs with IoU distance below this are duplicates
    # Filter (cmot.motion, a batch filter) and its optional interaction model.
    motion: dict = field(default_factory=lambda: {"name": "kf_cv_xyah"})

    @classmethod
    def from_dict(cls, cfg: dict) -> "ByteTrackConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known - {"name"}
        if unknown:
            raise KeyError(f"Unknown ByteTrack config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in cfg.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)
