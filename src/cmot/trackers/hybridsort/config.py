"""Hybrid-SORT parameters (official ``utils/args.py`` and ``exps/example/mot/*_hybrid_sort.py``)."""
from dataclasses import asdict, dataclass, field


@dataclass
class HybridSortConfig:
    track_thresh: float = 0.6        # high-score detections (--track_thresh)
    low_thresh: float = 0.1          # lower bound for the BYTE round's low-score detections (hard-coded)
    max_age: int = 30                # frames a lost track is kept
    min_hits: int = 3                # consecutive hits before a track is reported
    iou_thresh: float = 0.25         # min similarity for a match (--iou_thresh)
    delta_t: int = 3                 # frames over which corner directions are accumulated (--deltat)
    inertia: float = 0.05            # weight of the four-corner direction term (--inertia)
    asso: str = "Height_Modulated_IoU"  # similarity: iou | Height_Modulated_IoU (--asso)
    use_byte: bool = True            # second round with low-score detections (--use_byte)
    tcm_first_step: bool = True      # confidence term in the first round (--TCM_first_step)
    tcm_first_step_weight: float = 1.0
    tcm_byte_step: bool = True       # confidence term in the BYTE round (--TCM_byte_step)
    tcm_byte_step_weight: float = 1.0
    # Filter (cmot.motion) and its optional interaction model; without one this is Hybrid-SORT.
    motion: dict = field(default_factory=lambda: {"name": "kf_cv_xyscr"})

    @classmethod
    def from_dict(cls, cfg: dict) -> "HybridSortConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known - {"name"}
        if unknown:
            raise KeyError(f"Unknown Hybrid-SORT config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in cfg.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)
