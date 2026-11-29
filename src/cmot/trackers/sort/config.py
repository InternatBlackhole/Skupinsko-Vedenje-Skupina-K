"""SORT parameters. Defaults are those of the official implementation (abewley/sort)."""
from dataclasses import asdict, dataclass, field


@dataclass
class SORTConfig:
    max_age: int = 1              # frames a track is kept without a detection
    min_hits: int = 3             # consecutive hits before a track is reported
    iou_threshold: float = 0.3    # min IoU for a match
    # Filter (cmot.motion) and its optional interaction model. SORT computes the
    # aspect ratio as w / h, without OC-SORT's epsilon.
    motion: dict = field(default_factory=lambda: {"name": "kf_cv_xysr", "aspect_eps": 0.0})

    @classmethod
    def from_dict(cls, cfg: dict) -> "SORTConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known - {"name"}
        if unknown:
            raise KeyError(f"Unknown SORT config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in cfg.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)
