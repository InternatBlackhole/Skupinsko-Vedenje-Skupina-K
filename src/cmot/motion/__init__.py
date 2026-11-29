"""Motion models shared by all trackers, selected by name from configs/motion/*.yaml,
and interaction models (collective motion), selected from configs/interaction/*.yaml.

* per-track filters (``MOTION_MODELS``, one instance per track): ``kf_cv_xysr``,
  the constant-velocity filter of SORT and OC-SORT
* batch filters (``BATCH_MOTION_MODELS``, one instance per tracker, predicting all
  tracks at once): ``kf_cv_xyah``, the DeepSORT filter used by ByteTrack
* interaction models (``INTERACTION_MODELS``): ``none`` (independent tracks, the
  original trackers) and ``boids``; they give each track a centre acceleration
  that every filter applies as a control input

Each tracker defaults to the filter of its original implementation.
"""
from cmot.motion.base import InteractionModel, MotionModel, NoInteraction
from cmot.motion.boids import BoidsInteraction
from cmot.motion.kf_cv_xyah import KFConstantVelocityXYAH
from cmot.motion.kf_cv_xysr import KFConstantVelocityXYSR

MOTION_MODELS: dict[str, type[MotionModel]] = {
    "kf_cv_xysr": KFConstantVelocityXYSR,
}

BATCH_MOTION_MODELS: dict[str, type] = {
    "kf_cv_xyah": KFConstantVelocityXYAH,
}

INTERACTION_MODELS: dict[str, type[InteractionModel]] = {
    "none": NoInteraction,
    "boids": BoidsInteraction,
}


def _params(cfg: dict) -> tuple[str, dict]:
    params = dict(cfg)
    params.pop("interaction", None)
    return params.pop("name"), params


def build_motion_factory(cfg: dict):
    """Return ``box -> MotionModel`` for a per-track filter and its parameters."""
    name, params = _params(cfg)
    if name not in MOTION_MODELS:
        raise KeyError(f"Unknown per-track motion model {name!r}; available: {sorted(MOTION_MODELS)}")
    cls = MOTION_MODELS[name]
    return lambda box: cls(box, **params)


def build_batch_motion(cfg: dict):
    """Return the filter object of a batch motion model (shared by all tracks)."""
    name, params = _params(cfg)
    if name not in BATCH_MOTION_MODELS:
        raise KeyError(f"Unknown batch motion model {name!r}; available: {sorted(BATCH_MOTION_MODELS)}")
    return BATCH_MOTION_MODELS[name](**params)


def build_interaction(cfg: dict) -> InteractionModel:
    """Interaction model from ``cfg["interaction"]`` (none if missing)."""
    spec = dict(cfg.get("interaction") or {"name": "none"})
    name = spec.pop("name")
    if name not in INTERACTION_MODELS:
        raise KeyError(f"Unknown interaction model {name!r}; available: {sorted(INTERACTION_MODELS)}")
    return INTERACTION_MODELS[name](**spec)


__all__ = [
    "BATCH_MOTION_MODELS", "INTERACTION_MODELS", "MOTION_MODELS", "BoidsInteraction",
    "InteractionModel", "KFConstantVelocityXYAH", "KFConstantVelocityXYSR", "MotionModel",
    "NoInteraction", "build_batch_motion", "build_interaction", "build_motion_factory",
]
