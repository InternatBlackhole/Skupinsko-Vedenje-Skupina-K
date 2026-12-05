"""YAML config loading.

An experiment config references component configs by name, e.g.::

    dataset: sweetfish                 -> configs/datasets/sweetfish.yaml
    tracker:
      name: ocsort
      config: default                  -> configs/trackers/ocsort/default.yaml
      motion: kf_cv_xysr               -> configs/motion/kf_cv_xysr.yaml
      interaction: boids               -> configs/interaction/boids.yaml

Motion models and interaction models are shared by all trackers; a tracker's
default config names the filter of its original implementation (as a name, or
as ``{name: ..., <param>: ...}`` to override some of its parameters) and no
interaction. The interaction is stored as ``tracker.motion.interaction``.

``resolve_experiment`` expands these references into one self-contained dict,
which is what gets saved next to every run.
"""
import copy
from pathlib import Path
from typing import Any

import yaml

from cmot.core.paths import configs_root


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply ``a.b.c=value`` style overrides; values are parsed as YAML scalars."""
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        value: Any = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


def resolve_component(subdir: str, name_or_dict: str | dict) -> dict:
    if isinstance(name_or_dict, dict):
        return copy.deepcopy(name_or_dict)
    return load_yaml(configs_root() / subdir / f"{name_or_dict}.yaml")


def resolve_named(subdir: str, ref: str | dict) -> dict:
    """``name`` -> configs/<subdir>/<name>.yaml; ``{name: ..., k: v}`` -> that file with ``k`` overridden."""
    if isinstance(ref, dict):
        return deep_merge(load_yaml(configs_root() / subdir / f"{ref['name']}.yaml"), ref)
    return load_yaml(configs_root() / subdir / f"{ref}.yaml")


def resolve_experiment(cfg: dict) -> dict:
    """Expand named component references into full config dicts."""
    cfg = copy.deepcopy(cfg)

    cfg["dataset"] = resolve_component("datasets", cfg["dataset"])

    trk = cfg["tracker"]
    name = trk["name"]
    tracker_cfg = resolve_component(f"trackers/{name}", trk.get("config", "default"))
    # The tracker's default config names its filter and interaction; the experiment may pick others.
    motion_ref = trk.get("motion", tracker_cfg.get("motion"))
    interaction_ref = trk.get("interaction", tracker_cfg.pop("interaction", None))
    if motion_ref is not None:
        tracker_cfg["motion"] = resolve_named("motion", motion_ref)
        if interaction_ref is not None:
            tracker_cfg["motion"]["interaction"] = resolve_named("interaction", interaction_ref)
    tracker_cfg = deep_merge(tracker_cfg, trk.get("overrides", {}))
    cfg["tracker"] = {"name": name, **tracker_cfg}
    return cfg
