"""Maps tracker names (``tracker.name`` in configs) to implementations."""
import importlib

from cmot.trackers.base import Tracker

# name -> "module:Class"; imported on use, so each tracker's dependencies are
# only needed when that tracker is used.
TRACKERS: dict[str, str] = {
    "ocsort": "cmot.trackers.ocsort:OCSort",
    "bytetrack": "cmot.trackers.bytetrack:ByteTrack",
    "sort": "cmot.trackers.sort:SORT",
    "hybridsort": "cmot.trackers.hybridsort:HybridSort",
}


def build_tracker(cfg: dict) -> Tracker:
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name not in TRACKERS:
        raise KeyError(f"Unknown tracker {name!r}; available: {sorted(TRACKERS)}")
    module, cls = TRACKERS[name].split(":")
    return getattr(importlib.import_module(module), cls).from_config(cfg)
