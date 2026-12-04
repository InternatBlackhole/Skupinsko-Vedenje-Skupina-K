"""Grid-search the interaction-model parameters (boids, zonal, ...) of a tracker (any tracker with an `interaction: boids` experiment) on tuning data.

Each stage of the tuning config is a grid over some parameters; the others keep
the best values found so far. Every candidate is tracked and evaluated on all
settings (e.g. GT boxes and YOLO detections), and ranked by the mean of the
objective. Results go to outputs/tuning/<config>_<timestamp>/.

Example:
    python scripts/tune_boids.py configs/tuning/boids_sweetfish_train_half.yaml --workers 12
    python scripts/run_tracking.py configs/experiments/ocsort_boids_sweetfish_yolo.yaml \
        detections.det_id=<det_id> tracker.overrides.motion.interaction.w_alignment=0.1 ...
"""
import argparse
import contextlib
import csv
import itertools
import io
import json
import logging
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

from cmot.core.config import apply_overrides, load_yaml, resolve_experiment
from cmot.core.paths import configs_root, outputs_root
from cmot.datasets import build_dataset
from cmot.datasets.mot_txt import write_tracks
from cmot.detection import build_detection_source
from cmot.evaluation.trackeval_runner import evaluate_run, prepare_gt
from cmot.runner import track_sequence
from cmot.trackers.registry import build_tracker

METRICS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW")

_SETTINGS: dict = {}  # per worker: name -> (cfg, sequences, detections, gt_root)


def _load_setting(spec: dict) -> tuple:
    exp = load_yaml(configs_root() / "experiments" / f"{spec['experiment']}.yaml")
    cfg = resolve_experiment(apply_overrides(exp, spec.get("overrides", [])))
    dataset = build_dataset(cfg["dataset"])
    sequences = dataset.sequences(cfg["split"])
    source = build_detection_source(cfg["detections"], dataset.name, cfg["split"])
    detections = {seq.name: source.load(seq) for seq in sequences}
    gt_root = prepare_gt(dataset.name, cfg["split"], sequences)
    return cfg, sequences, detections, gt_root


def _init_worker(settings: dict) -> None:
    logging.disable(logging.WARNING)
    for name, spec in settings.items():
        _SETTINGS[name] = _load_setting(spec)


def _evaluate(job: tuple) -> dict:
    """Track and evaluate one parameter set on every setting."""
    index, params, tmp_root = job
    row = {"candidate": index, **params}
    for name, (cfg, sequences, detections, gt_root) in _SETTINGS.items():
        tracker_cfg = json.loads(json.dumps(cfg["tracker"]))
        tracker_cfg["motion"]["interaction"].update(params)
        tracker = build_tracker(tracker_cfg)
        out_filter = cfg["dataset"].get("output_filter", {})
        run_dir = Path(tmp_root) / f"{name}_{index}"
        (run_dir / "tracks").mkdir(parents=True)
        for seq in sequences:
            rows = track_sequence(
                tracker,
                detections[seq.name],
                seq.length,
                skip_empty_frames=cfg.get("runner", {}).get("skip_empty_frames", False),
                min_box_area=out_filter.get("min_box_area", 0.0),
                max_aspect_ratio=out_filter.get("max_aspect_ratio"),
            )
            write_tracks(run_dir / "tracks" / f"{seq.name}.txt", rows)
        with contextlib.redirect_stdout(io.StringIO()):  # TrackEval prints full tables
            metrics = evaluate_run(
                run_dir,
                gt_root,
                {s.name: s.length for s in sequences},
                do_preproc=cfg["dataset"].get("evaluation", {}).get("do_preproc", False),
                fixed_box_size=cfg["dataset"].get("evaluation", {}).get("fixed_box_size"),
            )["COMBINED_SEQ"]
        shutil.rmtree(run_dir)
        row.update({f"{name}_{k}": metrics[k] for k in METRICS})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="tuning YAML (configs/tuning/...)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("tune")

    tune = load_yaml(args.config)
    settings, objective = tune["settings"], tune.get("objective", "HOTA")
    out_dir = outputs_root() / "tuning" / f"{args.config.stem}_{datetime.now():%Y%m%d-%H%M%S}"
    tmp_root = out_dir / "tmp"
    tmp_root.mkdir(parents=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(tune, sort_keys=False))

    def score(row: dict) -> float:
        return sum(row[f"{name}_{objective}"] for name in settings) / len(settings)

    best = dict(tune["base"])
    results: list[dict] = []
    seen: dict[tuple, dict] = {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(settings,)) as pool:
        for stage, grid in enumerate(tune["stages"], start=1):
            keys = list(grid)
            candidates = [{**best, **dict(zip(keys, values))} for values in itertools.product(*grid.values())]
            todo = [c for c in candidates if tuple(sorted(c.items())) not in seen]
            log.info("Stage %d: %d candidates over %s (%d new)", stage, len(candidates), keys, len(todo))
            jobs = [(len(results) + i, params, str(tmp_root)) for i, params in enumerate(todo)]
            for row in pool.map(_evaluate, jobs):
                row["stage"] = stage
                row["score"] = score(row)
                results.append(row)
                seen[tuple(sorted((k, row[k]) for k in best))] = row
            stage_rows = [seen[tuple(sorted(c.items()))] for c in candidates]
            winner = max(stage_rows, key=lambda r: r["score"])
            best = {k: winner[k] for k in best}
            log.info("Stage %d best: %s -> mean %s %.2f", stage, best, objective, winner["score"])

    shutil.rmtree(tmp_root)
    columns = ["candidate", "stage", *tune["base"], "score", *(f"{n}_{k}" for n in settings for k in METRICS)]
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda r: -r["score"]))
    (out_dir / "best.yaml").write_text(yaml.safe_dump(best, sort_keys=False))

    baseline = {k: 0.0 for k in best if k.startswith("w_")}
    log.info("Best parameters: %s", best)
    for row in sorted(results, key=lambda r: -r["score"])[:10]:
        log.info("  %.2f  %s", row["score"], {k: row[k] for k in best})
    zero = next((r for r in results if all(r[k] == v for k, v in baseline.items())), None) if baseline else None
    if zero is not None:
        log.info("All weights zero (= OC-SORT): mean %s %.2f", objective, zero["score"])
    log.info("Results: %s", out_dir)


if __name__ == "__main__":
    main()
