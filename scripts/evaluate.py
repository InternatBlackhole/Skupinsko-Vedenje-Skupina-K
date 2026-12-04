"""Re-evaluate an existing run directory (e.g. after changing metric settings).

Example:
    python scripts/evaluate.py outputs/runs/sweetfish/test_half/ocsort/kf_cv_xysr/<run_id>
    python scripts/evaluate.py <run_dir> --fixed-box-size 100 100   # run saved before the setting existed
"""
import argparse
import json
from pathlib import Path

from cmot.core.config import load_yaml
from cmot.datasets import build_dataset
from cmot.evaluation.trackeval_runner import evaluate_run, prepare_gt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--fixed-box-size", type=float, nargs=2, metavar=("W", "H"), default=None,
                        help="evaluate boxes as WxH around their centre (default: the run's dataset config)")
    args = parser.parse_args()

    cfg = load_yaml(args.run_dir / "config.resolved.yaml")
    dataset = build_dataset(cfg["dataset"])
    sequences = dataset.sequences(cfg["split"])
    gt_root = prepare_gt(dataset.name, cfg["split"], sequences)
    metrics = evaluate_run(
        args.run_dir,
        gt_root,
        {s.name: s.length for s in sequences},
        do_preproc=cfg["dataset"].get("evaluation", {}).get("do_preproc", False),
        fixed_box_size=args.fixed_box_size or cfg["dataset"].get("evaluation", {}).get("fixed_box_size"),
    )
    (args.run_dir / "metrics" / "summary.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["COMBINED_SEQ"], indent=2))


if __name__ == "__main__":
    main()
