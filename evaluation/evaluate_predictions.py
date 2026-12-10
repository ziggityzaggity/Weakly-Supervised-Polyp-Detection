"""Evaluate train.py prediction files and export one CSV/JSON row per run.

Example: python3 -m evaluation.evaluate_predictions --runs runs/mean runs/m2_k8 --split test
"""
import argparse
import csv
import json
import math
from pathlib import Path

import torch

from evaluation.evaluation import (evaluate, binary_metrics, get_frame_predictions,
                        threshold_at_specificity)


def load_records(run, split):
    # Only load trusted prediction files from our own training pipeline.
    return torch.load(run / f"predictions_{split}.pt", map_location="cpu", weights_only=True)


def held_out_operating_points(val, test, target):
    """Select thresholds on validation, apply unchanged to test."""
    vy, vs = [r["label"] for r in val], [r["video_prob"] for r in val]
    ty, ts = [r["label"] for r in test], [r["video_prob"] for r in test]
    result = {}
    for name, (y1, s1, y2, s2) in {
        "video": (vy, vs, ty, ts),
        "frame": (*get_frame_predictions(val), *get_frame_predictions(test)),
    }.items():
        cutoff = threshold_at_specificity(y1, s1, target)
        result[f"{name}_val_threshold"] = cutoff
        for metric in ("sensitivity", "specificity"):
            result[f"{name}_test_{metric}_at_val_threshold"] = (
                float("nan") if math.isnan(cutoff) else binary_metrics(y2, s2, cutoff)[metric])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--specificity", type=float, default=0.95)
    parser.add_argument("--small_area", type=float, default=0.01)
    parser.add_argument("--out", type=Path, default=Path("results/metrics.csv"))
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        records = load_records(run, args.split)
        config_path = run / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        row = {"run": str(run), "model": config.get("model"), "k": config.get("k"),
               "seed": config.get("seed"), "train_fraction": config.get("train_fraction"),
               "split": args.split, "target_specificity": args.specificity,
               "small_area_fraction": args.small_area}
        row.update(evaluate(records, specificity=args.specificity, small_area_fraction=args.small_area))
        if args.split == "test" and (run / "predictions_val.pt").exists():
            row.update(held_out_operating_points(load_records(run, "val"), records, args.specificity))
        rows.append(row)
        print(f"{run}: video AUROC={row['video_auroc']:.4f}, frame AP={row['frame_ap']:.4f}, "
              f"top-1 hit={row['patch_hit_rate']:.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Standard JSON has no NaN or Infinity. Preserve +inf threshold as text;
    # other undefined values are null in JSON and blank in CSV.
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return "+inf" if value == float("inf") else None
        return value
    rows = [{k: clean(v) for k, v in row.items()} for row in rows]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print("Saved", args.out, "and", args.out.with_suffix(".json"))


if __name__ == "__main__":
    main()
