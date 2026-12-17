"""Evaluate YOLO weights and save actual metrics, confusion matrix, and PR plot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="")
    parser.add_argument("--output", default="results/evaluation")
    parser.add_argument("--model-name", default=None, help="Label used in the model comparison table")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                        batch=args.batch, device=args.device, project=str(out),
                        name="validation", plots=True, save_json=True)
    metric_values = {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                     "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map)}
    (out / "metrics.json").write_text(json.dumps(metric_values, indent=2), encoding="utf-8")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metric_values.keys())
        writer.writeheader(); writer.writerow(metric_values)
    comparison_path = out / "model_comparison.csv"
    comparison_row = {"model": args.model_name or Path(args.weights).stem,
                      "weights": args.weights, "dataset_yaml": args.data, "split": args.split,
                      "imgsz": args.imgsz, "evaluated_at": datetime.now().astimezone().isoformat(),
                      **metric_values}
    is_new = not comparison_path.exists()
    with comparison_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=comparison_row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(comparison_row)
    print(json.dumps(metric_values, indent=2))
    print(f"Plots and confusion matrix saved under {out}; comparison table: {comparison_path}")


if __name__ == "__main__":
    main()
