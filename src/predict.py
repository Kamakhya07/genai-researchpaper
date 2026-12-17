"""Run prediction and save annotated images with optional weather grouping."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="Image, directory, video, or camera id")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="")
    parser.add_argument("--weather", choices=["clear", "rainy", "evening", "night", "unknown"], default="unknown",
                        help="Optional known condition tag; this is not predicted by the model")
    parser.add_argument("--output", default="predictions")
    args = parser.parse_args()
    root = Path(args.output) / args.weather
    YOLO(args.weights).predict(source=args.source, imgsz=args.imgsz, conf=args.conf,
                               device=args.device, save=True, project=str(root), name="detections")
    saved = [str(root / "detections")]
    summary = {"weights": args.weights, "source": args.source, "weather_tag": args.weather,
               "weather_tag_is_user_supplied": args.weather != "unknown", "outputs": saved}
    root.mkdir(parents=True, exist_ok=True)
    (root / "prediction_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
