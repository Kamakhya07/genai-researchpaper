"""Train an Ultralytics YOLOv8 baseline on a YOLO-format dataset."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


def train(args: argparse.Namespace):
    model = YOLO(args.resume if args.resume else args.weights)
    train_args = dict(
        data=args.data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        lr0=args.lr, optimizer=args.optimizer, project=args.project, name=args.name,
        device=args.device, workers=args.workers, patience=args.patience,
        pretrained=not bool(args.resume), resume=bool(args.resume),
        plots=True, save=True, val=True, seed=args.seed,
    )
    if args.weather_column:
        print("Weather labels are metadata; YOLO detection training does not train a weather classifier.")
    result = model.train(**train_args)
    run_dir = Path(model.trainer.save_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items()}
    config["recorded_at"] = datetime.now().astimezone().isoformat()
    (run_dir / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Training outputs: {run_dir}")
    print(f"Best checkpoint: {run_dir / 'weights' / 'best.pt'}")
    print(f"Last checkpoint (resume): {run_dir / 'weights' / 'last.pt'}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Dataset YAML path")
    parser.add_argument("--weights", default="yolov8n.pt", help="Starting model/weights")
    parser.add_argument("--resume", default=None, help="Resume from a last.pt checkpoint")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--optimizer", default="auto", choices=["auto", "SGD", "Adam", "AdamW", "RMSProp"])
    parser.add_argument("--project", default="results")
    parser.add_argument("--name", default="yolov8_baseline")
    parser.add_argument("--device", default="", help="Examples: 0, cpu; blank selects automatically")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weather-column", action="store_true", help="Indicates the dataset has weather metadata")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
