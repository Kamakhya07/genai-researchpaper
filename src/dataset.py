"""Dataset checks and visualization helpers for YOLO detection datasets."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_data_config(config_path: str | Path) -> dict:
    path = Path(config_path).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict) or "names" not in config:
        raise ValueError("Dataset YAML must define class names under 'names'.")
    names = config["names"]
    config["names"] = list(names.values()) if isinstance(names, dict) else list(names)
    config["_config_dir"] = str(path.parent)
    return config


def resolve_split(config: dict, split: str) -> list[Path]:
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    value = config.get(split)
    if value is None:
        return []
    root = Path(config.get("path", config["_config_dir"]))
    if not root.is_absolute():
        root = Path(config["_config_dir"]) / root
    entries = value if isinstance(value, list) else [value]
    images: list[Path] = []
    for entry in entries:
        target = Path(entry)
        if not target.is_absolute():
            target = root / target
        if target.is_dir():
            images.extend(p for p in target.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif target.is_file() and target.suffix.lower() == ".txt":
            for line in target.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p = Path(line.strip())
                    images.append(p if p.is_absolute() else target.parent / p)
        elif target.is_file() and target.suffix.lower() in IMAGE_SUFFIXES:
            images.append(target)
    return sorted(set(images))


def label_for_image(image_path: Path) -> Path:
    """Map .../images/<split>/x.jpg to .../labels/<split>/x.txt."""
    parts = list(image_path.parts)
    image_indices = [i for i, part in enumerate(parts) if part.lower() == "images"]
    if image_indices:
        parts[image_indices[-1]] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def inspect_dataset(config_path: str | Path) -> dict:
    config = load_data_config(config_path)
    summary = {"splits": {}, "classes": config["names"]}
    for split in ("train", "val", "test"):
        images = resolve_split(config, split)
        missing, corrupt, boxes = [], [], 0
        class_counts: Counter[int] = Counter()
        for image in images:
            label = label_for_image(image)
            if not label.exists():
                missing.append(str(image))
                continue
            try:
                with Image.open(image) as im:
                    im.verify()
            except Exception:
                corrupt.append(str(image))
                continue
            for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Invalid YOLO row {label}:{line_no}: expected 5 values")
                cls, *coords = map(float, fields)
                if not cls.is_integer() or not 0 <= int(cls) < len(config["names"]):
                    raise ValueError(f"Invalid class id in {label}:{line_no}")
                if any(v < 0 or v > 1 for v in coords):
                    raise ValueError(f"Normalized box values must be in [0,1]: {label}:{line_no}")
                boxes += 1
                class_counts[int(cls)] += 1
        summary["splits"][split] = {
            "images": len(images), "boxes": boxes, "missing_labels": missing,
            "corrupt_images": corrupt,
            "boxes_by_class": {config["names"][k]: v for k, v in sorted(class_counts.items())},
        }
    return summary


def summarize_weather_metadata(csv_path: str | Path) -> dict:
    """Count user-supplied weather labels from a CSV with image,condition columns."""
    counts: Counter[str] = Counter()
    rows = 0
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"image", "condition"}.issubset(reader.fieldnames):
            raise ValueError("Weather CSV must have 'image' and 'condition' columns.")
        for row in reader:
            if row.get("image", "").strip() and row.get("condition", "").strip():
                counts[row["condition"].strip()] += 1
                rows += 1
    return {"metadata_rows": rows, "images_by_condition": dict(sorted(counts.items())),
            "note": "Counts supplied labels; this is not an image-based weather classifier."}


def draw_sample(image_path: str | Path, output_path: str | Path, class_names: list[str]) -> Path:
    image_path, output_path = Path(image_path), Path(output_path)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    label_path = label_for_image(image_path)
    width, height = image.size
    if label_path.exists():
        for row in label_path.read_text(encoding="utf-8").splitlines():
            vals = row.split()
            if len(vals) != 5:
                continue
            cls, xc, yc, bw, bh = map(float, vals)
            x1, y1 = (xc - bw / 2) * width, (yc - bh / 2) * height
            x2, y2 = (xc + bw / 2) * width, (yc + bh / 2) * height
            draw.rectangle((x1, y1, x2, y2), outline="lime", width=max(2, width // 400))
            name = class_names[int(cls)] if int(cls) < len(class_names) else str(int(cls))
            draw.text((x1, max(0, y1 - 16)), name, fill="lime")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_yaml", help="YOLO dataset YAML")
    parser.add_argument("--weather-csv", help="Optional CSV with image,condition metadata columns")
    args = parser.parse_args()
    import json
    result = inspect_dataset(args.data_yaml)
    if args.weather_csv:
        result["weather_metadata"] = summarize_weather_metadata(args.weather_csv)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
