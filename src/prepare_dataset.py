"""Validate the paper-linked condition folders and write reproducible YOLO split lists.

The source images and adjacent label files are never moved or changed. The output
contains absolute-path image lists, YAML configs, and a split manifest.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


CONDITIONS = {
    "clear": ("clear_weather", "clear", "clear-weather"),
    "rain": ("rain", "rainy"),
    "sunset": ("sunset",),
    "evening": ("evening",),
    "night": ("night",),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "pothole", 1: "manhole cover"}
FRAME_PATTERN = re.compile(r"^(?P<video>.+)_\d+$")


def yaml_quote(value: str) -> str:
    """Quote a YAML scalar safely using single-quoted style."""
    return "'" + value.replace("'", "''") + "'"


def write_yaml(path: Path, train_list: Path, val_list: Path, test_list: Path) -> None:
    names = "\n".join(f"  {class_id}: {yaml_quote(name)}" for class_id, name in CLASS_NAMES.items())
    contents = (
        f"train: {yaml_quote(train_list.resolve().as_posix())}\n"
        f"val: {yaml_quote(val_list.resolve().as_posix())}\n"
        f"test: {yaml_quote(test_list.resolve().as_posix())}\n"
        f"names:\n{names}\n"
    )
    path.write_text(contents, encoding="utf-8")


def sequence_id(image: Path) -> str:
    """Return the source-sequence prefix before the final frame number."""
    match = FRAME_PATTERN.match(image.stem)
    return match.group("video") if match else image.stem


def find_condition_dirs(dataset_root: Path) -> dict[str, Path]:
    child_dirs = {p.name.lower().replace(" ", "_"): p for p in dataset_root.iterdir() if p.is_dir()}
    found = {}
    for condition, aliases in CONDITIONS.items():
        matches = [child_dirs[a.lower().replace(" ", "_")] for a in aliases
                   if a.lower().replace(" ", "_") in child_dirs]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one folder for condition {condition}; aliases={aliases}, "
                f"matches={[str(p) for p in matches]}"
            )
        found[condition] = matches[0]
    return found


def validate_condition(condition: str, folder: Path) -> dict:
    images = sorted(p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images found under {folder}")
    box_counts: Counter[int] = Counter()
    empty_labels = 0
    missing_labels = []
    malformed_rows = []
    video_counts: Counter[str] = Counter()
    boxes_by_video: dict[str, Counter[int]] = defaultdict(Counter)

    for image in images:
        label = image.with_suffix(".txt")
        if not label.is_file():
            missing_labels.append(str(image))
            continue
        video = sequence_id(image)
        video_counts[video] += 1
        text = label.read_text(encoding="utf-8-sig").strip()
        if not text:
            empty_labels += 1
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            fields = line.split()
            try:
                if len(fields) != 5:
                    raise ValueError("expected 5 columns")
                class_id = int(fields[0])
                coords = [float(value) for value in fields[1:]]
                if class_id not in CLASS_NAMES:
                    raise ValueError(f"class id {class_id} is not in {sorted(CLASS_NAMES)}")
                if not all(math.isfinite(value) and 0 <= value <= 1 for value in coords):
                    raise ValueError("coordinates must be finite normalized values in [0, 1]")
                if coords[2] <= 0 or coords[3] <= 0:
                    raise ValueError("box width and height must be positive")
                box_counts[class_id] += 1
                boxes_by_video[video][class_id] += 1
            except ValueError as exc:
                malformed_rows.append(f"{label}:{line_no}: {exc}")

    if missing_labels or malformed_rows:
        details = []
        if missing_labels:
            details.append(f"{len(missing_labels)} images missing labels; examples={missing_labels[:5]}")
        if malformed_rows:
            details.append(f"{len(malformed_rows)} malformed rows; examples={malformed_rows[:5]}")
        raise ValueError(f"Dataset validation failed for {condition}: " + "; ".join(details))

    return {
        "condition": condition,
        "directory": str(folder.resolve()),
        "images": images,
        "empty_labels": empty_labels,
        "boxes_by_class": {CLASS_NAMES[k]: box_counts[k] for k in sorted(CLASS_NAMES)},
        "video_prefixes": dict(sorted(video_counts.items())),
        "boxes_by_video_prefix": {
            video: {CLASS_NAMES[k]: counts[k] for k in sorted(CLASS_NAMES)}
            for video, counts in sorted(boxes_by_video.items())
        },
    }


def write_image_list(path: Path, images: list[Path]) -> None:
    path.write_text("".join(f"{image.resolve().as_posix()}\n" for image in images), encoding="utf-8")


def make_video_disjoint_split(
    clear_data: dict,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[dict[str, list[Path]], dict[str, list[str]], dict[str, dict[str, int]]]:
    """Assign complete clear-weather sequences to train/val/test.

    Exhaustively searches assignments for this small sequence dataset and chooses
    the split closest to requested image and class-box fractions. No sequence is
    divided across splits.
    """
    groups: dict[str, list[Path]] = defaultdict(list)
    for image in clear_data["images"]:
        groups[sequence_id(image)].append(image)
    if len(groups) < 3:
        raise ValueError(
            f"Video-disjoint splitting needs at least 3 distinct sequences; found {len(groups)}."
        )

    fractions = {
        "train": 1.0 - val_fraction - test_fraction,
        "val": val_fraction,
        "test": test_fraction,
    }
    split_names = tuple(fractions)
    group_names = sorted(groups)
    random.Random(seed).shuffle(group_names)  # deterministic tie-breaking
    total_images = len(clear_data["images"])
    total_boxes = Counter()
    for counts in clear_data["boxes_by_video_prefix"].values():
        for class_name, count in counts.items():
            total_boxes[class_name] += count

    best_score = float("inf")
    best_assignment = None
    for assignment in itertools.product(range(len(split_names)), repeat=len(group_names)):
        if set(assignment) != set(range(len(split_names))):
            continue
        image_counts = Counter()
        box_counts = {name: Counter() for name in split_names}
        groups_by_split = {name: [] for name in split_names}
        for group, split_index in zip(group_names, assignment):
            split_name = split_names[split_index]
            groups_by_split[split_name].append(group)
            image_counts[split_name] += len(groups[group])
            for class_name, count in clear_data["boxes_by_video_prefix"].get(group, {}).items():
                box_counts[split_name][class_name] += count

        score = 0.0
        for split_name, fraction in fractions.items():
            target_images = max(total_images * fraction, 1.0)
            score += ((image_counts[split_name] - target_images) / target_images) ** 2
            for class_name, total in total_boxes.items():
                target_boxes = max(total * fraction, 1.0)
                score += 0.5 * ((box_counts[split_name][class_name] - target_boxes) / target_boxes) ** 2
                if total and not box_counts[split_name][class_name]:
                    score += 1.0

        if score < best_score:
            best_score = score
            best_assignment = groups_by_split

    if best_assignment is None:
        raise RuntimeError("Could not construct a non-empty video-disjoint split.")

    images_by_split = {
        split_name: sorted(image for group in group_list for image in groups[group])
        for split_name, group_list in best_assignment.items()
    }
    observed_box_counts = {}
    for split_name, group_list in best_assignment.items():
        split_counts = Counter()
        for group in group_list:
            split_counts.update(clear_data["boxes_by_video_prefix"].get(group, {}))
        observed_box_counts[split_name] = {
            class_name: split_counts[class_name] for class_name in total_boxes
        }
    return images_by_split, best_assignment, observed_box_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Root containing Clear_weather, Rain, Sunset, Evening, Night")
    parser.add_argument("--output-dir", required=True, help="New directory for lists, YAML files, and manifest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if output_dir == dataset_root or dataset_root in output_dir.parents:
        raise ValueError("Choose an output directory outside the original dataset folder.")
    if args.val_fraction <= 0 or args.test_fraction <= 0 or args.val_fraction + args.test_fraction >= 1:
        raise ValueError("Validation/test fractions must be positive and sum to less than 1.")

    dirs = find_condition_dirs(dataset_root)
    audited = {condition: validate_condition(condition, folder) for condition, folder in dirs.items()}
    clear_images = list(audited["clear"]["images"])
    random.Random(args.seed).shuffle(clear_images)
    n_val = round(len(clear_images) * args.val_fraction)
    n_test = round(len(clear_images) * args.test_fraction)
    n_train = len(clear_images) - n_val - n_test
    train_images = clear_images[:n_train]
    val_images = clear_images[n_train:n_train + n_val]
    clear_test_images = clear_images[n_train + n_val:]
    video_split, video_groups, video_box_counts = make_video_disjoint_split(
        audited["clear"], args.val_fraction, args.test_fraction, args.seed
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    list_paths = {}
    for name, images in (
        ("clear_train.txt", train_images),
        ("clear_val.txt", val_images),
        ("clear_test.txt", clear_test_images),
        ("clear_video_train.txt", video_split["train"]),
        ("clear_video_val.txt", video_split["val"]),
        ("clear_video_test.txt", video_split["test"]),
    ):
        target = output_dir / name
        write_image_list(target, images)
        list_paths[name] = target

    adverse_images = {}
    for condition in ("rain", "sunset", "evening", "night"):
        images = list(audited[condition]["images"])
        adverse_images[condition] = images
        target = output_dir / f"{condition}_test.txt"
        write_image_list(target, images)
        list_paths[f"{condition}_test.txt"] = target
    all_adverse = [image for condition in ("rain", "sunset", "evening", "night")
                   for image in adverse_images[condition]]
    all_adverse_path = output_dir / "all_adverse_test.txt"
    write_image_list(all_adverse_path, all_adverse)
    list_paths["all_adverse_test.txt"] = all_adverse_path

    write_yaml(output_dir / "clear_weather.yaml", list_paths["clear_train.txt"],
               list_paths["clear_val.txt"], list_paths["clear_test.txt"])
    write_yaml(output_dir / "clear_video_disjoint.yaml", list_paths["clear_video_train.txt"],
               list_paths["clear_video_val.txt"], list_paths["clear_video_test.txt"])
    write_yaml(output_dir / "all_adverse.yaml", list_paths["clear_train.txt"],
               list_paths["clear_val.txt"], all_adverse_path)
    for condition in ("rain", "sunset", "evening", "night"):
        write_yaml(output_dir / f"test_{condition}.yaml", list_paths["clear_train.txt"],
                   list_paths["clear_val.txt"], list_paths[f"{condition}_test.txt"])
        write_yaml(output_dir / f"test_{condition}_video_disjoint.yaml",
                   list_paths["clear_video_train.txt"], list_paths["clear_video_val.txt"],
                   list_paths[f"{condition}_test.txt"])
    write_yaml(output_dir / "all_adverse_video_disjoint.yaml",
               list_paths["clear_video_train.txt"], list_paths["clear_video_val.txt"],
               all_adverse_path)

    prefix_split: dict[str, set[str]] = defaultdict(set)
    for split_name, split_images in (("train", train_images), ("val", val_images), ("clear_test", clear_test_images)):
        for image in split_images:
            prefix_split[sequence_id(image)].add(split_name)
    overlap_prefixes = sorted(prefix for prefix, splits in prefix_split.items() if len(splits) > 1)

    video_prefixes_crossing_video_splits: dict[str, set[str]] = defaultdict(set)
    for split_name, split_images in video_split.items():
        for image in split_images:
            video_prefixes_crossing_video_splits[sequence_id(image)].add(split_name)
    video_split_overlap = sorted(
        prefix for prefix, splits in video_prefixes_crossing_video_splits.items()
        if len(splits) > 1
    )
    if video_split_overlap:
        raise RuntimeError(f"Video-disjoint split leaked sequences across splits: {video_split_overlap}")

    manifest = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "split_policy": "random image-level split of clear-weather images; no source files copied or changed",
        "seed": args.seed,
        "requested_fractions": {"train": 1 - args.val_fraction - args.test_fraction,
                                "val": args.val_fraction, "test": args.test_fraction},
        "clear_split_counts": {"train": len(train_images), "val": len(val_images), "test": len(clear_test_images)},
        "image_random_video_prefixes_by_split": {
            "train": sorted({sequence_id(image) for image in train_images}),
            "val": sorted({sequence_id(image) for image in val_images}),
            "test": sorted({sequence_id(image) for image in clear_test_images}),
        },
        "video_disjoint_split_policy": "assign complete clear-weather filename sequence prefixes to one split; choose the assignment nearest requested image and per-class box fractions",
        "video_disjoint_split_counts": {
            split_name: len(images) for split_name, images in video_split.items()
        },
        "video_disjoint_actual_fractions": {
            split_name: len(images) / len(audited["clear"]["images"])
            for split_name, images in video_split.items()
        },
        "video_disjoint_groups_by_split": video_groups,
        "video_disjoint_boxes_by_class": video_box_counts,
        "video_prefixes_crossing_video_disjoint_splits": video_split_overlap,
        "condition_counts": {
            condition: {
                "images": len(data["images"]),
                "empty_labels": data["empty_labels"],
                "boxes_by_class": data["boxes_by_class"],
                "video_prefix_count": len(data["video_prefixes"]),
            }
            for condition, data in audited.items()
        },
        "video_prefixes_crossing_clear_splits": overlap_prefixes,
        "warning": "The image-random split can put neighboring frames from one sequence in multiple splits. Use clear_video_disjoint.yaml for the stricter follow-up; the small number of source sequences means its split fractions will differ from the requested 70/15/15.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nGenerated YAML files and image lists under: {output_dir}")


if __name__ == "__main__":
    main()
