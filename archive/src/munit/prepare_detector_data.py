"""Build a YOLO training list from clear train images plus human-approved MUNIT candidates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml


def image_list(value: str | list, base_dir: Path) -> list[str]:
    if isinstance(value, list):
        entries = [str(item) for item in value]
    else:
        path = Path(value)
        if not path.is_absolute():
            path = base_dir / path
        if path.is_dir():
            entries = [str(p.resolve()) for p in sorted(path.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
        else:
            entries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    resolved = [str(Path(item).resolve()) for item in entries]
    missing = [item for item in resolved if not Path(item).is_file()]
    if missing:
        raise FileNotFoundError(f"Image list contains missing files; examples: {missing[:5]}")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear-yaml", required=True, help="The video-clip split YAML used for the baseline")
    parser.add_argument("--review-manifest", required=True, help="MUNIT review_manifest.csv edited by human reviewers")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--require-reviewed", action="store_true", help="Fail if any candidate is still pending")
    args = parser.parse_args()

    clear_yaml = Path(args.clear_yaml).resolve()
    config = yaml.safe_load(clear_yaml.read_text(encoding="utf-8"))
    train_images = image_list(config["train"], clear_yaml.parent)
    train_set = {str(Path(path).resolve()) for path in train_images}
    train_paths_by_name: dict[str, list[str]] = {}
    for train_path in train_images:
        resolved_train_path = str(Path(train_path).resolve())
        train_paths_by_name.setdefault(Path(train_path).name, []).append(resolved_train_path)
    val_images = image_list(config["val"], clear_yaml.parent)
    test_images = image_list(config["test"], clear_yaml.parent)

    manifest_path = Path(args.review_manifest).resolve()
    with manifest_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows in review manifest: {manifest_path}")

    unknown_statuses = sorted({row.get("review_status", "").strip().lower() for row in rows} - {"pending", "accepted", "rejected"})
    if unknown_statuses:
        raise ValueError(f"Unsupported review_status values: {unknown_statuses}. Use pending, accepted, or rejected.")
    pending = [row for row in rows if row["review_status"].strip().lower() == "pending"]
    accepted = [row for row in rows if row["review_status"].strip().lower() == "accepted"]
    if args.require_reviewed and pending:
        raise ValueError(f"{len(pending)} generated candidates still have review_status=pending.")
    if not accepted:
        raise ValueError("No MUNIT candidates are accepted. Review candidate images first; none are added automatically.")

    accepted_images = []
    target_conditions = set()
    for row in accepted:
        source_path = Path(row["source_image"])
        source = str(source_path.resolve())
        # The Colab pilot translates local cached copies for speed, so its
        # manifest may point to /content/... rather than the original Drive
        # image. Map by basename, but only when that basename is unique in the
        # Clear training split; reject ambiguous or unknown sources.
        if source not in train_set:
            matching_train_paths = train_paths_by_name.get(source_path.name, [])
            if len(matching_train_paths) == 1:
                source = matching_train_paths[0]
            elif len(matching_train_paths) > 1:
                raise ValueError(
                    f"Cached source basename is ambiguous in Clear train split: {source_path.name}"
                )
        if source not in train_set:
            raise ValueError(f"Synthetic source was not in the Clear training split: {source}")
        generated_image = Path(row["synthetic_image"]).resolve()
        generated_label = Path(row["synthetic_label"]).resolve()
        if not generated_image.is_file() or not generated_label.is_file():
            raise FileNotFoundError(f"Accepted image/label missing: {generated_image}, {generated_label}")
        accepted_images.append(str(generated_image))
        target_conditions.add(row["target_condition"])

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_list = output_dir / "approved_train_images.txt"
    train_list.write_text("".join(f"{item}\n" for item in train_images + accepted_images), encoding="utf-8")

    augmented_config = dict(config)
    augmented_config["train"] = str(train_list)
    output_yaml = output_dir / "clear_video_munit_augmented.yaml"
    output_yaml.write_text(yaml.safe_dump(augmented_config, sort_keys=False), encoding="utf-8")

    record = {
        "base_yaml": str(clear_yaml),
        "review_manifest": str(manifest_path),
        "output_yaml": str(output_yaml),
        "clear_train_images": len(train_images),
        "approved_synthetic_images": len(accepted_images),
        "pending_candidates_not_used": len(pending),
        "validation_images": len(val_images),
        "test_images": len(test_images),
        "target_conditions": sorted(target_conditions),
        "note": "Only human-approved synthetic images enter training. Validation/test lists are retained from the baseline YAML.",
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
