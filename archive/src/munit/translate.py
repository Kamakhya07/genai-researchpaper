"""Generate MUNIT candidates from clear training images and carry labels provisionally."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from .data import image_to_tensor, letterbox_rgb, read_image_list
from .model import MUNIT


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[MUNIT, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = MUNIT(
        base_channels=int(config["base_channels"]),
        style_dim=int(config["style_dim"]),
        residual_blocks=int(config["residual_blocks"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def transformed_yolo_labels(label_path: Path, original_size: tuple[int, int], output_size: int) -> list[str]:
    """Map normalized boxes through aspect-preserving resize and centered padding."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing source label: {label_path}")
    text = label_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []

    original_width, original_height = original_size
    scale = min(output_size / original_width, output_size / original_height)
    resized_width = round(original_width * scale)
    resized_height = round(original_height * scale)
    pad_x = (output_size - resized_width) / 2
    pad_y = (output_size - resized_height) / 2
    mapped = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"Malformed YOLO row {label_path}:{line_number}")
        class_id = int(values[0])
        xc, yc, box_w, box_h = map(float, values[1:])
        new_xc = (xc * original_width * scale + pad_x) / output_size
        new_yc = (yc * original_height * scale + pad_y) / output_size
        new_w = box_w * original_width * scale / output_size
        new_h = box_h * original_height * scale / output_size
        if not (0 <= new_xc <= 1 and 0 <= new_yc <= 1 and 0 < new_w <= 1 and 0 < new_h <= 1):
            raise ValueError(f"Transformed box outside normalized bounds: {label_path}:{line_number}")
        mapped.append(f"{class_id} {new_xc:.7f} {new_yc:.7f} {new_w:.7f} {new_h:.7f}")
    return mapped


def translate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("Translation requires a CUDA GPU. Use --allow-cpu only for a tiny debug run.")
    model, checkpoint_config = load_model(Path(args.checkpoint), device)
    source_images = read_image_list(Path(args.source_list))
    output_root = Path(args.output)
    image_dir = output_root / "images"
    label_dir = output_root / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "review_manifest.csv"
    manifest_fields = [
        "source_image", "source_label", "synthetic_image", "synthetic_label",
        "target_condition", "style_seed", "checkpoint", "checkpoint_sha256", "review_status",
    ]
    checkpoint_hash = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    existing_candidates: set[tuple[str, str, str]] = set()
    if manifest_path.is_file():
        with manifest_path.open(newline="", encoding="utf-8-sig") as existing_file:
            for row in csv.DictReader(existing_file):
                existing_candidates.add((row["source_image"], row["target_condition"], row["style_seed"]))
    write_header = not manifest_path.exists()
    with manifest_path.open("a", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=manifest_fields)
        if write_header:
            writer.writeheader()

        for image_index, source_path in enumerate(source_images):
            label_path = source_path.with_suffix(".txt")
            with Image.open(source_path) as opened:
                original_size = opened.size
                source_image = letterbox_rgb(opened, args.image_size)
            source_tensor = image_to_tensor(source_image).unsqueeze(0).to(device)
            provisional_labels = transformed_yolo_labels(label_path, original_size, args.image_size)

            for variant in range(args.variants):
                style_seed = args.seed + image_index * args.variants + variant
                candidate_key = (str(source_path.resolve()), args.target_condition, str(style_seed))
                if candidate_key in existing_candidates:
                    continue
                generator = torch.Generator(device=device).manual_seed(style_seed)
                style = torch.randn(1, model.style_dim, generator=generator, device=device)
                with torch.inference_mode():
                    generated = model.translate_a_to_b(source_tensor, style=style)[0]
                generated = generated.detach().float().cpu().clamp(-1, 1)
                array = ((generated.permute(1, 2, 0).numpy() + 1.0) * 127.5).round().clip(0, 255).astype("uint8")
                stem = f"{source_path.stem}__{args.target_condition}__v{variant:02d}"
                generated_image_path = image_dir / f"{stem}.png"
                generated_label_path = label_dir / f"{stem}.txt"
                Image.fromarray(array, mode="RGB").save(generated_image_path)
                generated_label_path.write_text("\n".join(provisional_labels), encoding="utf-8")
                writer.writerow({
                    "source_image": str(source_path.resolve()),
                    "source_label": str(label_path.resolve()),
                    "synthetic_image": str(generated_image_path.resolve()),
                    "synthetic_label": str(generated_label_path.resolve()),
                    "target_condition": args.target_condition,
                    "style_seed": style_seed,
                    "checkpoint": str(Path(args.checkpoint).resolve()),
                    "checkpoint_sha256": checkpoint_hash,
                    "review_status": "pending",
                })
                existing_candidates.add(candidate_key)
            if (image_index + 1) % args.log_every == 0 or image_index + 1 == len(source_images):
                print(f"Translated {image_index + 1}/{len(source_images)} source images")

    (output_root / "translation_config.json").write_text(
        json.dumps({
            "target_condition": args.target_condition,
            "source_count": len(source_images),
            "variants_per_source": args.variants,
            "image_size": args.image_size,
            "seed": args.seed,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "training_config": checkpoint_config,
            "label_policy": "YOLO boxes are provisionally transformed through letterbox; human review required before detector training.",
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Candidates saved under: {output_root}")
    print(f"Review manifest: {manifest_path}")
    print("All generated examples remain pending; none are approved for detector training automatically.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-list", required=True, help="Clear TRAIN image list only; never pass validation or test lists")
    parser.add_argument("--target-condition", required=True, choices=["rain", "sunset", "evening", "night"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--variants", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--allow-cpu", action="store_true", help="Allow tiny CPU debug runs; not suitable for research translation")
    args = parser.parse_args()
    translate(args)


if __name__ == "__main__":
    main()
