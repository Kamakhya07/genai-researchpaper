"""Image loading utilities for unpaired MUNIT domains."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_paths(folder: Path, pattern: str = "*") -> list[Path]:
    paths = [
        path for path in sorted(folder.glob(pattern))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not paths:
        raise FileNotFoundError(f"No images found in {folder} using pattern {pattern!r}")
    return paths


def read_image_list(list_path: Path) -> list[Path]:
    paths = [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Image list has missing files; examples: {missing[:5]}")
    if not paths:
        raise ValueError(f"Image list is empty: {list_path}")
    return paths


def letterbox_rgb(image: Image.Image, size: int) -> Image.Image:
    """Resize without changing aspect ratio and pad to a square canvas."""
    image = image.convert("RGB")
    width, height = image.size
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas.paste(image, (left, top))
    return canvas


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32).copy()
    array = (array / 127.5) - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class UnpairedImageDataset(Dataset):
    """Samples independently from source and target image domains."""

    def __init__(
        self,
        source_images: list[Path],
        target_images: list[Path],
        image_size: int = 256,
        random_flip: bool = True,
    ) -> None:
        if not source_images or not target_images:
            raise ValueError("Both unpaired domains need at least one image.")
        self.source_images = source_images
        self.target_images = target_images
        self.image_size = image_size
        self.random_flip = random_flip

    def __len__(self) -> int:
        return max(len(self.source_images), len(self.target_images))

    def _load(self, path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            image = letterbox_rgb(image, self.image_size)
        if self.random_flip and random.random() < 0.5:
            image = ImageOps.mirror(image)
        return image_to_tensor(image)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        source = self.source_images[index % len(self.source_images)]
        target = random.choice(self.target_images)
        return self._load(source), self._load(target)
