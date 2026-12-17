"""Train a compact MUNIT model on two unpaired image folders."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import UnpairedImageDataset, image_paths, read_image_list
from .model import MUNIT


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, base_channels: int = 32, scales: int = 2) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList()
        for _ in range(scales):
            layers: list[nn.Module] = []
            channels = [3, base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
            for index in range(len(channels) - 1):
                layers.append(nn.Conv2d(channels[index], channels[index + 1], 4, stride=2, padding=1))
                if index > 0:
                    layers.append(nn.InstanceNorm2d(channels[index + 1], affine=True))
                layers.append(nn.LeakyReLU(0.2, inplace=True))
            layers.append(nn.Conv2d(channels[-1], 1, 1))
            self.discriminators.append(nn.Sequential(*layers))
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        x = image
        for discriminator in self.discriminators:
            outputs.append(discriminator(x))
            x = self.downsample(x)
        return outputs


def set_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


def discriminator_loss(real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]) -> torch.Tensor:
    losses = [0.5 * ((real - 1.0).square().mean() + fake.square().mean())
              for real, fake in zip(real_logits, fake_logits)]
    return torch.stack(losses).mean()


def generator_adversarial_loss(fake_logits: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([0.5 * (logits - 1.0).square().mean() for logits in fake_logits]).mean()


def save_checkpoint(
    path: Path,
    model: MUNIT,
    discriminator_a: MultiScaleDiscriminator,
    discriminator_b: MultiScaleDiscriminator,
    optimizer_g: torch.optim.Optimizer,
    optimizer_da: torch.optim.Optimizer,
    optimizer_db: torch.optim.Optimizer,
    step: int,
    config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "discriminator_a": discriminator_a.state_dict(),
        "discriminator_b": discriminator_b.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_da": optimizer_da.state_dict(),
        "optimizer_db": optimizer_db.state_dict(),
        "config": config,
    }, path)


def infinite_batches(loader: DataLoader):
    """Repeat a loader without caching every batch in memory."""
    while True:
        for batch in loader:
            yield batch


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.source_list:
        source_images = read_image_list(Path(args.source_list))
    else:
        source_images = image_paths(Path(args.source_dir), args.source_glob)
    target_images = image_paths(Path(args.target_dir), args.target_glob)
    if len(source_images) < 2 or len(target_images) < 2:
        raise ValueError("Each MUNIT domain needs at least two images for a useful pilot.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("MUNIT training requires a CUDA GPU. Use Colab with a GPU, or pass --allow-cpu for a tiny debug run.")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Source domain images: {len(source_images)}")
    print(f"Target domain images: {len(target_images)}")
    print(f"Training size: {args.image_size}; batch size: {args.batch_size}; steps: {args.steps}")

    dataset = UnpairedImageDataset(source_images, target_images, args.image_size, random_flip=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    batches = infinite_batches(loader)

    model = MUNIT(args.base_channels, args.style_dim, args.residual_blocks).to(device)
    discriminator_a = MultiScaleDiscriminator(args.discriminator_channels, args.discriminator_scales).to(device)
    discriminator_b = MultiScaleDiscriminator(args.discriminator_channels, args.discriminator_scales).to(device)
    optimizer_g = torch.optim.Adam(model.parameters_for_generator(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_da = torch.optim.Adam(discriminator_a.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_db = torch.optim.Adam(discriminator_b.parameters(), lr=args.lr, betas=(0.5, 0.999))
    start_step = 0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        discriminator_a.load_state_dict(checkpoint["discriminator_a"])
        discriminator_b.load_state_dict(checkpoint["discriminator_b"])
        optimizer_g.load_state_dict(checkpoint["optimizer_g"])
        optimizer_da.load_state_dict(checkpoint["optimizer_da"])
        optimizer_db.load_state_dict(checkpoint["optimizer_db"])
        start_step = int(checkpoint["step"])
        print(f"Resuming from step {start_step}")

    run_dir = Path(args.output)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["source_count"] = len(source_images)
    config["target_count"] = len(target_images)
    config["device"] = str(device)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_path = run_dir / "losses.csv"
    write_header = not log_path.exists() or start_step == 0
    with log_path.open("w" if write_header else "a", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=[
            "step", "d_a", "d_b", "g_adv", "image_recon", "content_recon", "style_recon", "g_total", "seconds"
        ])
        if write_header:
            writer.writeheader()

        started = time.time()
        for step in range(start_step + 1, args.steps + 1):
            source, target = next(batches)
            source = source.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            random_style_a = torch.randn(source.shape[0], args.style_dim, device=device)
            random_style_b = torch.randn(target.shape[0], args.style_dim, device=device)

            # Update the two domain discriminators using detached translations.
            set_trainable(discriminator_a, True)
            set_trainable(discriminator_b, True)
            with torch.no_grad():
                source_content = model.content_encoder_a(source)
                target_content = model.content_encoder_b(target)
                fake_a_for_d = model.decoder_a(target_content, random_style_a)
                fake_b_for_d = model.decoder_b(source_content, random_style_b)

            optimizer_da.zero_grad(set_to_none=True)
            loss_da = discriminator_loss(discriminator_a(source), discriminator_a(fake_a_for_d))
            loss_da.backward()
            optimizer_da.step()

            optimizer_db.zero_grad(set_to_none=True)
            loss_db = discriminator_loss(discriminator_b(target), discriminator_b(fake_b_for_d))
            loss_db.backward()
            optimizer_db.step()

            # Update encoders and decoders. Freeze D weights, but keep gradients through D(input).
            set_trainable(discriminator_a, False)
            set_trainable(discriminator_b, False)
            optimizer_g.zero_grad(set_to_none=True)

            content_a = model.content_encoder_a(source)
            style_a = model.style_encoder_a(source)
            content_b = model.content_encoder_b(target)
            style_b = model.style_encoder_b(target)
            reconstruction_a = model.decoder_a(content_a, style_a)
            reconstruction_b = model.decoder_b(content_b, style_b)
            fake_b = model.decoder_b(content_a, random_style_b)
            fake_a = model.decoder_a(content_b, random_style_a)

            content_a_cycle = model.content_encoder_b(fake_b)
            style_b_cycle = model.style_encoder_b(fake_b)
            content_b_cycle = model.content_encoder_a(fake_a)
            style_a_cycle = model.style_encoder_a(fake_a)

            loss_image = nn.functional.l1_loss(reconstruction_a, source) + nn.functional.l1_loss(reconstruction_b, target)
            loss_content = nn.functional.l1_loss(content_a_cycle, content_a.detach()) + nn.functional.l1_loss(content_b_cycle, content_b.detach())
            loss_style = nn.functional.l1_loss(style_b_cycle, random_style_b) + nn.functional.l1_loss(style_a_cycle, random_style_a)
            loss_adv = generator_adversarial_loss(discriminator_a(fake_a)) + generator_adversarial_loss(discriminator_b(fake_b))
            loss_g = (
                args.lambda_gan * loss_adv
                + args.lambda_image * loss_image
                + args.lambda_content * loss_content
                + args.lambda_style * loss_style
            )
            loss_g.backward()
            optimizer_g.step()
            set_trainable(discriminator_a, True)
            set_trainable(discriminator_b, True)

            elapsed = time.time() - started
            values = {
                "step": step,
                "d_a": float(loss_da.detach().cpu()),
                "d_b": float(loss_db.detach().cpu()),
                "g_adv": float(loss_adv.detach().cpu()),
                "image_recon": float(loss_image.detach().cpu()),
                "content_recon": float(loss_content.detach().cpu()),
                "style_recon": float(loss_style.detach().cpu()),
                "g_total": float(loss_g.detach().cpu()),
                "seconds": round(elapsed, 2),
            }
            writer.writerow(values)
            log_file.flush()

            if step == 1 or step % args.log_every == 0:
                print(
                    f"step {step}/{args.steps} | D_A {values['d_a']:.3f} | D_B {values['d_b']:.3f} "
                    f"| G {values['g_total']:.3f} | image {values['image_recon']:.3f} "
                    f"| content {values['content_recon']:.3f} | style {values['style_recon']:.3f}"
                )
            if step % args.checkpoint_every == 0 or step == args.steps:
                save_checkpoint(run_dir / "checkpoint_latest.pt", model, discriminator_a, discriminator_b,
                                optimizer_g, optimizer_da, optimizer_db, step, config)
                print(f"Saved checkpoint at step {step}: {run_dir / 'checkpoint_latest.pt'}")

    print(f"Training log: {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=None, help="Folder for source-domain images")
    parser.add_argument("--source-list", default=None, help="Text file listing source-domain images (one absolute path per line)")
    parser.add_argument("--source-glob", default="*", help="Image filename pattern inside --source-dir")
    parser.add_argument("--target-dir", required=True, help="Folder for unpaired target-domain images")
    parser.add_argument("--target-glob", default="*", help="Image filename pattern inside --target-dir")
    parser.add_argument("--output", required=True, help="Run folder for config, losses, and checkpoints")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--style-dim", type=int, default=8)
    parser.add_argument("--residual-blocks", type=int, default=2)
    parser.add_argument("--discriminator-channels", type=int, default=32)
    parser.add_argument("--discriminator-scales", type=int, default=2)
    parser.add_argument("--lambda-gan", type=float, default=1.0)
    parser.add_argument("--lambda-image", type=float, default=10.0)
    parser.add_argument("--lambda-content", type=float, default=1.0)
    parser.add_argument("--lambda-style", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None, help="Optional checkpoint_latest.pt path")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow tiny CPU debug runs; not suitable for research training")
    args = parser.parse_args()
    if not args.source_dir and not args.source_list:
        parser.error("Provide either --source-dir or --source-list.")
    train(args)


if __name__ == "__main__":
    main()
