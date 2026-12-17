"""A compact PyTorch MUNIT reimplementation for this research project.

It follows MUNIT's content/style factorization, bidirectional translation,
image/latent reconstruction, and adversarial objectives. It is an educational
reimplementation, not a copy of NVIDIA's legacy repository or an exact match to
the 2024 pothole paper's training setup.
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F


def _conv(in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> nn.Sequential:
    # For stride-2 4x4 convolutions, pad by one so an even input dimension is
    # halved exactly (and the two decoder upsampling stages recover its size).
    padding = kernel_size // 2 if kernel_size % 2 else kernel_size // 2 - 1
    return nn.Sequential(
        nn.ReflectionPad2d(padding),
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0),
    )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _conv(channels, channels, 3),
            nn.InstanceNorm2d(channels, affine=True),
            nn.ReLU(inplace=True),
            _conv(channels, channels, 3),
            nn.InstanceNorm2d(channels, affine=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class AdaptiveInstanceNorm2d(nn.Module):
    """Instance normalization whose scale and bias come from a style code."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight: torch.Tensor | None = None
        self.bias: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is None or self.bias is None:
            raise RuntimeError("AdaIN style parameters were not assigned by the decoder.")
        batch, channels, height, width = x.shape
        y = x.reshape(1, batch * channels, height, width)
        mean = y.mean(dim=(2, 3), keepdim=True)
        variance = y.var(dim=(2, 3), unbiased=False, keepdim=True)
        y = (y - mean) / torch.sqrt(variance + self.eps)
        y = y.reshape(batch, channels, height, width)
        return y * self.weight[:, :, None, None] + self.bias[:, :, None, None]


class AdaINResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = AdaptiveInstanceNorm2d(channels)
        self.conv1 = _conv(channels, channels, 3)
        self.norm2 = AdaptiveInstanceNorm2d(channels)
        self.conv2 = _conv(channels, channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.norm1(x), inplace=True))
        y = self.conv2(F.relu(self.norm2(y), inplace=True))
        return x + y


class ContentEncoder(nn.Module):
    def __init__(self, base_channels: int, residual_blocks: int) -> None:
        super().__init__()
        c = base_channels
        self.layers = nn.Sequential(
            _conv(3, c, 7), nn.InstanceNorm2d(c, affine=True), nn.ReLU(inplace=True),
            _conv(c, c * 2, 4, stride=2), nn.InstanceNorm2d(c * 2, affine=True), nn.ReLU(inplace=True),
            _conv(c * 2, c * 4, 4, stride=2), nn.InstanceNorm2d(c * 4, affine=True), nn.ReLU(inplace=True),
            *(ResidualBlock(c * 4) for _ in range(residual_blocks)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class StyleEncoder(nn.Module):
    def __init__(self, base_channels: int, style_dim: int) -> None:
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            _conv(3, c, 7), nn.ReLU(inplace=True),
            _conv(c, c * 2, 4, stride=2), nn.ReLU(inplace=True),
            _conv(c * 2, c * 4, 4, stride=2), nn.ReLU(inplace=True),
            _conv(c * 4, c * 4, 4, stride=2), nn.ReLU(inplace=True),
            _conv(c * 4, c * 4, 4, stride=2), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.projection = nn.Linear(c * 4, style_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.features(x)).flatten(1)
        return self.projection(features)


class Decoder(nn.Module):
    def __init__(self, base_channels: int, style_dim: int, residual_blocks: int) -> None:
        super().__init__()
        c = base_channels * 4
        self.residual = nn.Sequential(*(AdaINResidualBlock(c) for _ in range(residual_blocks)))
        adain_layers = [layer for layer in self.modules() if isinstance(layer, AdaptiveInstanceNorm2d)]
        adain_parameters = sum(2 * layer.channels for layer in adain_layers)
        self.style_mlp = nn.Sequential(
            nn.Linear(style_dim, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 256), nn.ReLU(inplace=True),
            nn.Linear(256, adain_parameters),
        )
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv(c, base_channels * 2, 5), nn.InstanceNorm2d(base_channels * 2, affine=True), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv(base_channels * 2, base_channels, 5), nn.InstanceNorm2d(base_channels, affine=True), nn.ReLU(inplace=True),
            _conv(base_channels, 3, 7), nn.Tanh(),
        )

    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        parameters = self.style_mlp(style)
        offset = 0
        for layer in self.modules():
            if isinstance(layer, AdaptiveInstanceNorm2d):
                count = layer.channels
                layer.bias = parameters[:, offset:offset + count]
                layer.weight = parameters[:, offset + count:offset + 2 * count]
                offset += 2 * count
        return self.upsample(self.residual(content))


class MUNIT(nn.Module):
    """Two-domain MUNIT model with separate encoders and decoders per domain."""

    def __init__(
        self,
        base_channels: int = 32,
        style_dim: int = 8,
        residual_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.style_dim = style_dim
        self.content_encoder_a = ContentEncoder(base_channels, residual_blocks)
        self.style_encoder_a = StyleEncoder(base_channels, style_dim)
        self.decoder_a = Decoder(base_channels, style_dim, residual_blocks)
        self.content_encoder_b = ContentEncoder(base_channels, residual_blocks)
        self.style_encoder_b = StyleEncoder(base_channels, style_dim)
        self.decoder_b = Decoder(base_channels, style_dim, residual_blocks)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.zeros_(module.bias)

    def translate_a_to_b(self, image: torch.Tensor, style: torch.Tensor | None = None) -> torch.Tensor:
        content = self.content_encoder_a(image)
        if style is None:
            style = torch.randn(image.shape[0], self.style_dim, device=image.device)
        return self.decoder_b(content, style)

    def translate_b_to_a(self, image: torch.Tensor, style: torch.Tensor | None = None) -> torch.Tensor:
        content = self.content_encoder_b(image)
        if style is None:
            style = torch.randn(image.shape[0], self.style_dim, device=image.device)
        return self.decoder_a(content, style)

    def parameters_for_generator(self) -> Iterable[nn.Parameter]:
        modules = (
            self.content_encoder_a, self.style_encoder_a, self.decoder_a,
            self.content_encoder_b, self.style_encoder_b, self.decoder_b,
        )
        for module in modules:
            yield from module.parameters()
