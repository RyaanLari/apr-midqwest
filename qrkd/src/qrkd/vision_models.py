"""Compact vision classifiers with explicit, shared-grid QRKD feature taps."""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


class VisionClassifier(nn.Module):
    """Return logits normally, or (logits, native NCHW tap) via forward_features."""

    def __init__(self, *, architecture_id, input_shape, grid_id, trunk, feature_shape, hidden):
        super().__init__()
        self.architecture_id = architecture_id
        self.input_shape = input_shape
        self.grid_id = grid_id
        self.feature_layer = "trunk." + list(dict(trunk.named_children()))[-1]
        self.feature_shape = feature_shape
        self.trunk = trunk
        channels, height, width = feature_shape
        self.fc = nn.Linear(channels * height * width, hidden)
        self.head = nn.Linear(hidden, 10)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if images.ndim != 4 or tuple(images.shape[1:]) != self.input_shape:
            raise ValueError(f"Expected NCHW images with CHW {self.input_shape}")
        spatial = self.trunk(images)
        hidden = torch.relu(self.fc(spatial.flatten(1)))
        return self.head(hidden), spatial

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_features(images)[0]


def build_vision_model(dataset: str, role: str) -> VisionClassifier:
    """Construct a fresh teacher/student. Seed, pixel normalization and freezing are caller-owned."""
    if role not in ("teacher", "student"):
        raise ValueError("role must be 'teacher' or 'student'")
    if dataset == "mnist":
        first, second, hidden = (1, 18, 31) if role == "teacher" else (19, 4, 4)
        layers = [
            ("conv1", nn.Conv2d(1, first, 3, padding=1, bias=False)), ("relu1", nn.ReLU()),
            ("conv2", nn.Conv2d(first, second, 3, padding=1, bias=False)), ("relu2", nn.ReLU()),
            ("pool", nn.MaxPool2d(2)), ("down4", nn.AdaptiveAvgPool2d((4, 4))),
            ("conv3", nn.Conv2d(second, 12, 1, bias=False)), ("relu3", nn.ReLU()),
        ]
        return VisionClassifier(
            architecture_id=f"mnist_merlin_f61fb9a_spatial_v1_{role}", input_shape=(1, 28, 28),
            grid_id="mnist_pool2_adaptive4_v1", trunk=nn.Sequential(OrderedDict(layers)),
            feature_shape=(12, 4, 4), hidden=hidden,
        )
    if dataset == "cifar10":
        layers = []
        widths = (3, 4, 24, 24, 32, 32)
        for index, (incoming, outgoing) in enumerate(zip(widths, widths[1:]), start=1):
            layers.extend([
                (f"conv{index}", nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False)),
                (f"relu{index}", nn.ReLU()),
            ])
            if index in (2, 4):
                layers.append((f"pool{index}", nn.MaxPool2d(2)))
        return VisionClassifier(
            architecture_id=f"cifar10_local_vgg5_8x8_v1_{role}", input_shape=(3, 32, 32),
            grid_id="cifar10_pool2_pool2_v1", trunk=nn.Sequential(OrderedDict(layers)),
            feature_shape=(32, 8, 8), hidden=124 if role == "teacher" else 28,
        )
    raise ValueError("dataset must be 'mnist' or 'cifar10'")
