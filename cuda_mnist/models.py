"""Two small MNIST classifiers.

Both are deliberately simple. The MLP is the minimal "does training work at all"
model; the CNN leans on convolution kernels (cuDNN) and so gives broader CUDA
coverage. Neither is meant to be state of the art.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """A plain two-hidden-layer fully connected network."""

    def __init__(self, hidden: int = 256, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN(nn.Module):
    """A small LeNet-style convolutional network."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


_MODELS = {"mlp": MLP, "cnn": CNN}


def build_model(name: str) -> nn.Module:
    """Construct a model by name (``"mlp"`` or ``"cnn"``)."""
    key = name.lower()
    if key not in _MODELS:
        raise ValueError(
            f"Unknown model {name!r}; expected one of {sorted(_MODELS)}."
        )
    return _MODELS[key]()
