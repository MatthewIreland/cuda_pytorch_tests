"""MNIST data loading.

We use torchvision's MNIST dataset with the standard normalization. Data is
downloaded on first use into ``data/`` (overridable). DataLoaders pin memory so
host-to-device transfers go through the faster pinned path, which is the natural
thing to do when everything downstream runs on CUDA.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Canonical MNIST per-channel mean/std (single grayscale channel).
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

DEFAULT_DATA_DIR = os.environ.get(
    "CUDA_MNIST_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)


def _transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )


def get_dataloaders(
    batch_size: int = 128,
    eval_batch_size: int = 512,
    data_dir: str = DEFAULT_DATA_DIR,
    download: bool = True,
    train_subset: int | None = None,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Return ``(train_loader, test_loader)`` for MNIST.

    Args:
        batch_size: minibatch size for the training loader.
        eval_batch_size: (larger) minibatch size for evaluation.
        data_dir: directory to download/cache the dataset in.
        download: whether to download the data if missing.
        train_subset: if set, use only the first N training examples. Useful for
            fast smoke tests; ``None`` uses the full 60k training set.
        num_workers: DataLoader worker processes.
    """
    transform = _transform()
    train_set = datasets.MNIST(
        data_dir, train=True, download=download, transform=transform
    )
    test_set = datasets.MNIST(
        data_dir, train=False, download=download, transform=transform
    )

    if train_subset is not None:
        train_set = Subset(train_set, range(min(train_subset, len(train_set))))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    return train_loader, test_loader
