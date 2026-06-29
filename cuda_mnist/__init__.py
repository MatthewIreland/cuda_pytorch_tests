"""CUDA PyTorch MNIST tests.

A small, self-contained collection of PyTorch training examples that train
simple neural networks on MNIST *on the GPU* and assert that the loss/accuracy
curve has roughly the right shape.

Every training run in this package runs on CUDA. There is intentionally no CPU
fallback: a run that does not exercise the GPU is treated as a failure.
"""

from .device import get_cuda_device, require_cuda
from .data import get_dataloaders
from .models import CNN, MLP, build_model
from .train import PRECISIONS, History, evaluate, train_model

__all__ = [
    "get_cuda_device",
    "require_cuda",
    "get_dataloaders",
    "CNN",
    "MLP",
    "build_model",
    "History",
    "evaluate",
    "train_model",
    "PRECISIONS",
]
