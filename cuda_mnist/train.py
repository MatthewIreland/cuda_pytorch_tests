"""Training and evaluation loop.

``train_model`` trains a model on MNIST *on the GPU* and returns a
:class:`History` describing the accuracy/loss curve, including the accuracy of
the untrained (randomly initialized) network. The tests assert on the shape of
that curve.

A guard explicitly verifies that the model parameters and the data live on CUDA
during the step, so a run that quietly executed on the CPU would fail loudly.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import List

import torch
from torch import nn

from .data import get_dataloaders
from .device import require_cuda
from .models import build_model

# Supported precision modes. Each exercises a different part of the GPU:
#   "fp32"     - true FP32 GEMMs/convs on the plain CUDA cores (TF32 off).
#   "tf32"     - FP32 inputs, TF32 math -> tensor cores (Ampere+).
#   "amp-bf16" - autocast to bfloat16 -> tensor cores, with FP32 master weights.
PRECISIONS = ("fp32", "tf32", "amp-bf16")


def _configure_backend(precision: str) -> None:
    """Set the global cuBLAS/cuDNN precision flags for ``precision``.

    These are process-global toggles; every run sets them explicitly so the
    outcome does not depend on the order tests happen to run in.
    """
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    elif precision == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    elif precision == "amp-bf16":
        # Under autocast the matmul/conv inputs are cast to bf16, so the TF32
        # flags are moot; keep them off so the non-autocast ops stay FP32-exact.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    else:
        raise ValueError(
            f"Unknown precision {precision!r}; expected one of {PRECISIONS}."
        )


def _autocast(precision: str):
    """Return a fresh autocast context for ``precision`` (no-op unless AMP)."""
    if precision == "amp-bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@dataclass
class History:
    """Per-epoch training history.

    ``test_acc[i]`` / ``test_loss[i]`` are measured after ``epochs[i]`` epochs of
    training. ``initial_acc`` / ``initial_loss`` are measured *before* any
    training (epoch 0), i.e. on the randomly initialized network.
    """

    model_name: str
    initial_acc: float
    initial_loss: float
    precision: str = "fp32"
    epochs: List[int] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    test_loss: List[float] = field(default_factory=list)
    test_acc: List[float] = field(default_factory=list)
    device_name: str = ""

    def acc_at(self, epoch: int) -> float:
        """Return test accuracy recorded after exactly ``epoch`` epochs."""
        try:
            return self.test_acc[self.epochs.index(epoch)]
        except ValueError as exc:  # pragma: no cover - guard for misuse
            raise KeyError(
                f"No accuracy recorded at epoch {epoch}; have {self.epochs}."
            ) from exc

    @property
    def final_acc(self) -> float:
        return self.test_acc[-1]


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, device: torch.device, precision: str = "fp32"
) -> tuple[float, float]:
    """Return ``(average_loss, accuracy)`` of ``model`` over ``loader``."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with _autocast(precision):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        total_loss += float(loss.item())
        correct += int((outputs.argmax(dim=1) == targets).sum().item())
        total += targets.size(0)
    return total_loss / total, correct / total


def _assert_on_cuda(model: nn.Module, inputs: torch.Tensor) -> None:
    """Fail loudly if training is not actually happening on the GPU."""
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("Model parameters are not on CUDA.")
    if not inputs.is_cuda:
        raise RuntimeError("Input batch is not on CUDA.")


def train_model(
    model_name: str = "cnn",
    epochs: int = 5,
    lr: float = 1e-3,
    batch_size: int = 128,
    seed: int = 0,
    precision: str = "fp32",
    train_subset: int | None = None,
    download: bool = True,
    log: bool = False,
) -> History:
    """Train ``model_name`` on MNIST on the GPU and return its :class:`History`.

    The model and every batch are moved to CUDA; :func:`require_cuda` raises if no
    GPU is available, so there is no silent CPU fallback.

    ``precision`` selects which GPU math path is exercised: ``"fp32"`` (plain
    CUDA cores), ``"tf32"`` (tensor cores, FP32 inputs) or ``"amp-bf16"``
    (tensor cores via bfloat16 autocast). See :data:`PRECISIONS`.
    """
    device = require_cuda()
    _configure_backend(precision)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_loader, test_loader = get_dataloaders(
        batch_size=batch_size, download=download, train_subset=train_subset
    )

    model = build_model(model_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Epoch 0: the randomly initialized network. We expect ~chance accuracy.
    initial_loss, initial_acc = evaluate(model, test_loader, device, precision)
    history = History(
        model_name=model_name,
        initial_acc=initial_acc,
        initial_loss=initial_loss,
        precision=precision,
        device_name=torch.cuda.get_device_name(device.index or 0),
    )
    if log:
        print(
            f"[{model_name}/{precision}] epoch  0  "
            f"test_acc={initial_acc:.4f}  test_loss={initial_loss:.4f}  (untrained)"
        )

    checked_cuda = False
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if not checked_cuda:
                _assert_on_cuda(model, inputs)
                checked_cuda = True

            optimizer.zero_grad(set_to_none=True)
            with _autocast(precision):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * targets.size(0)
            seen += targets.size(0)

        train_loss = running_loss / seen
        test_loss, test_acc = evaluate(model, test_loader, device, precision)

        history.epochs.append(epoch)
        history.train_loss.append(train_loss)
        history.test_loss.append(test_loss)
        history.test_acc.append(test_acc)
        if log:
            print(
                f"[{model_name}/{precision}] epoch {epoch:2d}  "
                f"test_acc={test_acc:.4f}  test_loss={test_loss:.4f}  "
                f"train_loss={train_loss:.4f}"
            )

    return history
