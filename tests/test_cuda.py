"""CUDA sanity checks.

These run first and fail loudly if the GPU path is not actually being used. The
whole project is pointless if training silently runs on the CPU, so we assert
the GPU is present and that real CUDA kernels execute.
"""

from __future__ import annotations

import torch

from cuda_mnist import build_model
from cuda_mnist.device import require_cuda


def test_cuda_is_available() -> None:
    assert torch.cuda.is_available(), (
        "CUDA is not available. This suite only tests PyTorch's CUDA backend; "
        "ensure an NVIDIA GPU + driver are present and a CUDA build of torch is "
        "installed."
    )


def test_torch_built_with_cuda() -> None:
    assert torch.version.cuda is not None, "This torch build has no CUDA support."


def test_tensor_op_runs_on_gpu() -> None:
    device = require_cuda()
    a = torch.randn(512, 512, device=device)
    b = torch.randn(512, 512, device=device)
    c = a @ b
    torch.cuda.synchronize()
    assert c.is_cuda
    assert c.shape == (512, 512)
    assert torch.isfinite(c).all()


def test_gpu_matches_cpu_matmul() -> None:
    """A GPU result should match the CPU result (correct kernels, not just fast)."""
    torch.manual_seed(0)
    a = torch.randn(256, 256)
    b = torch.randn(256, 256)
    cpu = a @ b
    gpu = (a.cuda() @ b.cuda()).cpu()
    assert torch.allclose(cpu, gpu, atol=1e-3, rtol=1e-3)


def test_model_moves_to_cuda() -> None:
    device = require_cuda()
    for name in ("mlp", "cnn"):
        model = build_model(name).to(device)
        assert next(model.parameters()).is_cuda
        x = torch.randn(8, 1, 28, 28, device=device)
        y = model(x)
        assert y.is_cuda
        assert y.shape == (8, 10)
