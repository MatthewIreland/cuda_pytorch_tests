"""CUDA device helpers.

The whole point of this project is to exercise PyTorch's CUDA backend, so we
deliberately refuse to run on the CPU. ``require_cuda`` raises a clear error if
no GPU is available rather than silently falling back, which would make a
"passing" test meaningless.
"""

from __future__ import annotations

import torch


class CudaUnavailableError(RuntimeError):
    """Raised when CUDA is required but not available."""


def require_cuda() -> torch.device:
    """Return the CUDA device, or raise if CUDA is not available.

    Raises:
        CudaUnavailableError: if ``torch.cuda.is_available()`` is False.
    """
    if not torch.cuda.is_available():
        raise CudaUnavailableError(
            "CUDA is not available. This project only tests PyTorch's CUDA "
            "backend; there is no CPU fallback by design. Check that an NVIDIA "
            "GPU is present, the driver is loaded (`nvidia-smi`), and that a "
            "CUDA-enabled build of PyTorch is installed "
            "(`python -c \"import torch; print(torch.version.cuda)\"`)."
        )
    return torch.device("cuda")


def get_cuda_device() -> torch.device:
    """Alias for :func:`require_cuda`, kept for readability at call sites."""
    return require_cuda()


def describe_cuda() -> str:
    """Return a human-readable one-line description of the active GPU."""
    device = require_cuda()
    index = device.index or 0
    name = torch.cuda.get_device_name(index)
    major, minor = torch.cuda.get_device_capability(index)
    total_gb = torch.cuda.get_device_properties(index).total_memory / 1024**3
    return (
        f"{name} (sm_{major}{minor}, {total_gb:.1f} GiB), "
        f"torch {torch.__version__}, CUDA {torch.version.cuda}"
    )
