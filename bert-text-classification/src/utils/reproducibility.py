"""Reproducibility and hardware/device detection utilities.

Limitations:
    - Exact bitwise reproducibility is NOT guaranteed across different hardware
      backends (CPU vs. Apple MPS vs. NVIDIA CUDA), OS versions, PyTorch versions,
      or driver/library builds due to differences in floating-point accumulation
      order and parallel reduction kernels.
    - Apple MPS does not provide full deterministic-kernel parity with CUDA
      cuDNN. Some operations may remain nondeterministic on MPS/CUDA even when
      deterministic mode is requested.
    - Setting ``PYTHONHASHSEED`` inside a running Python process does not
      retroactively change the hash seed used for the current interpreter; export
      it before launching Python for full hash-seed determinism.
"""

from __future__ import annotations

import os
import platform
import random
from typing import Any

import numpy as np
import torch

SEED: int = 42


def set_seed(seed: int = SEED, deterministic: bool = False) -> dict[str, Any]:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments.

    Args:
        seed: Non-negative integer seed value. Defaults to ``SEED`` (42).
        deterministic: If ``True``, enables PyTorch deterministic algorithm
            mode with ``warn_only=True`` so unsupported ops warn instead of
            raising errors. Disabled by default to avoid blocking supported
            operations on Apple MPS or CUDA.

    Returns:
        Summary dictionary describing the applied seed settings and backend state.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cuda_seeded = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cuda_seeded = True

    mps_seeded = False
    if torch.backends.mps.is_available() and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
        mps_seeded = True

    deterministic_enabled = False
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        deterministic_enabled = True
        if torch.cuda.is_available() and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    return {
        "seed": seed,
        "python_hash_seed": os.environ["PYTHONHASHSEED"],
        "python_random_seeded": True,
        "numpy_seeded": True,
        "torch_cpu_seeded": True,
        "cuda_seeded": cuda_seeded,
        "mps_seeded": mps_seeded,
        "deterministic_warn_only": deterministic_enabled,
    }


def get_device(prefer_mps: bool = True) -> torch.device:
    """Return the active computation device without forcing unavailable backends.

    Priority order:
        1. ``cuda`` (if available)
        2. ``mps`` (if ``prefer_mps`` is True and MPS is built & available)
        3. ``cpu``
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_info(prefer_mps: bool = True) -> dict[str, Any]:
    """Report the active computation device and platform metadata."""
    device = get_device(prefer_mps=prefer_mps)
    return {
        "active_device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
