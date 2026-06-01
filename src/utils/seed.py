"""Reproducibility utilities for random seed management."""

import random

import numpy as np

__all__ = ["set_seed"]


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (CPU and CUDA).

    Call this at the start of each experiment to ensure reproducibility.
    Sets deterministic algorithms where possible.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
