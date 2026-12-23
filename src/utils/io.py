"""File I/O utilities for saving and loading arrays and model checkpoints."""

import json
import os
from typing import Any

import numpy as np

__all__ = [
    "save_numpy",
    "load_numpy",
    "save_checkpoint",
    "load_checkpoint",
    "ensure_dir",
    "write_json",
    "read_json",
]


def ensure_dir(path: str) -> None:
    """Create a directory (and all parents) if it does not already exist.

    Args:
        path: Directory path to create.
    """
    os.makedirs(path, exist_ok=True)


def write_json(data: Any, path: str) -> None:
    """Write data as JSON. An interrupted write never leaves a partial file."""
    partial = f"{path}.partial"
    with open(partial, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(partial, path)


def read_json(path: str) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_numpy(array: np.ndarray, path: str) -> None:
    """Save a NumPy array to disk in .npy format.

    Creates parent directories if they do not exist.

    Args:
        array: NumPy array to save.
        path: Destination file path (should end in .npy).
    """
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    np.save(path, array)


def load_numpy(path: str) -> np.ndarray:
    """Load a NumPy array from a .npy file.

    Args:
        path: Path to the .npy file.

    Returns:
        Loaded NumPy array.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"NumPy file not found: {path}")
    return np.load(path)


def save_checkpoint(state: dict, path: str) -> None:
    """Save a model checkpoint dictionary to disk.

    Uses PyTorch serialization. Creates parent directories if needed.

    Args:
        state: Dictionary containing model state_dict, optimizer state,
               epoch, and any other metadata to persist.
        path: Destination file path (should end in .pth or .pt).
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for save_checkpoint.") from exc

    ensure_dir(os.path.dirname(os.path.abspath(path)))
    torch.save(state, path)


def load_checkpoint(path: str) -> dict:
    """Load a model checkpoint from disk.

    Args:
        path: Path to the checkpoint file.

    Returns:
        Dictionary with saved state.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for load_checkpoint.") from exc

    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu")
