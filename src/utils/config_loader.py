"""Configuration loading and merging utilities."""

import copy
import os
from typing import Any

import yaml

__all__ = ["load_config", "merge_configs", "get_config"]

# Path to the default config relative to this file
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "configs", "default.yaml"
)


def load_config(path: str) -> dict:
    """Load a YAML configuration file.

    Args:
        path: Path to the YAML file.

    Returns:
        Dictionary with configuration key-value pairs.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        yaml.YAMLError: If the file cannot be parsed.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config if config is not None else {}


def merge_configs(default: dict, override: dict) -> dict:
    """Deep-merge two configuration dictionaries.

    Values in override take precedence over default. Nested dicts are
    merged recursively; all other types are replaced entirely.

    Args:
        default: Base configuration dictionary.
        override: Partial configuration with values to override.

    Returns:
        New dictionary with merged configuration.
    """
    result = copy.deepcopy(default)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_config(path: str = None) -> dict:
    """Load a config file and merge with default configuration.

    If path is None, returns the default configuration only.
    If path points to a partial config, it is merged on top of the default.

    Args:
        path: Optional path to an override YAML file.

    Returns:
        Fully merged configuration dictionary.
    """
    default_path = os.path.normpath(_DEFAULT_CONFIG_PATH)
    default = load_config(default_path)
    if path is None:
        return default
    override = load_config(path)
    return merge_configs(default, override)
