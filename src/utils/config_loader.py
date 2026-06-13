"""Configuration loading and merging utilities.

Two config formats are supported:

  Flat format (default.yaml):
      Top-level keys like data, model, training, etc.
      Used as the global default and merged into every scenario.

  Scenario format (experiment_*.yaml):
      scenario:   {name, description, output_root}
      seeds:      list of ints
      base:       flat config overrides applied to every experiment
      experiments: list of {name, overrides}

  load_scenario_config() handles both formats and always returns the expanded
  scenario dict. Use it as the entry point from run.py.
"""

import copy
import os
from typing import Any, Dict, List

import yaml

__all__ = ["load_config", "merge_configs", "get_config", "load_scenario_config"]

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

    Values in override take precedence over default. Nested dicts are merged
    recursively; all other types are replaced entirely.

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
    """Load a config file and merge with the default configuration.

    For flat configs. If path is None, returns the default configuration only.

    Args:
        path: Optional path to an override YAML file.

    Returns:
        Fully merged flat configuration dictionary.
    """
    default_path = os.path.normpath(_DEFAULT_CONFIG_PATH)
    default = load_config(default_path)
    if path is None:
        return default
    override = load_config(path)
    return merge_configs(default, override)


def load_scenario_config(path: str) -> dict:
    """Load and expand a scenario configuration file.

    Handles both flat configs (single experiment, backward compat) and the
    scenario format with multiple experiments.

    Returns a dict with:
        scenario:     {name, description, output_root}
        seeds:        list of seed integers
        base:         fully-merged base config (default.yaml + base overrides)
        experiments:  list of {name: str, config: dict} where config is the
                      fully-merged per-experiment config (base + overrides).

    Args:
        path: Path to the scenario YAML file.

    Returns:
        Expanded scenario dict.
    """
    raw = load_config(path)
    default_path = os.path.normpath(_DEFAULT_CONFIG_PATH)
    default = load_config(default_path)

    # Flat config fallback: treat as a single-experiment scenario
    if "scenario" not in raw:
        merged = merge_configs(default, raw)
        seed = merged.get("training", {}).get("seed", 42)
        return {
            "scenario": {
                "name": "default",
                "description": "Single experiment from flat config",
                "output_root": merged.get("training", {}).get("checkpoint_dir", "outputs/default"),
            },
            "seeds": [seed],
            "base": merged,
            "experiments": [{"name": "default", "config": merged}],
        }

    # Merge base overrides on top of default
    base_overrides = raw.get("base", {})
    base_config = merge_configs(default, base_overrides)

    # Expand each experiment
    experiments: List[Dict] = []
    for exp in raw.get("experiments", []):
        exp_overrides = exp.get("overrides", {})
        exp_config = merge_configs(base_config, exp_overrides)
        experiments.append({"name": exp["name"], "config": exp_config})

    scenario_block = raw.get("scenario", {})
    if "output_root" not in scenario_block:
        scenario_block["output_root"] = f"outputs/{scenario_block.get('name', 'scenario')}"

    return {
        "scenario": scenario_block,
        "seeds": raw.get("seeds", [42]),
        "base": base_config,
        "experiments": experiments,
    }
