"""Configuration loading and merging utilities.

Two config formats are supported:

  Flat format (default.yaml):
      Top-level keys like data, model, training, etc.
      Used as the global default and merged into every scenario.

  Scenario format (experiment_*.yaml):
      scenario:   {name, description, output_root}
      eval_split: "val" or "test", the only split evaluated after training
      folds:      list of ints
      seeds:      list of ints
      base:       flat config overrides applied to every experiment
      experiments: list of {name, overrides}

  A setting that waits for a decision has the value TBD. The loader refuses the
  file while one remains.

  load_scenario_config() handles both formats and always returns the expanded
  scenario dict. Use it as the entry point from run.py.
"""

import copy
import os
from typing import Any, Dict, List, Optional

import yaml

from src.utils.logger import get_logger

__all__ = [
    "TBD",
    "load_config",
    "merge_configs",
    "get_config",
    "find_tbd",
    "load_scenario_config",
]

TBD = "TBD"

logger = get_logger("config_loader")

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


def find_tbd(node: Any, path: str = "") -> List[str]:
    """Return the paths of all settings that are still TBD."""
    if isinstance(node, dict):
        items = [(f"{path}.{key}".lstrip("."), value) for key, value in node.items()]
    elif isinstance(node, list):
        items = [(f"{path}[{i}]", value) for i, value in enumerate(node)]
    else:
        return [path] if node == TBD else []
    return [found for child, value in items for found in find_tbd(value, child)]


def _drop_tbd(node: Any) -> Any:
    """Return a copy without the keys whose value holds a TBD."""
    if isinstance(node, dict):
        return {
            key: _drop_tbd(value)
            for key, value in node.items()
            if value != TBD and not (isinstance(value, list) and TBD in value)
        }
    if isinstance(node, list):
        return [_drop_tbd(value) for value in node]
    return node


def load_scenario_config(
    path: str, default_for_tbd: bool = False, variants: Optional[List[str]] = None
) -> dict:
    """Load and expand a scenario configuration file.

    Handles both flat configs (single experiment, backward compat) and the
    scenario format with multiple experiments.

    Returns a dict with:
        scenario:     {name, description, output_root}
        eval_split:   "val", "test", or None if the file does not say
        folds:        list of folds (default: data.fold of the base config)
        seeds:        list of seed integers
        base:         fully-merged base config (default.yaml + base overrides)
        experiments:  list of {name: str, config: dict} where config is the
                      fully-merged per-experiment config (base + overrides).

    Args:
        path: Path to the scenario YAML file.
        default_for_tbd: Use the value of default.yaml for every TBD setting.
            Only for wiring checks, whose results are thrown away.
        variants: Keep only these experiments. The TBD settings of the others
            are ignored. Default: all.

    Returns:
        Expanded scenario dict.

    Raises:
        ValueError: If a setting is still TBD and default_for_tbd is False, or
            a requested variant does not exist.
    """
    raw = load_config(path)
    if variants is not None:
        names = [exp["name"] for exp in raw.get("experiments", [])]
        unknown = sorted(set(variants) - set(names))
        if unknown:
            raise ValueError(f"{path} has no variant {unknown}. Available: {names}")
        raw["experiments"] = [e for e in raw["experiments"] if e["name"] in variants]
    undecided = find_tbd(raw)
    if undecided and not default_for_tbd:
        raise ValueError(
            f"{path} has undecided settings (TBD): {', '.join(undecided)}. "
            "Fill them in after the decision required by the protocol."
        )
    if undecided:
        logger.info("Using default.yaml for undecided settings: %s", ", ".join(undecided))
        raw = _drop_tbd(raw)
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
            "eval_split": raw.get("eval_split"),
            "folds": [merged["data"]["fold"]],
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
        "eval_split": raw.get("eval_split"),
        "folds": raw.get("folds", [base_config["data"]["fold"]]),
        "seeds": raw.get("seeds", [42]),
        "base": base_config,
        "experiments": experiments,
    }
