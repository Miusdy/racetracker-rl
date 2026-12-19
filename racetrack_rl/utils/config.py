"""YAML configuration loading, default merging and schema validation."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = ("seed", "reward", "env", "agent")


class ConfigError(ValueError):
    """Raised when a configuration file violates the project schema."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def validate_config(cfg: dict[str, Any], required: tuple[str, ...] = REQUIRED_SECTIONS) -> None:
    if not isinstance(cfg, dict):
        raise ConfigError("configuration root must be a mapping")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ConfigError(f"configuration missing required sections: {missing}")
    seed = cfg.get("seed")
    if not isinstance(seed, int) or seed < 0:
        raise ConfigError("seed must be a non-negative integer")
    for section in ("reward", "env", "agent"):
        if not isinstance(cfg[section], dict):
            raise ConfigError(f"section {section!r} must be a mapping")


def load_config(
    path: str | Path,
    defaults: dict[str, Any] | None = None,
    required: tuple[str, ...] = REQUIRED_SECTIONS,
) -> dict[str, Any]:
    """Load YAML config, merge over ``defaults`` and validate required sections."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be a mapping")
    cfg = deep_merge(defaults, raw) if defaults else raw
    validate_config(cfg, required=required)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
