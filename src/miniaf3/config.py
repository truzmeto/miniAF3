"""YAML loading with dot-access dictionaries and basic validation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import yaml


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_namespace(v) for v in value]
    return value


def load_config(path: str | Path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    required = ("data", "model", "training", "loss")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Missing config sections: {missing}")
    return _namespace(raw), raw

