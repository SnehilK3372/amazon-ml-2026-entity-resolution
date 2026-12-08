"""YAML configs. A config may name a `base` config (same folder) whose values it overrides."""
from __future__ import annotations

from pathlib import Path

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: str | Path, data_dir: str | None = None) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        cfg = _merge(load(path.parent / cfg.pop("base")), cfg)
    cfg["name"] = path.stem
    cfg["config_path"] = str(path)
    if data_dir:
        cfg["data_dir"] = data_dir
    return cfg
