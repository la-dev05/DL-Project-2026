"""Config loading: YAML files with `inherit:`, ${ENV} expansion and dotted CLI overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # repository root


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand(x):
    if isinstance(x, str):
        return os.path.expanduser(os.path.expandvars(x))
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return x


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "inherit" in cfg:
        base = load_config(path.parent / cfg.pop("inherit"))
        cfg = _merge(base, cfg)
    for o in overrides or []:  # e.g. train.epochs=2  aug.sim.enabled=false
        key, val = o.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    cfg = _expand(cfg)
    # relative paths are relative to the repository root
    for k in ("index", "runs"):
        v = cfg.get("paths", {}).get(k)
        if v and isinstance(v, str) and not os.path.isabs(v):
            cfg["paths"][k] = str((ROOT / v).resolve())
    return cfg


def class_names(cfg: dict) -> list[str]:
    return list(cfg["data"]["classes"])
