from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml


def real_navigation_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if parent.name == "real_navigation":
            return parent
    return current.parents[3]


def _expand_config_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_config_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_config_value(item) for item in value]
    if isinstance(value, str):
        root = real_navigation_root()
        expanded = value.replace("${REAL_NAVIGATION_ROOT}", str(root))
        expanded = expanded.replace("${DEPLOYMENT_ROOT}", str(root / "deployment"))
        expanded = os.path.expandvars(os.path.expanduser(expanded))
        return expanded
    return value


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Config root must be a mapping: {path}")
    return _expand_config_value(data)


def ensure_dir(path: str | Path) -> Path:
    output = Path(path).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def dump_json(path: str | Path, data: dict[str, Any]) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
