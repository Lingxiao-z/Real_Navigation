from __future__ import annotations

import os
import sys
from pathlib import Path


def real_navigation_root(start: str | Path | None = None) -> Path:
    current = Path(start).resolve() if start is not None else Path(__file__).resolve()
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        if parent.name == "real_navigation" and (parent / "deployment").is_dir():
            return parent
    raise RuntimeError(f"Cannot locate real_navigation root from: {current}")


def configure_import_paths(root: str | Path | None = None) -> Path:
    package_root = real_navigation_root(root)
    local_paths = [
        package_root / "deployment" / "src",
        package_root / "train",
        package_root / "diffusion_policy",
        package_root / "third_party" / "unified-depth-processor",
    ]
    for path in reversed(local_paths):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ.setdefault("REAL_NAVIGATION_ROOT", str(package_root))
    os.environ.setdefault("DEPLOYMENT_ROOT", str(package_root / "deployment"))
    return package_root
