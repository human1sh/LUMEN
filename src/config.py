from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve relative paths against PROJECT_ROOT."""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve all path entries relative to PROJECT_ROOT
    resolved_paths = {}
    for k, v in cfg.get("paths", {}).items():
        p = Path(v)
        resolved_paths[k] = str(p if p.is_absolute() else (PROJECT_ROOT / p))
    cfg["paths"] = resolved_paths
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg
