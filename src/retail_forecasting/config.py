from __future__ import annotations
import os
from pathlib import Path
from typing import Any
import yaml

def project_root() -> Path:
    return Path(__file__).resolve().parents[2]

def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else project_root() / "configs" / "project.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_project_root"] = str(project_root())
    return cfg

def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    root = Path(cfg["_project_root"])
    value = Path(cfg["paths"][key])
    return value if value.is_absolute() else root / value

def mlflow_tracking_uri(cfg: dict[str, Any]) -> str:
    return os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
