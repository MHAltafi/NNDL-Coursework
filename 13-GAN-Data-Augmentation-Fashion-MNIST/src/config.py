from pathlib import Path
from typing import Any

import yaml


def load_config(path: str = "configs/config.yaml") -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def project_root(config_path: str = "configs/config.yaml") -> Path:
    return Path(config_path).resolve().parent.parent


def resolve_path(path: str, config_path: str = "configs/config.yaml") -> Path:
    value = Path(path)
    if value.is_absolute():
        return value
    return project_root(config_path) / value


def device_name(config: dict[str, Any]) -> str:
    requested = config["project"].get("device", "auto")
    if requested != "auto":
        return requested
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
