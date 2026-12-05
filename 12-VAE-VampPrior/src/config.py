from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return resolve_paths(config, PROJECT_ROOT)


def resolve_paths(config: dict[str, Any], root: Path) -> dict[str, Any]:
    paths = config["paths"]
    for key, value in paths.items():
        path = Path(value)
        paths[key] = str(path if path.is_absolute() else root / path)
    return config
