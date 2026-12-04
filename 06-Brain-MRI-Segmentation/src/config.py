from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_paths(config: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(config)
    result["paths"] = dict(result["paths"])
    for key in ("data_dir", "model_dir", "report_dir"):
        result["paths"][key] = PROJECT_ROOT / result["paths"][key]
    return result
