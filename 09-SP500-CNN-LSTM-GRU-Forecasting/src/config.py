from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]


def load_config(path=None):
    config_path = Path(path) if path else ROOT_DIR / "configs" / "config.yaml"
    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["root_dir"] = ROOT_DIR
    return config


def resolve_path(config, value):
    path = Path(value)
    if path.is_absolute():
        return path
    return config["root_dir"] / path
