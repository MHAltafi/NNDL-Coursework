from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]


def load_config(path=None):
    config_path = Path(path) if path else ROOT_DIR / "configs" / "config.yaml"
    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    for section in ("data", "outputs"):
        for key, value in config.get(section, {}).items():
            if key in {"train", "validation", "test", "model_dir", "report_dir", "figure_dir", "checkpoint"}:
                path_value = Path(value)
                if not path_value.is_absolute():
                    config[section][key] = str(ROOT_DIR / path_value)
    return config
