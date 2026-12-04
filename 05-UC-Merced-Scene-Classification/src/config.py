from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    data: Path
    models: Path
    reports: Path


@dataclass(frozen=True)
class DataConfig:
    image_size: int
    train_fraction: float
    train_batch_size: int
    eval_batch_size: int
    num_workers: int


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    data: DataConfig
    model: ModelConfig
    runtime: RuntimeConfig


def _path(value: str) -> Path:
    return ROOT / value


def _load_config(values: dict[str, Any]) -> Config:
    return Config(
        paths=PathsConfig(
            data=_path(values["paths"]["data"]),
            models=_path(values["paths"]["models"]),
            reports=_path(values["paths"]["reports"]),
        ),
        data=DataConfig(**values["data"]),
        model=ModelConfig(**values["model"]),
        runtime=RuntimeConfig(**values["runtime"]),
    )


with CONFIG_FILE.open(encoding="utf-8") as file:
    CONFIG = _load_config(yaml.safe_load(file))


def ensure_output_dirs(config: Config = CONFIG) -> None:
    config.paths.models.mkdir(parents=True, exist_ok=True)
    config.paths.reports.mkdir(parents=True, exist_ok=True)
