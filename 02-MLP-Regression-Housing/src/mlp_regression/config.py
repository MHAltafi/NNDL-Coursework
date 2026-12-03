from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import yaml


@dataclass
class ExperimentConfig:
    seed: int
    device: str
    batch_size: int
    epochs: int
    learning_rate: float
    raw: Dict


def load_config(path: str) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        values = yaml.safe_load(file)
    return ExperimentConfig(
        seed=values["seed"],
        device=values["device"],
        batch_size=values["batch_size"],
        epochs=values["epochs"],
        learning_rate=values["learning_rate"],
        raw=values,
    )

