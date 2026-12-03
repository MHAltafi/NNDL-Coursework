import argparse
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data import build_loaders
from src.model import build_model
from src.training import train_model
from src.utils import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(int(config["project"]["seed"]))
    loaders, class_to_idx = build_loaders(config)
    expected = {name: i for i, name in enumerate(config["project"]["class_names"])}
    if class_to_idx != expected:
        raise ValueError(f"Dataset classes do not match configured classes: {class_to_idx}")
    model = build_model(config["training"]["model"], config["project"]["num_classes"])
    history, checkpoint = train_model(model, loaders, config)
    report_dir = Path(config["artifacts"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(report_dir / f"{config['training']['model']}_history.csv", index=False)
    print(f"Saved best checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
