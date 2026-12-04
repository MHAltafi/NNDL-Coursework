import argparse

import torch

from scripts.train import build_model
from src.config import load_config
from src.data import build_dataloaders
from src.evaluation import evaluate_joint
from src.utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    loaders, dataset = build_dataloaders(config)
    device = get_device(config)
    checkpoint = torch.load(args.checkpoint or config["outputs"]["checkpoint"], map_location=device)
    model = build_model(config, dataset).to(device)
    model.load_state_dict(checkpoint["model_state"])
    metrics = evaluate_joint(model, loaders["test"], dataset, device)
    print(f"Intent accuracy: {metrics['intent_accuracy']:.4f}")
    print(f"Slot F1: {metrics['slot_f1']:.4f}")


if __name__ == "__main__":
    main()
