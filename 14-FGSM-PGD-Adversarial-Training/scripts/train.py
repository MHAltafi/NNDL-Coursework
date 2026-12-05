import argparse

import torch

from src.config import get_device, load_config, resolve_path
from src.data import build_dataloaders
from src.models import build_model
from src.training import fit
from src.utils import set_seed


def main():
    parser = argparse.ArgumentParser(description="Train CIFAR-10 models.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", choices=["simple_cnn", "resnet18", "all"], default="all")
    parser.add_argument("--mode", choices=["standard", "adversarial", "both"], default="both")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    device = get_device(config)
    train_loader, test_loader = build_dataloaders(config)
    model_names = ["simple_cnn", "resnet18"] if args.model == "all" else [args.model]
    modes = ["standard", "adversarial"] if args.mode == "both" else [args.mode]
    for model_name in model_names:
        if not config["models"][model_name]["enabled"]:
            continue
        for mode in modes:
            model = build_model(
                model_name,
                config["data"]["num_classes"],
                config["models"][model_name]["pretrained"],
            ).to(device)
            print(f"Training {model_name} with {mode} mode on {device}")
            fit(
                model,
                train_loader,
                test_loader,
                config,
                device,
                model_name,
                adversarial=mode == "adversarial",
            )


if __name__ == "__main__":
    main()
