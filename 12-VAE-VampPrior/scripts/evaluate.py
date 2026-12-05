import argparse
from pathlib import Path

import torch

from src.config import load_config
from src.data import get_mnist_loaders
from src.models import build_model
from src.training import run_epoch
from src.utils import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved VAE checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(config["training"]["device"])
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = args.checkpoint.stem
    if model_name.startswith("simple_vae"):
        model_name = "simple_vae"
    elif model_name.startswith("vamp_prior_vae"):
        model_name = "vamp_prior_vae"
    model = build_model(model_name, checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, valid_loader = get_mnist_loaders(
        config["paths"]["mnist_dir"],
        config["data"]["batch_size"],
        config["data"]["num_workers"],
        config["data"]["download"],
    )
    print(run_epoch(model, valid_loader, device))


if __name__ == "__main__":
    main()
