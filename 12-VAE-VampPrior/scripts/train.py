import argparse
from pathlib import Path

import torch

from src.config import load_config
from src.data import get_mnist_loaders
from src.models import build_model
from src.training import train_model
from src.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a VAE model.")
    parser.add_argument("--model", choices=["simple_vae", "vamp_prior_vae"], default="simple_vae")
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--config", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    device = get_device(config["training"]["device"])
    data_config = config["data"]
    train_loader, valid_loader = get_mnist_loaders(
        config["paths"]["mnist_dir"],
        data_config["batch_size"],
        data_config["num_workers"],
        data_config["download"],
    )
    model_config = config["models"][args.model]
    architecture = dict(model_config["architecture"])
    if args.latent_dim is not None:
        architecture["latent_dim"] = args.latent_dim
    model = build_model(args.model, architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=model_config["optimizer"]["learning_rate"])
    epochs = args.epochs or config["training"]["epochs"]
    suffix = f"_latent_{architecture['latent_dim']}" if args.latent_dim else ""
    checkpoint = Path(config["paths"]["models_dir"]) / f"{args.model}{suffix}.pt"
    history = train_model(
        model,
        train_loader,
        valid_loader,
        device,
        optimizer,
        epochs,
        architecture,
        checkpoint,
    )
    report = Path(config["paths"]["reports_dir"]) / f"{args.model}{suffix}_history.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(report, index=False)
    print(f"Saved checkpoint to {checkpoint}")
    print(f"Saved history to {report}")


if __name__ == "__main__":
    main()
