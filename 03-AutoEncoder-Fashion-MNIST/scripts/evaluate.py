"""Evaluate a saved checkpoint."""
import torch
from torch import nn

from src.config import load_config
from src.data import make_loaders
from src.model import AutoEncoder
from src.training import validate


def main():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _, _ = make_loaders(
        config["data"]["train_csv"], config["data"]["test_csv"],
        config["training"]["batch_size"],
    )
    model = AutoEncoder(**{k: config["model"][k] for k in (
        "input_features", "first_layer_dim", "second_layer_dim", "latent_dim"
    )}).to(device)
    model.load_state_dict(torch.load(config["training"]["checkpoint"], map_location=device))
    print(f"test_mse={validate(model, test_loader, nn.MSELoss(), device):.6f}")


if __name__ == "__main__":
    main()
