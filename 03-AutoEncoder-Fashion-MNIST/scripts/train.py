import torch
from torch import nn, optim

from src.config import load_config
from src.data import make_loaders
from src.model import AutoEncoder
from src.training import save_checkpoint, train_one_epoch, validate
from src.utils import set_seed


def main():
    config = load_config()
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, _, _ = make_loaders(
        config["data"]["train_csv"], config["data"]["test_csv"],
        config["training"]["batch_size"],
    )
    model = AutoEncoder(**{k: config["model"][k] for k in (
        "input_features", "first_layer_dim", "second_layer_dim", "latent_dim"
    )}).to(device)
    loss_fn = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"])
    best_loss = float("inf")

    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, epoch)
        test_loss = validate(model, test_loader, loss_fn, device)
        print(f"Epoch {epoch}: train={train_loss:.6f}, test={test_loss:.6f}")
        if test_loss < best_loss:
            best_loss = test_loss
            save_checkpoint(model, config["training"]["checkpoint"])
            print("Saved best model.")


if __name__ == "__main__":
    main()
