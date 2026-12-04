from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import resolve_path
from .utils import calculate_metrics


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = []
    predictions = []
    targets = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, labels in tqdm(loader, leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
            predictions.append(outputs.detach().cpu().numpy())
            targets.append(labels.detach().cpu().numpy())
    return float(np.mean(losses)), calculate_metrics(np.concatenate(targets), np.concatenate(predictions))


def train_model(model, loaders, config, checkpoint_path, device):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    loss_fn = torch.nn.MSELoss()
    best_loss = float("inf")
    history = []
    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss, train_metrics = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
        validation_loss, validation_metrics = run_epoch(model, loaders["validation"], loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss, "train_metrics": train_metrics, "validation_metrics": validation_metrics})
        if validation_loss < best_loss:
            best_loss = validation_loss
            save_checkpoint(model, checkpoint_path, config, epoch, best_loss)
        print(f"Epoch {epoch}: train_loss={train_loss:.6f} validation_loss={validation_loss:.6f}")
    return history


def save_checkpoint(model, path, config, epoch, validation_loss):
    checkpoint = Path(path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config, "epoch": epoch, "validation_loss": validation_loss}, checkpoint)


def load_checkpoint(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    return model, checkpoint
