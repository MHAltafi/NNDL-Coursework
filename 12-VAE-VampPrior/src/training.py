from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from .utils import AverageMeter, save_checkpoint


def run_epoch(model, loader, device, optimizer=None) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    loss_meter = AverageMeter()
    bce_meter = AverageMeter()
    kld_meter = AverageMeter()
    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for inputs, _ in tqdm(loader, unit="batch", leave=False):
            inputs = inputs.to(device)
            if is_training:
                optimizer.zero_grad()
            recon_x, mu, logvar, z = model(inputs)
            loss, bce, kld = model.loss_function(recon_x, inputs, mu, logvar, z)
            if is_training:
                loss.backward()
                optimizer.step()
            count = inputs.size(0)
            loss_meter.update(loss.item(), count)
            bce_meter.update(bce.item(), count)
            kld_meter.update(kld.item(), count)
    return {"loss": loss_meter.avg, "bce": bce_meter.avg, "kld": kld_meter.avg}


def train_model(
    model,
    train_loader,
    valid_loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    model_config: dict[str, Any],
    checkpoint_path: str | Path,
) -> pd.DataFrame:
    history: list[dict[str, float | int]] = []
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        valid_metrics = run_epoch(model, valid_loader, device)
        row: dict[str, float | int] = {"epoch": epoch}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"valid_{key}": value for key, value in valid_metrics.items()})
        history.append(row)
        if valid_metrics["loss"] < best_loss:
            best_loss = valid_metrics["loss"]
            save_checkpoint(model, optimizer, epoch, best_loss, model_config, checkpoint_path)
        print(f"Epoch {epoch}/{epochs} | valid loss: {valid_metrics['loss']:.4f}")
    return pd.DataFrame(history)
