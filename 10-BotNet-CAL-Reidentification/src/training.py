from pathlib import Path

import torch
from tqdm import tqdm

from .utils import save_checkpoint


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    loss_sum = 0.0
    correct = 0
    seen = 0
    for inputs, targets in tqdm(loader, unit="batch"):
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()
        batch_size = targets.size(0)
        seen += batch_size
        loss_sum += loss.item() * batch_size
        correct += (logits.detach().argmax(dim=1) == targets).sum().item()
    return {"loss": loss_sum / seen, "accuracy": correct / seen}


@torch.no_grad()
def validate(model, loader, loss_fn, device, factual=False):
    model.eval()
    loss_sum = 0.0
    correct = 0
    seen = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        output = model(inputs, factual_only=True)[0] if factual else model(inputs)
        batch_size = targets.size(0)
        seen += batch_size
        loss_sum += loss_fn(output, targets).item() * batch_size
        correct += (output.argmax(dim=1) == targets).sum().item()
    return {"loss": loss_sum / seen, "accuracy": correct / seen}


def train_cal_one_epoch(model, loader, loss_fn, optimizer, device, lambda_cal):
    model.train()
    sums = {"factual_ce": 0.0, "effect_ce": 0.0, "total_loss": 0.0}
    correct = 0
    seen = 0
    for inputs, targets in tqdm(loader, unit="batch"):
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        factual, counterfactual, _ = model(inputs, return_cal=True)
        factual_loss = loss_fn(factual, targets)
        effect_loss = loss_fn(factual - counterfactual, targets)
        total_loss = factual_loss + lambda_cal * effect_loss
        total_loss.backward()
        optimizer.step()
        batch_size = targets.size(0)
        seen += batch_size
        sums["factual_ce"] += factual_loss.item() * batch_size
        sums["effect_ce"] += effect_loss.item() * batch_size
        sums["total_loss"] += total_loss.item() * batch_size
        correct += (factual.detach().argmax(dim=1) == targets).sum().item()
    return {key: value / seen for key, value in sums.items()} | {"accuracy": correct / seen}


def fit(config, model, train_loader, valid_loader, class_to_idx, device, use_cal=False):
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    best_loss = float("inf")
    checkpoint = Path(config["paths"]["models_dir"]) / config["training"]["checkpoint_name"]
    history = []
    for epoch in range(1, config["training"]["epochs"] + 1):
        if use_cal:
            train_metrics = train_cal_one_epoch(
                model, train_loader, loss_fn, optimizer, device, config["training"]["cal_lambda"]
            )
        else:
            train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        valid_metrics = validate(model, valid_loader, loss_fn, device, factual=use_cal)
        record = {
            "epoch": epoch,
            **train_metrics,
            "valid_loss": valid_metrics["loss"],
            "valid_accuracy": valid_metrics["accuracy"],
        }
        history.append(record)
        if valid_metrics["loss"] < best_loss:
            save_checkpoint(model, checkpoint, config, class_to_idx)
            best_loss = valid_metrics["loss"]
        print(record)
    return history
