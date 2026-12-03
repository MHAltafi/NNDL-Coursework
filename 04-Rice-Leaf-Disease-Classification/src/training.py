from pathlib import Path
from typing import Dict

import torch
from tqdm import tqdm


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_model(model, loaders: Dict, config: Dict):
    device_name = config["training"].get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else "cpu" if device_name == "auto" else device_name)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]), weight_decay=float(config["training"].get("weight_decay", 0)))
    loss_fn = torch.nn.CrossEntropyLoss()
    output = Path(config["artifacts"]["model_dir"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"{config['training']['model']}_best.pt"
    best_loss = float("inf")
    history = []
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        train_loss, train_acc = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, loaders["validation"], loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss, "train_accuracy": train_acc, "validation_accuracy": val_acc})
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({"model_name": config["training"]["model"], "state_dict": model.state_dict(), "class_names": config["project"]["class_names"], "epoch": epoch, "validation_loss": val_loss}, checkpoint)
    return history, checkpoint
