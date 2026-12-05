from pathlib import Path

import torch
from tqdm import tqdm

from src.utils import pgd_attack, save_checkpoint


def _accuracy(outputs, targets):
    return (outputs.argmax(dim=1) == targets).float().mean().item()


def train_epoch(model, loader, loss_fn, optimizer, device, epoch, adversarial=False, attack_config=None):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    for inputs, targets in tqdm(loader, desc=f"Epoch {epoch}", unit="batch"):
        inputs, targets = inputs.to(device), targets.to(device)
        if adversarial:
            model.eval()
            adv_inputs = pgd_attack(
                model,
                inputs,
                targets,
                attack_config["epsilon"],
                attack_config["alpha"],
                attack_config["steps"],
            )
            model.train()
            inputs = torch.cat([inputs, adv_inputs], dim=0)
            targets = torch.cat([targets, targets], dim=0)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * targets.size(0)
        total_correct += (outputs.argmax(dim=1) == targets).sum().item()
        total_items += targets.size(0)
    return total_loss / total_items, total_correct / total_items


def validate(model, loader, loss_fn, device, attack_config=None):
    model.eval()
    clean_loss = 0.0
    clean_correct = 0
    adv_loss = 0.0
    adv_correct = 0
    total_items = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.no_grad():
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
        clean_loss += loss.item() * targets.size(0)
        clean_correct += (outputs.argmax(dim=1) == targets).sum().item()
        if attack_config is not None:
            adv_inputs = pgd_attack(
                model,
                inputs,
                targets,
                attack_config["epsilon"],
                attack_config["alpha"],
                attack_config["steps"],
            )
            with torch.no_grad():
                adv_outputs = model(adv_inputs)
                adv_batch_loss = loss_fn(adv_outputs, targets)
            adv_loss += adv_batch_loss.item() * targets.size(0)
            adv_correct += (adv_outputs.argmax(dim=1) == targets).sum().item()
        total_items += targets.size(0)
    result = {
        "clean_loss": clean_loss / total_items,
        "clean_accuracy": clean_correct / total_items,
    }
    if attack_config is not None:
        result["adversarial_loss"] = adv_loss / total_items
        result["adversarial_accuracy"] = adv_correct / total_items
    return result


def fit(model, train_loader, test_loader, config, device, model_name, adversarial=False):
    train_config = config["training"]
    attack_config = None
    if adversarial:
        attack_config = {
            "epsilon": config["attacks"]["adversarial_epsilon"],
            "alpha": config["attacks"]["adversarial_alpha"],
            "steps": config["attacks"]["adversarial_steps"],
        }
    epochs = train_config["adversarial_epochs"] if adversarial else train_config["standard_epochs"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"],
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    best_metric = float("inf")
    checkpoint_name = config["models"][model_name][
        "adversarial_checkpoint" if adversarial else "standard_checkpoint"
    ]
    checkpoint_path = Path(config["paths"]["models_dir"]) / checkpoint_name
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(__file__).resolve().parents[1] / checkpoint_path
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
            device,
            epoch,
            adversarial,
            attack_config,
        )
        validation = validate(model, test_loader, loss_fn, device, attack_config)
        metrics = {
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            **validation,
        }
        history.append(metrics)
        selection_metric = validation.get("adversarial_loss", validation["clean_loss"])
        if selection_metric < best_metric:
            best_metric = selection_metric
            save_checkpoint(model, checkpoint_path, config, model_name, epoch, metrics)
    return history
