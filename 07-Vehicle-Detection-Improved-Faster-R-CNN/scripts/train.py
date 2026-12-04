import argparse
import sys
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_device, load_config, resolve_path
from src.data import LSVHDataset, build_splits
from src.model import build_model
from src.training import save_checkpoint, train_one_epoch, validation_loss
from src.utils import collate_fn, save_json, set_seed
from scripts.evaluate import evaluate_map


def parse_args():
    parser = argparse.ArgumentParser(description="Train the vehicle detector")
    parser.add_argument("--config", default="configs/config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(ROOT / args.config)
    set_seed(config["project"]["seed"])
    device = get_device(config)
    data_root = resolve_path(config, config["paths"]["data_root"])
    train_ids, validation_ids, test_ids = build_splits(data_root, config, config["project"]["seed"])
    train_dataset = LSVHDataset(data_root, train_ids)
    validation_dataset = LSVHDataset(data_root, validation_ids)
    test_dataset = LSVHDataset(data_root, test_ids)
    data_config = config["data"]
    train_loader = DataLoader(train_dataset, batch_size=data_config["train_batch_size"], shuffle=True, num_workers=data_config["num_workers"], collate_fn=collate_fn)
    validation_loader = DataLoader(validation_dataset, batch_size=data_config["evaluation_batch_size"], shuffle=False, num_workers=data_config["num_workers"], collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=data_config["evaluation_batch_size"], shuffle=False, num_workers=data_config["num_workers"], collate_fn=collate_fn)
    model = build_model(config).to(device)
    training_config = config["training"]
    optimizer = Adam(model.parameters(), lr=training_config["learning_rate"], weight_decay=training_config["weight_decay"])
    history = {"train_loss": [], "validation_loss": [], "train_map50": [], "validation_map50": []}
    best_score = -1.0
    best_path = resolve_path(config, config["paths"]["best_model"])
    for epoch in range(1, training_config["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, epoch, device)
        valid_loss = validation_loss(model, validation_loader, device)
        train_score = evaluate_map(model, train_loader, device, config)
        valid_score = evaluate_map(model, validation_loader, device, config)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(valid_loss)
        history["train_map50"].append(train_score)
        history["validation_map50"].append(valid_score)
        print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f} val_loss={valid_loss:.4f} train_AP50={train_score:.1%} val_AP50={valid_score:.1%}")
        if valid_score > best_score:
            best_score = valid_score
            save_checkpoint(model, optimizer, epoch, best_score, best_path)
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_score = evaluate_map(model, test_loader, device, config)
    history["test_map50"] = test_score
    report_path = resolve_path(config, config["paths"]["report_dir"]) / "training_history.json"
    save_json(history, report_path)
    print(f"Test AP50: {test_score:.1%}")
    print(f"Saved checkpoint: {best_path}")


if __name__ == "__main__":
    main()
