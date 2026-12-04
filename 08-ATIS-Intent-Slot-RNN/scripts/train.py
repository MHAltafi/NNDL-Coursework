import argparse

import torch

from src.config import load_config
from src.data import build_dataloaders
from src.models import IntentBiRNN, SlotBiRNN, JointBiLSTM
from src.training import run_epoch, save_checkpoint
from src.utils import get_device, set_seed


def build_model(config, dataset):
    model_config = config["model"]
    model_type = model_config["type"]
    embedding_dim = model_config["embedding_dim"]
    hidden_dim = model_config["hidden_dim"]
    dropout = model_config.get("dropout", 0.0)
    if model_type == "intent_birnn":
        return IntentBiRNN(len(dataset.vocab), len(dataset.intent_encoder.classes_), embedding_dim, hidden_dim, dropout)
    if model_type == "slot_birnn":
        return SlotBiRNN(len(dataset.vocab), len(dataset.slot_encoder.classes_), embedding_dim, hidden_dim, dropout)
    if model_type == "joint_encoder_decoder":
        raise ValueError("joint_encoder_decoder requires BOS/EOS label preparation")
    return JointBiLSTM(len(dataset.vocab), len(dataset.slot_encoder.classes_), len(dataset.intent_encoder.classes_), embedding_dim, hidden_dim, dropout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    loaders, dataset = build_dataloaders(config)
    device = get_device(config)
    model_type = config["model"]["type"]
    model = build_model(config, dataset).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"], weight_decay=config["training"].get("weight_decay", 0.0))
    best_loss = float("inf")
    for epoch in range(1, config["training"]["epochs"] + 1):
        train_metrics = run_epoch(model, loaders["train"], optimizer, device, model_type, len(dataset.slot_encoder.classes_), len(dataset.intent_encoder.classes_), config["training"].get("gradient_clip"), True)
        validation_metrics = run_epoch(model, loaders["validation"], optimizer, device, model_type, len(dataset.slot_encoder.classes_), len(dataset.intent_encoder.classes_), None, False)
        print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f} validation_loss={validation_metrics['loss']:.4f}")
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            save_checkpoint(model, optimizer, epoch, validation_metrics, dataset, config, config["outputs"]["checkpoint"])
            print(f"Saved checkpoint to {config['outputs']['checkpoint']}")


if __name__ == "__main__":
    main()
