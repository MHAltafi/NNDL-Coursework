import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import create_loaders
from src.models import build_model
from src.training import validate
from src.utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--cal", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    _, valid_loader, class_to_idx = create_loaders(config)
    checkpoint_name = args.checkpoint or (
        config["evaluation"]["cal_checkpoint_name"] if args.cal else config["evaluation"]["checkpoint_name"]
    )
    checkpoint_path = Path(config["paths"]["models_dir"]) / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_config = checkpoint.get("config", config)
    device = get_device(saved_config)
    model = build_model(saved_config, len(class_to_idx)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = validate(model, valid_loader, torch.nn.CrossEntropyLoss(), device, factual=args.cal)
    print(metrics)
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for inputs, labels in valid_loader:
            inputs = inputs.to(device)
            logits = model(inputs, factual_only=True)[0] if args.cal else model(inputs)
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
            targets.extend(labels.numpy())
    labels = np.arange(len(class_to_idx))
    print(classification_report(targets, predictions, labels=labels, zero_division=0))
    report_dir = Path(config["paths"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        report_dir / "confusion_matrix.csv",
        confusion_matrix(targets, predictions, labels=labels),
        fmt="%d",
        delimiter=",",
    )


if __name__ == "__main__":
    main()

