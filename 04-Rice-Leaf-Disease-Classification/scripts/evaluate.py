import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.config import load_config
from src.data import build_loaders
from src.model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="models/inc_vggn_best.pt")
    args = parser.parse_args()
    config = load_config(args.config)
    loaders, _ = build_loaders(config)
    model = build_model(config["training"]["model"], config["project"]["num_classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(args.checkpoint), map_location=device)
    model.load_state_dict(payload.get("state_dict", payload))
    model.to(device).eval()
    truth, predictions = [], []
    with torch.no_grad():
        for images, labels in loaders["test"]:
            predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
            truth.extend(labels.tolist())
    names = config["project"]["class_names"]
    print(classification_report(truth, predictions, target_names=names, zero_division=0))
    print(confusion_matrix(truth, predictions))


if __name__ == "__main__":
    main()
