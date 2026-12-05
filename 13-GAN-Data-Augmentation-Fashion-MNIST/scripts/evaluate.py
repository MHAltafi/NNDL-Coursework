import argparse

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.config import device_name, load_config, resolve_path
from src.data import make_classifier_splits, make_loader, split_training_data
from src.models import LeNet5


def predictions(model, loader, device):
    model.eval()
    targets = []
    outputs = []
    with torch.no_grad():
        for inputs, labels in loader:
            outputs.extend(model(inputs.to(device)).argmax(1).cpu().numpy())
            targets.extend(labels.numpy())
    return np.asarray(targets), np.asarray(outputs)


def main(config_path: str):
    config = load_config(config_path)
    device = device_name(config)
    _, classifier_set = split_training_data(config)
    _, test_set = make_classifier_splits(classifier_set, config)
    test_loader = make_loader(test_set, config, shuffle=False)
    results = {}
    for name in ("baseline", "augmented"):
        model = LeNet5(config["data"]["num_classes"]).to(device)
        checkpoint = torch.load(resolve_path(config["classifier"][f"{name}_checkpoint"], config_path),
                                map_location=device)
        model.load_state_dict(checkpoint["model"])
        targets, outputs = predictions(model, test_loader, device)
        results[name] = {
            "accuracy": accuracy_score(targets, outputs),
            "f1_macro": f1_score(targets, outputs, average="macro"),
        }
    for name, metrics in results.items():
        print(f"{name}: accuracy={metrics['accuracy']:.4f}, f1_macro={metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved Fashion-MNIST classifiers.")
    parser.add_argument("--config", default="configs/config.yaml")
    main(parser.parse_args().config)
