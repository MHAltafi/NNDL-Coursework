import argparse

import numpy as np
import pandas as pd
import torch

from src.config import load_config, resolve_path
from src.data import prepare_datasets
from src.models import build_model
from src.training import load_checkpoint
from src.utils import calculate_metrics, get_device, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", "baseline_mlp", "cnn_lstm", "cnn_gru", "cnn_only"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(config)
    loaders, _, _ = prepare_datasets(config)
    names = list(config["models"]["checkpoints"]) if args.model == "all" else [args.model]
    rows = []
    for name in names:
        model = build_model(name, config).to(device)
        checkpoint_path = resolve_path(config, config["models"]["checkpoints"][name])
        model, _ = load_checkpoint(model, checkpoint_path, device)
        model.eval()
        predictions = []
        targets = []
        with torch.no_grad():
            for inputs, labels in loaders["test"]:
                predictions.append(model(inputs.to(device)).cpu().numpy())
                targets.append(labels.numpy())
        metrics = calculate_metrics(np.concatenate(targets), np.concatenate(predictions))
        metrics["Model"] = name
        rows.append(metrics)
    report = pd.DataFrame(rows)
    output_path = resolve_path(config, config["paths"]["reports_dir"]) / "test_metrics.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    save_json(report.to_dict(orient="records"), output_path.with_suffix(".json"))
    print(report)


if __name__ == "__main__":
    main()
