import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config):
    requested = config["project"].get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def calculate_metrics(y_true, y_pred):
    true_values = np.asarray(y_true)
    pred_values = np.asarray(y_pred)
    errors = true_values - pred_values
    mse = np.mean(errors ** 2)
    denominator = np.sum((true_values - np.mean(true_values)) ** 2)
    r2 = 1.0 - np.sum(errors ** 2) / denominator if denominator else 0.0
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(mse)),
        "MAPE": float(np.mean(np.abs(errors / (true_values + 1e-9))) * 100),
        "R2": float(r2),
    }


def save_json(payload, path):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
