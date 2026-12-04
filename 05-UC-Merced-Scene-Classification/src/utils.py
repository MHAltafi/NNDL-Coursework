from pathlib import Path
from typing import Iterable

import numpy as np
import torch

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.sum, self.count = 0.0, 0
    @property
    def average(self): return self.sum / max(self.count, 1)
    def update(self, value: float, n: int = 1): self.sum += value * n; self.count += n

def trainable_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

def save_checkpoint(model: torch.nn.Module, path: Path, **metadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "metadata": metadata}, path)

def load_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint.state_dict()
    model.load_state_dict(state)
    return model.to(device)

def accuracy(predictions: Iterable, labels: Iterable) -> float:
    predictions, labels = np.asarray(list(predictions)), np.asarray(list(labels))
    return float((predictions == labels).mean())
