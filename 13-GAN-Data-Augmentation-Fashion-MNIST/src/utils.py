import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    ensure_parent(path)
    torch.save(payload, path)


def weights_init(module: torch.nn.Module) -> None:
    name = module.__class__.__name__
    if "Conv" in name or "Linear" in name:
        weight = getattr(module, "weight_orig", getattr(module, "weight", None))
        if weight is not None:
            torch.nn.init.normal_(weight.data, 0.0, 0.02)
    elif "BatchNorm" in name:
        torch.nn.init.normal_(module.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(module.bias.data, 0)


def save_figure(figure: Any, path: Path) -> None:
    ensure_parent(path)
    figure.savefig(path, bbox_inches="tight")
