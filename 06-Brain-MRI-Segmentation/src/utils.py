import random
from typing import Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.val = float(value)
        self.sum += self.val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def dice_per_class(logits: torch.Tensor, target: torch.Tensor, num_classes: int = 4) -> list[float]:
    prediction = logits.argmax(dim=1)
    scores = []
    for class_id in range(1, num_classes):
        predicted = prediction == class_id
        truth = target == class_id
        denominator = predicted.sum().item() + truth.sum().item()
        scores.append(2.0 * (predicted & truth).sum().item() / denominator if denominator else 0.0)
    return scores


def mean_foreground_dice(logits: torch.Tensor, target: torch.Tensor, num_classes: int = 4) -> float:
    scores = dice_per_class(logits, target, num_classes)
    return float(np.mean(scores)) if scores else 0.0


def compute_metrics(model: torch.nn.Module, loader: Iterable, device: torch.device, num_classes: int = 4) -> dict:
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64, device=device)
    with torch.no_grad():
        for images, masks in loader:
            prediction = model(images.to(device)).argmax(dim=1).flatten()
            truth = masks.to(device).flatten()
            indices = truth * num_classes + prediction
            confusion += torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)
    true_positive = confusion.diag()
    false_positive = confusion.sum(0) - true_positive
    false_negative = confusion.sum(1) - true_positive
    eps = 1e-8
    dice = 2 * true_positive / (2 * true_positive + false_positive + false_negative + eps)
    jaccard = true_positive / (true_positive + false_positive + false_negative + eps)
    precision = true_positive / (true_positive + false_positive + eps)
    recall = true_positive / (true_positive + false_negative + eps)
    return {"dice_per_class": dice.cpu().tolist(), "jaccard_per_class": jaccard.cpu().tolist(),
            "precision_per_class": precision.cpu().tolist(), "recall_per_class": recall.cpu().tolist(),
            "dice_mean": dice.mean().item(), "jaccard_mean": jaccard.mean().item(),
            "precision_mean": precision.mean().item(), "recall_mean": recall.mean().item()}
