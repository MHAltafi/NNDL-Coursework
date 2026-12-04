from pathlib import Path

import torch
from tqdm import tqdm

from src.utils import AverageMeter


def train_one_epoch(model, loader, optimizer, epoch, device):
    model.train()
    meter = AverageMeter()
    for images, targets in tqdm(loader, desc=f"Epoch {epoch}"):
        valid = [target["boxes"].numel() > 0 for target in targets]
        if not any(valid):
            continue
        images = [image.to(device) for image, keep in zip(images, valid) if keep]
        targets = [
            {key: value.to(device) for key, value in target.items()}
            for target, keep in zip(targets, valid)
            if keep
        ]
        optimizer.zero_grad(set_to_none=True)
        losses = model(images, targets)
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise FloatingPointError({key: value.item() for key, value in losses.items()})
        loss.backward()
        optimizer.step()
        meter.update(loss.item(), len(images))
    return meter.avg


@torch.no_grad()
def validation_loss(model, loader, device):
    model.eval()
    model.training = True
    model.rpn.training = True
    model.roi_heads.training = True
    meter = AverageMeter()
    try:
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            losses = model(images, targets)
            meter.update(sum(losses.values()).item(), len(images))
    finally:
        model.eval()
    return meter.avg


def save_checkpoint(model, optimizer, epoch, score, path: str | Path):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "score": score,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        output_path,
    )
