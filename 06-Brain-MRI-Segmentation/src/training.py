from pathlib import Path

import torch
from tqdm import tqdm

from .utils import AverageMeter, dice_per_class, mean_foreground_dice


def train_one_epoch(model, loader, loss_fn, optimizer, device, num_classes=4, epoch=0):
    model.train()
    losses = AverageMeter()
    dices = AverageMeter()
    class_meters = [AverageMeter() for _ in range(num_classes - 1)]

    for images, masks in tqdm(loader, desc=f"Epoch {epoch}", unit="batch"):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()
        losses.update(loss.item(), images.size(0))
        dices.update(mean_foreground_dice(outputs, masks, num_classes), images.size(0))

        for meter, score in zip(class_meters, dice_per_class(outputs, masks, num_classes)):
            meter.update(score, images.size(0))

    return losses.avg, dices.avg, tuple(meter.avg for meter in class_meters)


@torch.no_grad()
def validate(model, loader, loss_fn, device, num_classes=4):
    model.eval()
    losses = AverageMeter()
    dices = AverageMeter()
    class_meters = [AverageMeter() for _ in range(num_classes - 1)]

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        losses.update(loss.item(), images.size(0))
        dices.update(mean_foreground_dice(outputs, masks, num_classes), images.size(0))

        for meter, score in zip(class_meters, dice_per_class(outputs, masks, num_classes)):
            meter.update(score, images.size(0))

    return losses.avg, dices.avg, tuple(meter.avg for meter in class_meters)


def save_checkpoint(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)