from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2
import torchvision

from .config import CONFIG, Config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class RandomFixedRotation(v2.Transform):
    def __init__(self, angles):
        super().__init__()
        self.angles = angles

    def forward(self, img):
        angle = random.choice(self.angles)
        return torchvision.transforms.functional.rotate(img, angle)


def transforms(config: Config = CONFIG, augment: bool = True):
    ops = [v2.Resize((config.data.image_size, config.data.image_size))]
    if augment:
        ops.extend([v2.RandomHorizontalFlip(p=0.5), v2.RandomVerticalFlip(p=0.5), RandomFixedRotation([0, 90, 180])])
        ops.append(v2.RandomResizedCrop(size=config.data.image_size, scale=(0.8, 1.0), ratio=(1.0, 1.0)))
    ops.extend([
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return v2.Compose(ops)


def build_loaders(config: Config = CONFIG, augment: bool = True) -> Tuple[DataLoader, DataLoader, list[str]]:
    seed_everything(config.runtime.seed)
    base = ImageFolder(config.paths.data)
    n_train = int(config.data.train_fraction * len(base))
    generator = torch.Generator().manual_seed(config.runtime.seed)
    train_indices, valid_indices = random_split(range(len(base)), [n_train, len(base) - n_train], generator=generator)
    train_data = ImageFolder(config.paths.data, transform=transforms(config, augment))
    valid_data = ImageFolder(config.paths.data, transform=transforms(config, False))
    common = dict(num_workers=config.data.num_workers, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(Subset(train_data, train_indices.indices), batch_size=config.data.train_batch_size, shuffle=True, **common),
        DataLoader(Subset(valid_data, valid_indices.indices), batch_size=config.data.eval_batch_size, shuffle=False, **common),
        base.classes,
    )
