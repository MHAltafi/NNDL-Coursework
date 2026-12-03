from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2


def build_transforms(image_size: int = 224):
    train = v2.Compose([
        v2.Resize((image_size, image_size)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomRotation(20),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    evaluation = v2.Compose([
        v2.Resize((image_size, image_size)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train, evaluation


def build_loaders(config: Dict) -> Tuple[Dict[str, DataLoader], Dict[str, int]]:
    root = Path(config["data"]["root"])
    image_size = int(config["data"]["image_size"])
    train_transform, eval_transform = build_transforms(image_size)
    base = ImageFolder(root)
    lengths = [
        int(config["data"]["train_fraction"] * len(base)),
        int(config["data"]["validation_fraction"] * len(base)),
    ]
    lengths.append(len(base) - sum(lengths))
    generator = torch.Generator().manual_seed(int(config["project"]["seed"]))
    train_indices, val_indices, test_indices = random_split(
        range(len(base)), lengths, generator=generator
    )
    train_data = ImageFolder(root, transform=train_transform)
    eval_data = ImageFolder(root, transform=eval_transform)
    datasets = {
        "train": Subset(train_data, train_indices.indices),
        "validation": Subset(eval_data, val_indices.indices),
        "test": Subset(eval_data, test_indices.indices),
    }
    batch_sizes = {"train": int(config["data"]["train_batch_size"]), "validation": int(config["data"]["eval_batch_size"]), "test": int(config["data"]["eval_batch_size"])}
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=batch_sizes[name],
            shuffle=name == "train",
            num_workers=int(config["data"].get("num_workers", 0)),
        )
        for name, dataset in datasets.items()
    }
    return loaders, base.class_to_idx
