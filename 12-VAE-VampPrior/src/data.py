from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def dynamic_binarization(image: torch.Tensor) -> torch.Tensor:
    return torch.bernoulli(image)


def get_mnist_loaders(
    data_dir: str | Path,
    batch_size: int,
    num_workers: int = 0,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Lambda(dynamic_binarization)]
    )
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    train_dataset = datasets.MNIST(
        root=root,
        train=True,
        download=download,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=root,
        train=False,
        download=download,
        transform=transform,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader
