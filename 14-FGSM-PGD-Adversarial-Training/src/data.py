from pathlib import Path

import torch
import torchvision
from torchvision import transforms


def build_dataloaders(config: dict):
    data_dir = Path(config["paths"]["data_dir"])
    if not data_dir.is_absolute():
        data_dir = Path(__file__).resolve().parents[1] / data_dir
    data_config = config["data"]
    train_transform = transforms.Compose([
        transforms.RandomCrop(data_config["image_size"], padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_transform = transforms.Compose([transforms.ToTensor()])
    train_set = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform,
    )
    loader_args = {
        "batch_size": data_config["batch_size"],
        "num_workers": data_config["num_workers"],
        "pin_memory": data_config["pin_memory"],
    }
    train_loader = torch.utils.data.DataLoader(train_set, shuffle=True, **loader_args)
    test_loader = torch.utils.data.DataLoader(test_set, shuffle=False, **loader_args)
    return train_loader, test_loader


CLASS_NAMES = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
