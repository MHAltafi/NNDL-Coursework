from pathlib import Path
from typing import Any

import torch
import torchvision
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset, random_split
from torchvision import transforms


def fashion_dataset(config: dict[str, Any], train: bool = True):
    data_config = config["data"]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    root = Path(data_config["root"])
    return torchvision.datasets.FashionMNIST(
        root=root,
        train=train,
        download=data_config.get("download", True),
        transform=transform,
    )


def split_training_data(config: dict[str, Any]):
    dataset = fashion_dataset(config)
    classes = config["data"]["num_classes"]
    gan_limit = config["data"]["gan_samples_per_class"]
    classifier_limit = config["data"]["classifier_samples_per_class"]
    gan_indices = []
    classifier_indices = []
    counts = {label: 0 for label in range(classes)}
    for index, (_, label) in enumerate(dataset):
        if counts[label] < gan_limit:
            gan_indices.append(index)
        elif counts[label] < gan_limit + classifier_limit:
            classifier_indices.append(index)
        counts[label] += 1
        if all(value >= gan_limit + classifier_limit for value in counts.values()):
            break
    return Subset(dataset, gan_indices), Subset(dataset, classifier_indices)


def make_gan_loader(dataset, config: dict[str, Any]) -> DataLoader:
    return DataLoader(dataset, batch_size=config["data"]["batch_size"], shuffle=True,
                      num_workers=config["data"].get("num_workers", 0))


def make_classifier_splits(dataset, config: dict[str, Any]):
    train_size = config["data"]["train_size"]
    test_size = config["data"]["test_size"]
    generator = torch.Generator().manual_seed(config["project"]["seed"])
    return random_split(dataset, [train_size, test_size], generator=generator)


def make_loader(dataset, config: dict[str, Any], shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=config["data"]["batch_size"], shuffle=shuffle,
                      num_workers=config["data"].get("num_workers", 0))


def generate_synthetic_dataset(generator, config: dict[str, Any], device: str) -> TensorDataset:
    count = config["classifier"]["synthetic_samples_per_class"]
    classes = config["data"]["num_classes"]
    z_dim = config["gan"]["z_dim"]
    images = []
    labels = []
    generator.eval()
    with torch.no_grad():
        for class_index in range(classes):
            remaining = count
            while remaining:
                batch_size = min(100, remaining)
                noise = torch.randn(batch_size, z_dim, device=device)
                batch_labels = torch.full((batch_size,), class_index, dtype=torch.long, device=device)
                images.append(generator(noise, batch_labels).cpu())
                labels.append(batch_labels.cpu())
                remaining -= batch_size
    return TensorDataset(torch.cat(images), torch.cat(labels))


def combine_real_and_synthetic(train_set, synthetic_set) -> TensorDataset:
    real_images = torch.stack([image for image, _ in train_set])
    real_labels = torch.tensor([label for _, label in train_set], dtype=torch.long)
    return ConcatDataset([TensorDataset(real_images, real_labels), synthetic_set])
