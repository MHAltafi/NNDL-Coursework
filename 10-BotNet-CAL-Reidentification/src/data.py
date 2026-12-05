from pathlib import Path
from typing import Sequence

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ImagePathDataset(Dataset):
    def __init__(self, image_paths: Sequence[str], labels: Sequence[int], transform=None):
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = Image.open(self.image_paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def prepare_data(root: str | Path, minimum_images: int = 5):
    root = Path(root)
    image_paths = []
    labels = []
    class_to_idx = {}
    for class_name in sorted(path.name for path in root.iterdir() if path.is_dir()):
        class_path = root / class_name
        images = sorted(
            path for path in class_path.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        )
        if len(images) < minimum_images:
            continue
        class_index = len(class_to_idx)
        class_to_idx[class_name] = class_index
        image_paths.extend(str(path) for path in images)
        labels.extend([class_index] * len(images))
    return image_paths, labels, class_to_idx


def create_datasets(config: dict):
    data_config = config["data"]
    paths, labels, class_to_idx = prepare_data(
        config["paths"]["data_dir"],
        data_config["minimum_images_per_class"],
    )
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        paths,
        labels,
        test_size=data_config["test_size"],
        stratify=labels,
        random_state=config["project"]["seed"],
    )
    height, width = data_config["image_size"]
    train_transform = transforms.Compose([
        transforms.Resize((height, width)),
        transforms.Pad(10),
        transforms.RandomCrop((height, width)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((height, width)),
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])
    train_dataset = ImagePathDataset(train_paths, train_labels, train_transform)
    test_dataset = ImagePathDataset(test_paths, test_labels, eval_transform)
    return train_dataset, test_dataset, class_to_idx


def create_loaders(config: dict):
    train_dataset, test_dataset, class_to_idx = create_datasets(config)
    data_config = config["data"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_config["train_batch_size"],
        shuffle=True,
        num_workers=data_config["num_workers"],
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=data_config["eval_batch_size"],
        shuffle=False,
        num_workers=data_config["num_workers"],
    )
    return train_loader, test_loader, class_to_idx
