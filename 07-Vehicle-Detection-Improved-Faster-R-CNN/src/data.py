import random
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm


def load_list(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def parse_label_file(label_path: str | Path) -> list[dict]:
    objects = []
    with Path(label_path).open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if not parts:
                continue
            raw_class = int(parts[0])
            if raw_class not in (1, 2, 3):
                continue
            xmin, ymin, xmax, ymax = map(float, parts[4:8])
            if xmax <= xmin or ymax <= ymin:
                continue
            objects.append({"label": 1, "bbox": [xmin, ymin, xmax, ymax]})
    return objects


def build_splits(root: str | Path, config: dict, seed: int):
    root = Path(root)
    max_targets = config["data"]["max_targets_exclusive"]

    def eligible(filename):
        ids = load_list(root / filename)
        kept = []
        vehicle_images = 0
        for image_id in tqdm(ids, desc=f"Filtering {filename}"):
            label_path = root / "labels" / f"{image_id}.txt"
            count = len(parse_label_file(label_path))
            if count > 0:
                vehicle_images += 1
                if max_targets is None or count < max_targets:
                    kept.append(image_id)
        print(f"{filename}: {len(ids)} ids, {vehicle_images} with vehicles, {len(kept)} kept")
        return kept

    train_source = eligible(config["data"]["train_list"])
    test_source = eligible(config["data"]["test_list"])
    if set(train_source).intersection(test_source):
        raise ValueError("Image IDs overlap between train.txt and test.txt")

    rng = random.Random(seed)
    pool_percent = config["data"]["train_pool_percent"]
    validation_percent = config["data"]["validation_percent"]
    pool_size = max(1, len(train_source) * pool_percent // 100)
    pool = rng.sample(train_source, pool_size)
    rng.shuffle(pool)
    validation_size = max(1, pool_size * validation_percent // 100)
    validation_ids = pool[:validation_size]
    train_ids = pool[validation_size:]
    test_percent = config["data"]["test_percent"]
    test_size = max(1, len(test_source) * test_percent // 100)
    test_ids = rng.sample(test_source, test_size)
    return train_ids, validation_ids, test_ids


class LSVHDataset(Dataset):
    def __init__(self, root: str | Path, ids: list[str]):
        self.root = Path(root)
        self.ids = ids
        self.image_dir = self.root / "images"
        self.label_dir = self.root / "labels"
        self.valid_ids = self._filter_valid()

    def _filter_valid(self):
        valid = []
        for image_id in self.ids:
            label_path = self.label_dir / f"{image_id}.txt"
            if label_path.exists() and parse_label_file(label_path):
                valid.append(image_id)
        return valid

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, index):
        image_id = self.valid_ids[index]
        image = Image.open(self.image_dir / f"{image_id}.jpg").convert("RGB")
        image = torchvision.transforms.functional.to_tensor(image)
        objects = parse_label_file(self.label_dir / f"{image_id}.txt")
        boxes = torch.tensor([obj["bbox"] for obj in objects], dtype=torch.float32)
        labels = torch.tensor([obj["label"] for obj in objects], dtype=torch.long)
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index], dtype=torch.long),
        }
        return image, target
