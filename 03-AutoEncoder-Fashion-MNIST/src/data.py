import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class FashionMNISTDataset(Dataset):
    """CSV-backed Fashion-MNIST images flattened to [0, 1]."""

    def __init__(self, frame):
        self.images = torch.tensor(
            frame.iloc[:, 1:].to_numpy(dtype="float32") / 255.0
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index]


def make_loaders(train_csv, test_csv, batch_size):
    train_frame = pd.read_csv(train_csv)
    test_frame = pd.read_csv(test_csv)
    train_set = FashionMNISTDataset(train_frame)
    test_set = FashionMNISTDataset(test_frame)
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(test_set, batch_size=batch_size, shuffle=False),
        train_frame,
        test_frame,
    )
