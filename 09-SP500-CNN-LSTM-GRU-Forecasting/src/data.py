from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .config import resolve_path


class StockDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]


def load_market_data(config, refresh=False):
    cache_path = resolve_path(config, config["data"]["cache_file"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh:
        frame = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        frame.index.name = "Date"
        return frame
    frame = yf.download(
        config["data"]["ticker"],
        start=config["data"]["start"],
        auto_adjust=False,
        progress=False,
    )
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.index.name = "Date"
    frame.to_csv(cache_path)
    return frame


def add_features(frame):
    data = frame.copy()
    data["Month_Sin"] = np.sin(2 * np.pi * data.index.month / 12)
    data["Month_Cos"] = np.cos(2 * np.pi * data.index.month / 12)
    data["Day_Sin"] = np.sin(2 * np.pi * data.index.day / 31)
    data["Day_Cos"] = np.cos(2 * np.pi * data.index.day / 31)
    year_values = data.index.year.to_numpy().reshape(-1, 1)
    year_min = year_values.min()
    year_max = year_values.max()
    data["Year_Normalized"] = (year_values - year_min) / (year_max - year_min)
    for column in ["Open", "Close", "High", "Low"]:
        data[f"{column}_Ret"] = np.log(data[column] / data[column].shift(1))
    return data.dropna()


def create_windows(features, targets, window_size):
    windows = []
    labels = []
    for index in range(len(features) - window_size):
        windows.append(features[index:index + window_size])
        labels.append(targets[index + window_size])
    return np.asarray(windows), np.asarray(labels)


def prepare_datasets(config, refresh=False):
    frame = add_features(load_market_data(config, refresh=refresh))
    price_columns = config["features"]["price_columns"]
    time_columns = config["features"]["time_columns"]
    target_columns = config["features"]["target_columns"]
    train_end = int(len(frame) * config["data"]["train_ratio"])
    validation_end = int(len(frame) * (config["data"]["train_ratio"] + config["data"]["validation_ratio"]))
    train_frame = frame.iloc[:train_end]
    validation_frame = frame.iloc[train_end:validation_end]
    test_frame = frame.iloc[validation_end:]
    scaler = StandardScaler()
    train_prices = scaler.fit_transform(train_frame[price_columns])
    validation_prices = scaler.transform(validation_frame[price_columns])
    test_prices = scaler.transform(test_frame[price_columns])
    train_features = np.hstack([train_prices, train_frame[time_columns].to_numpy()])
    validation_features = np.hstack([validation_prices, validation_frame[time_columns].to_numpy()])
    test_features = np.hstack([test_prices, test_frame[time_columns].to_numpy()])
    train_x, train_y = create_windows(train_features, train_frame[target_columns].to_numpy(), config["data"]["window_size"])
    validation_x, validation_y = create_windows(validation_features, validation_frame[target_columns].to_numpy(), config["data"]["window_size"])
    test_x, test_y = create_windows(test_features, test_frame[target_columns].to_numpy(), config["data"]["window_size"])
    batch_size = config["data"]["batch_size"]
    loaders = {
        "train": DataLoader(StockDataset(train_x, train_y), batch_size=batch_size, shuffle=True),
        "validation": DataLoader(StockDataset(validation_x, validation_y), batch_size=batch_size),
        "test": DataLoader(StockDataset(test_x, test_y), batch_size=batch_size),
    }
    frames = {"train": train_frame, "validation": validation_frame, "test": test_frame}
    return loaders, frames, scaler
