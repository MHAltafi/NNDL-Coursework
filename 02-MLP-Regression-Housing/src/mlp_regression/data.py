from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class PreparedData:
    train_loader: DataLoader
    valid_loader: DataLoader
    test_loader: DataLoader
    input_size: int
    target_scaler: StandardScaler


def prepare_data(path: str, target: str, seed: int, batch_size: int,
                 max_target_value: int, knn_neighbors: int,
                 test_size: float, validation_fraction_of_holdout: float) -> PreparedData:
    frame = pd.read_csv(path)
    features = frame.drop(target, axis=1)
    labels = frame[target]

    labels = labels[labels < max_target_value]
    features = features.loc[labels.index]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=seed
    )
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_test, y_test, test_size=validation_fraction_of_holdout, random_state=seed
    )

    encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False)
    train_encoded = encoder.fit_transform(x_train[["ocean_proximity"]])
    valid_encoded = encoder.transform(x_valid[["ocean_proximity"]])
    test_encoded = encoder.transform(x_test[["ocean_proximity"]])

    def encode(frame_part, encoded):
        encoded_frame = pd.DataFrame(encoded, columns=encoder.categories_[0], index=frame_part.index)
        return pd.concat([frame_part.drop("ocean_proximity", axis=1), encoded_frame], axis=1)

    x_train, x_valid, x_test = (
        encode(x_train, train_encoded), encode(x_valid, valid_encoded), encode(x_test, test_encoded)
    )

    imputer = KNNImputer(n_neighbors=knn_neighbors)
    x_train = pd.DataFrame(imputer.fit_transform(x_train), columns=x_train.columns, index=x_train.index)
    x_valid = pd.DataFrame(imputer.transform(x_valid), columns=x_valid.columns, index=x_valid.index)
    x_test = pd.DataFrame(imputer.transform(x_test), columns=x_test.columns, index=x_test.index)

    feature_scaler = StandardScaler()
    x_train = feature_scaler.fit_transform(x_train)
    x_valid = feature_scaler.transform(x_valid)
    x_test = feature_scaler.transform(x_test)

    target_scaler = StandardScaler()
    y_train = target_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1))
    y_valid = target_scaler.transform(y_valid.to_numpy().reshape(-1, 1))
    y_test = target_scaler.transform(y_test.to_numpy().reshape(-1, 1))

    tensors = [
        (torch.FloatTensor(x), torch.FloatTensor(y))
        for x, y in ((x_train, y_train), (x_valid, y_valid), (x_test, y_test))
    ]
    datasets = [TensorDataset(x, y) for x, y in tensors]
    loaders = [DataLoader(dataset, batch_size=batch_size, shuffle=True) for dataset in datasets]
    return PreparedData(*loaders, input_size=x_train.shape[1], target_scaler=target_scaler)

