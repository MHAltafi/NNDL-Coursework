import argparse
from pathlib import Path

import torch
from torch import nn, optim

from mlp_regression.config import load_config
from mlp_regression.data import prepare_data
from mlp_regression.engine import fit, predict, set_seed
from mlp_regression.metrics import regression_metrics
from mlp_regression.models import build_mlp
from mlp_regression.plots import plot_loss, plot_predicted_vs_actual


def main(config_path):
    config = load_config(config_path)
    values = config.raw
    set_seed(config.seed)
    data_config = values["data"]
    data = prepare_data(data_config["path"], data_config["target"], config.seed, config.batch_size,
                        data_config["max_target_value"], data_config["knn_neighbors"],
                        data_config["test_size"], data_config["validation_fraction_of_holdout"])
    output_dir = Path(values["outputs"]["directory"])
    model_dir = Path(values["outputs"]["model_directory"])
    model_dir.mkdir(parents=True, exist_ok=True)
    loss_fn = nn.MSELoss()
    for name, model_config in values["models"].items():
        set_seed(config.seed)
        model = build_mlp(data.input_size, model_config["hidden_sizes"], config.device)
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
        train_history, valid_history = fit(model, data.train_loader, data.valid_loader, loss_fn,
                                           optimizer, config.device, config.epochs)
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_size": data.input_size,
            "hidden_sizes": model_config["hidden_sizes"],
            "target_scaler": data.target_scaler,
        }, model_dir / f"{name}.pt")
        plot_loss(train_history, valid_history, str(output_dir / f"{name}_loss.png"))
        for split_name, loader in (("train", data.train_loader), ("validation", data.valid_loader), ("test", data.test_loader)):
            targets, predictions = predict(model, loader, config.device)
            metrics = regression_metrics(targets, predictions)
            print(name, split_name, metrics)
            actual = data.target_scaler.inverse_transform(targets.numpy())
            predicted = data.target_scaler.inverse_transform(predictions.numpy())
            plot_predicted_vs_actual(actual, predicted, split_name.title(), str(output_dir / f"{name}_{split_name}_predictions.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    main(parser.parse_args().config)