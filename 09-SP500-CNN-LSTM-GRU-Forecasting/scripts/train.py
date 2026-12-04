import argparse

from src.config import load_config, resolve_path
from src.data import prepare_datasets
from src.models import build_model
from src.training import train_model
from src.utils import get_device, set_seed, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", "baseline_mlp", "cnn_lstm", "cnn_gru", "cnn_only"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--refresh-data", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    device = get_device(config)
    loaders, _, _ = prepare_datasets(config, refresh=args.refresh_data)
    names = list(config["models"]["checkpoints"]) if args.model == "all" else [args.model]
    for name in names:
        print(f"Training {name} on {device}")
        model = build_model(name, config).to(device)
        checkpoint = resolve_path(config, config["models"]["checkpoints"][name])
        history = train_model(model, loaders, config, checkpoint, device)
        report_path = resolve_path(config, config["paths"]["reports_dir"]) / f"{name}_history.json"
        save_json(history, report_path)


if __name__ == "__main__":
    main()
