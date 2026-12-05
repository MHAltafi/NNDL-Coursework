import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import create_loaders
from src.models import build_model
from src.training import fit
from src.utils import get_device, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["resnet50", "botnet"], default=None)
    parser.add_argument("--cal", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.model is not None:
        config["model"]["name"] = args.model
    if args.cal:
        config["training"]["checkpoint_name"] = config["evaluation"]["cal_checkpoint_name"]
    set_seed(config["project"]["seed"])
    train_loader, valid_loader, class_to_idx = create_loaders(config)
    config["model"]["num_classes"] = len(class_to_idx)
    device = get_device(config)
    model = build_model(config, len(class_to_idx)).to(device)
    print(f"Training {config['model']['name']} on {device} with {len(class_to_idx)} classes")
    fit(config, model, train_loader, valid_loader, class_to_idx, device, use_cal=args.cal)


if __name__ == "__main__":
    main()

