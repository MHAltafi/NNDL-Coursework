import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_device, load_config, resolve_path
from src.data import LSVHDataset, build_splits
from src.model import build_model
from src.utils import collate_fn, set_seed


@torch.no_grad()
def evaluate_map(model, loader, device, config):
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[config["evaluation"]["iou_threshold"]]).to(device)
    for images, targets in loader:
        valid = [target["boxes"].numel() > 0 for target in targets]
        if not any(valid):
            continue
        images = [image.to(device) for image, keep in zip(images, valid) if keep]
        targets = [{key: value.to(device) for key, value in target.items()} for target, keep in zip(targets, valid) if keep]
        metric.update(model(images), targets)
    return metric.compute()["map_50"].item()


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the vehicle detector")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(ROOT / args.config)
    set_seed(config["project"]["seed"])
    device = get_device(config)
    data_root = resolve_path(config, config["paths"]["data_root"])
    _, _, test_ids = build_splits(data_root, config, config["project"]["seed"])
    dataset = LSVHDataset(data_root, test_ids)
    loader = DataLoader(dataset, batch_size=config["data"]["evaluation_batch_size"], shuffle=False, num_workers=config["data"]["num_workers"], collate_fn=collate_fn)
    model = build_model(config).to(device)
    checkpoint_path = resolve_path(config, args.checkpoint or config["paths"]["best_model"])
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    print(f"Test AP50: {evaluate_map(model, loader, device, config):.1%}")


if __name__ == "__main__":
    main()
