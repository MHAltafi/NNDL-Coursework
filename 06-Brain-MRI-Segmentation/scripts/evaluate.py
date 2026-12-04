import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_paths
from src.data import IBSRPatchDataset, find_patient_files
from src.models import MNet
from src.utils import compute_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    config = resolve_paths(load_config())
    paths = config["paths"]
    data = config["data"]
    model_config = config["model"]
    evaluation = config["evaluation"]
    checkpoint = args.checkpoint or evaluation["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    volumes, masks = find_patient_files(paths["data_dir"])
    val_v, val_m = volumes[:data["validation_patients"]], masks[:data["validation_patients"]]
    dataset = IBSRPatchDataset(val_v, val_m, False, data["patch_size"], tuple(data["target_dims"]), data["slice_start"], data["slice_stride"], data["num_slices_to_extract"])
    model = MNet(model_config["in_channels"], model_config["num_classes"]).to(device)
    state = torch.load(paths["model_dir"] / checkpoint, map_location=device)
    model.load_state_dict(state)
    print(compute_metrics(model, DataLoader(dataset, batch_size=evaluation["batch_size"]), device, model_config["num_classes"]))


if __name__ == "__main__": main()

