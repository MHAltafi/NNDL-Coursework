import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_paths
from src.data import IBSRPatchDataset, find_patient_files
from src.models import MNet
from src.training import save_checkpoint, train_one_epoch, validate
from src.utils import set_seed


def main():
    config = resolve_paths(load_config())
    set_seed(config["runtime"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = config["paths"]
    data = config["data"]
    model_config = config["model"]
    training = config["training"]
    volumes, masks = find_patient_files(paths["data_dir"])
    indices = list(range(len(volumes)))
    random.Random(config["runtime"]["seed"]).shuffle(indices)
    val_indices, train_indices = indices[:data["validation_patients"]], indices[data["validation_patients"]:]
    dataset_args = (data["patch_size"], tuple(data["target_dims"]), data["slice_start"], data["slice_stride"], data["num_slices_to_extract"])
    train_set = IBSRPatchDataset([volumes[i] for i in train_indices], [masks[i] for i in train_indices], True, *dataset_args)
    val_set = IBSRPatchDataset([volumes[i] for i in val_indices], [masks[i] for i in val_indices], False, *dataset_args)
    train_loader = DataLoader(train_set, batch_size=training["batch_size"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config["evaluation"]["batch_size"], shuffle=False)
    model = MNet(model_config["in_channels"], model_config["num_classes"]).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=training["learning_rate"])
    for epoch in range(1, training["epochs"] + 1):
        train_stats = train_one_epoch(model, train_loader, loss_fn, optimizer, device, model_config["num_classes"], epoch)
        val_stats = validate(model, val_loader, loss_fn, device, model_config["num_classes"])
        save_checkpoint(model, paths["model_dir"] / f"mnet_epoch_{epoch:02d}.pt")
        print(f"epoch={epoch} train={train_stats} validation={val_stats}")


if __name__ == "__main__": main()

