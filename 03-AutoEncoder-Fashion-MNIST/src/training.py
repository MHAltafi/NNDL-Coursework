from pathlib import Path
import torch
from tqdm import tqdm


def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch=None):
    model.train()
    total_loss = 0.0
    for inputs in tqdm(loader, unit="batch", desc=f"Epoch {epoch}"):
        inputs = inputs.to(device)
        _, outputs = model(inputs)
        optimizer.zero_grad()
        loss = loss_fn(outputs, inputs)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    for inputs in loader:
        inputs = inputs.to(device)
        _, outputs = model(inputs)
        total_loss += loss_fn(outputs, inputs).item() * inputs.size(0)
    return total_loss / len(loader.dataset)


def save_checkpoint(model, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), destination)
