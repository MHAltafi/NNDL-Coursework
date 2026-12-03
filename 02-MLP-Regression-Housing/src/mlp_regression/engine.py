import random

import numpy as np
import torch
from tqdm import tqdm


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, value, n=1):
        self.val = value
        self.sum += value * n
        self.count += n
        self.avg = self.sum / self.count


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch=None):
    model.train()
    loss_train = AverageMeter()
    with tqdm(loader, unit="batch") as progress:
        for inputs, targets in progress:
            if epoch is not None:
                progress.set_description(f"Epoch {epoch}")
            inputs, targets = inputs.to(device), targets.squeeze().to(device)
            outputs = model(inputs).squeeze()
            optimizer.zero_grad()
            loss = loss_fn(outputs, targets)
            loss.backward()
            optimizer.step()
            loss_train.update(loss.item())
            progress.set_postfix(loss=loss_train.avg)
    return loss_train.avg


def validate(model, loader, loss_fn, device):
    model.eval()
    loss_valid = AverageMeter()
    with torch.no_grad():
        for inputs, targets in loader:
            outputs = model(inputs.to(device)).squeeze()
            loss = loss_fn(outputs, targets.squeeze().to(device))
            loss_valid.update(loss.item())
    return loss_valid.avg


def fit(model, train_loader, valid_loader, loss_fn, optimizer, device, epochs):
    train_history, valid_history = [], []
    for epoch in range(1, epochs + 1):
        train_history.append(train_one_epoch(model, train_loader, loss_fn, optimizer, device, epoch))
        valid_history.append(validate(model, valid_loader, loss_fn, device))
        print(f"Valid: Loss = {valid_history[-1]:.4}")
    return train_history, valid_history


def predict(model, loader, device):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for inputs, batch_targets in loader:
            predictions.append(model(inputs.to(device)).cpu())
            targets.append(batch_targets.cpu())
    return torch.cat(targets), torch.cat(predictions)

