from pathlib import Path
import torch
from tqdm import tqdm
from .utils import AverageMeter, accuracy, save_checkpoint

def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, predictions, labels = AverageMeter(), [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets in tqdm(loader, leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            if training:
                loss.backward()
                optimizer.step()
            losses.update(loss.item(), inputs.size(0))
            predictions.extend(outputs.argmax(1).detach().cpu().tolist())
            labels.extend(targets.detach().cpu().tolist())
    return losses.average, accuracy(predictions, labels)

def fit(model, train_loader, valid_loader, optimizer, loss_fn, epochs, device, checkpoint_path: Path):
    history, best_loss = [], float("inf")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        valid_loss, valid_acc = run_epoch(model, valid_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss,
                        "train_accuracy": train_acc, "valid_accuracy": valid_acc})
        if valid_loss < best_loss:
            best_loss = valid_loss
            save_checkpoint(model, checkpoint_path, epoch=epoch, valid_loss=valid_loss)
    return history
