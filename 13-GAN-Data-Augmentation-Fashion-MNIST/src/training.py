from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ExponentialLR

from src.utils import save_checkpoint, weights_init


def gradient_penalty(discriminator, real, fake, labels, device):
    alpha = torch.rand(real.size(0), 1, 1, 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    scores = discriminator(interpolated, labels)
    gradients = torch.autograd.grad(scores, interpolated, torch.ones_like(scores),
                                    create_graph=True, retain_graph=True)[0]
    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def train_gan(generator, discriminator, loader, config: dict[str, Any], device: str):
    gan = config["gan"]
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    optimizer_g = optim.Adam(generator.parameters(), lr=gan["lr_generator"],
                             betas=(gan["beta1"], gan["beta2"]))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=gan["lr_discriminator"],
                             betas=(gan["beta1"], gan["beta2"]))
    scheduler_g = ExponentialLR(optimizer_g, gamma=0.95)
    scheduler_d = ExponentialLR(optimizer_d, gamma=0.95)
    history = {"G_losses": [], "D_losses": [], "Steps": []}
    iterator = iter(loader)
    for step in range(1, gan["run_steps"] + 1):
        try:
            real, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            real, labels = next(iterator)
        real = real.to(device)
        labels = labels.to(device)
        optimizer_d.zero_grad()
        fake = generator(torch.randn(real.size(0), gan["z_dim"], device=device), labels).detach()
        real_score = discriminator(real, labels).view(-1)
        fake_score = discriminator(fake, labels).view(-1)
        penalty = gradient_penalty(discriminator, real, fake, labels, device)
        drift = 0.5 * (real_score.square().mean() + fake_score.square().mean())
        embedding_penalty = discriminator.embedding.weight.square().mean()
        d_loss = fake_score.mean() - real_score.mean()
        d_loss = d_loss + gan["lambda_gp"] * penalty
        d_loss = d_loss + gan["lambda_drift"] * drift
        d_loss = d_loss + gan["lambda_embedding_l2"] * embedding_penalty
        d_loss.backward()
        optimizer_d.step()
        g_loss_value = history["G_losses"][-1] if history["G_losses"] else 0.0
        if step % gan["n_critic"] == 0:
            optimizer_g.zero_grad()
            labels_g = torch.randint(config["data"]["num_classes"], (real.size(0),), device=device)
            generated = generator(torch.randn(real.size(0), gan["z_dim"], device=device), labels_g)
            g_loss = -discriminator(generated, labels_g).mean()
            g_loss.backward()
            optimizer_g.step()
            g_loss_value = g_loss.item()
        history["G_losses"].append(g_loss_value)
        history["D_losses"].append(d_loss.item())
        history["Steps"].append(step)
        if step % gan["log_every"] == 0:
            scheduler_g.step()
            scheduler_d.step()
            print(f"Step {step}/{gan['run_steps']} | D: {d_loss.item():.4f} | G: {g_loss_value:.4f}")
    return history, optimizer_g, optimizer_d


def train_classifier(model, loader, test_loader, config: dict[str, Any], device: str):
    epochs = config["classifier"]["epochs"]
    optimizer = optim.Adam(model.parameters(), lr=config["classifier"]["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            train_correct += (model(inputs).argmax(1) == labels).sum().item()
            train_total += labels.size(0)
        test_loss, test_correct, test_total = evaluate_epoch(model, test_loader, criterion, device)
        history["train_loss"].append(train_loss / train_total)
        history["train_acc"].append(train_correct / train_total)
        history["test_loss"].append(test_loss / test_total)
        history["test_acc"].append(test_correct / test_total)
        print(f"Epoch {epoch + 1}/{epochs} | train_acc={history['train_acc'][-1]:.3f} | test_acc={history['test_acc'][-1]:.3f}")
    return history


def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    loss_total, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss_total += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_total, correct, total
