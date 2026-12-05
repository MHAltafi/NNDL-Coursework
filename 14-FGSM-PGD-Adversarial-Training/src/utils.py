import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fgsm_attack(model, images, labels, epsilon: float):
    if epsilon == 0:
        return images.detach()
    original_mode = model.training
    images = images.detach().clone().requires_grad_(True)
    outputs = model(images)
    loss = torch.nn.functional.cross_entropy(outputs, labels)
    model.zero_grad(set_to_none=True)
    loss.backward()
    perturbed = images + epsilon * images.grad.sign()
    perturbed = torch.clamp(perturbed, 0, 1).detach()
    model.train(original_mode)
    return perturbed


def pgd_attack(model, images, labels, epsilon: float, alpha: float, steps: int):
    if epsilon == 0:
        return images.detach()
    original_mode = model.training
    original_images = images.detach().clone()
    adversarial = original_images + torch.empty_like(original_images).uniform_(-epsilon, epsilon)
    adversarial = torch.clamp(adversarial, 0, 1)
    for _ in range(steps):
        adversarial.requires_grad_(True)
        outputs = model(adversarial)
        loss = torch.nn.functional.cross_entropy(outputs, labels)
        model.zero_grad(set_to_none=True)
        loss.backward()
        adversarial = adversarial.detach() + alpha * adversarial.grad.sign()
        delta = torch.clamp(adversarial - original_images, -epsilon, epsilon)
        adversarial = torch.clamp(original_images + delta, 0, 1)
    model.train(original_mode)
    return adversarial.detach()


def save_checkpoint(model, path, config, model_name, epoch, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "model_name": model_name,
        "epoch": epoch,
        "metrics": metrics,
    }, path)
