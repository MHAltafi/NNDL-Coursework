import torch
from torch import nn


def build_mlp(input_size: int, hidden_sizes: list[int], device: str) -> nn.Module:
    layers = []
    previous_size = input_size
    for hidden_size in hidden_sizes:
        layers.extend([nn.Linear(previous_size, hidden_size), nn.ReLU()])
        previous_size = hidden_size
    layers.append(nn.Linear(previous_size, 1))
    return nn.Sequential(*layers).to(device)


def num_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

