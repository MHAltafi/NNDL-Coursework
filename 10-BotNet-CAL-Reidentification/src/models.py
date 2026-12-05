import torch
import torch.nn as nn
from torchvision import models


class MHSA(nn.Module):
    def __init__(self, dim, heads=4, fmap_size=(6, 12)):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.h, self.w = fmap_size
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.rel_h = nn.Parameter(torch.randn(2 * self.h - 1, dim // heads) * 0.02)
        self.rel_w = nn.Parameter(torch.randn(2 * self.w - 1, dim // heads) * 0.02)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.attention_map = None

    def forward(self, x):
        batch, channels, height, width = x.shape
        if (height, width) != (self.h, self.w):
            raise ValueError(f"Expected feature grid {(self.h, self.w)}, got {(height, width)}")
        head_dim = channels // self.heads
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q = q.reshape(batch, self.heads, head_dim, height * width).transpose(-1, -2)
        k = k.reshape(batch, self.heads, head_dim, height * width).transpose(-1, -2)
        v = v.reshape(batch, self.heads, head_dim, height * width).transpose(-1, -2)
        content_score = q @ k.transpose(-1, -2)
        relative_score = self.get_rel_pos(q, height, width)
        attention = ((content_score + relative_score) * self.scale).softmax(dim=-1)
        self.attention_map = attention
        output = (attention @ v).transpose(-1, -2).reshape(batch, channels, height, width)
        return self.proj(output)

    def get_rel_pos(self, q, height, width):
        batch, heads, _, dim = q.shape
        q_grid = q.reshape(batch, heads, height, width, dim)
        rows = torch.arange(height, device=q.device)
        cols = torch.arange(width, device=q.device)
        row_index = rows[None, :] - rows[:, None] + height - 1
        col_index = cols[None, :] - cols[:, None] + width - 1
        row_index = row_index.reshape(1, 1, height, 1, height).expand(batch, heads, height, width, height)
        col_index = col_index.reshape(1, 1, 1, width, width).expand(batch, heads, height, width, width)
        row_logits = (q_grid @ self.rel_h.T).gather(-1, row_index)
        col_logits = (q_grid @ self.rel_w.T).gather(-1, col_index)
        return (row_logits.unsqueeze(-1) + col_logits.unsqueeze(-2)).reshape(
            batch, heads, height * width, height * width
        )


class BoTBlock(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, heads=4, resolution=(6, 12)):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.pool = nn.AvgPool2d(stride, stride=stride) if stride > 1 else nn.Identity()
        self.conv2 = MHSA(planes, heads=heads, fmap_size=resolution)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        output = self.relu(self.bn1(self.conv1(x)))
        output = self.relu(self.bn2(self.conv2(self.pool(output))))
        output = self.bn3(self.conv3(output))
        return self.relu(output + identity)


class CounterfactualAttention(nn.Module):
    @staticmethod
    def incoming_attention(attention, grid):
        height, width = grid
        return attention.mean(dim=(1, 2)).reshape(attention.shape[0], 1, height, width)

    def factual_mask(self, features, attention):
        spatial = self.incoming_attention(attention, features.shape[-2:])
        low = spatial.amin(dim=(-2, -1), keepdim=True)
        high = spatial.amax(dim=(-2, -1), keepdim=True)
        return (spatial - low) / (high - low + 1e-6)

    def forward(self, features, attention):
        factual_mask = self.factual_mask(features, attention)
        counterfactual_mask = torch.rand_like(factual_mask)
        return features * factual_mask, features * counterfactual_mask, factual_mask


class BoTNet50(nn.Module):
    def __init__(self, num_classes=57, heads=4, input_size=(192, 384)):
        super().__init__()
        base = models.resnet50(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = base.conv1, base.bn1, base.relu, base.maxpool
        self.layer1, self.layer2, self.layer3 = base.layer1, base.layer2, base.layer3
        height, width = input_size
        if height % 32 or width % 32:
            raise ValueError("input dimensions must be divisible by 32")
        resolution = (height // 32, width // 32)
        self.layer4 = nn.Sequential(
            BoTBlock(1024, 512, stride=2, downsample=base.layer4[0].downsample, heads=heads, resolution=resolution),
            BoTBlock(2048, 512, heads=heads, resolution=resolution),
            BoTBlock(2048, 512, heads=heads, resolution=resolution),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, num_classes)
        self.cal_module = CounterfactualAttention()

    def classify(self, features):
        return self.fc(self.avgpool(features).flatten(1))

    def forward(self, x, return_cal=False, factual_only=False):
        if return_cal and factual_only:
            raise ValueError("Choose one inference mode")
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        if not (return_cal or factual_only):
            return self.classify(x)
        attention = self.layer4[-1].conv2.attention_map
        if factual_only:
            mask = self.cal_module.factual_mask(x, attention)
            return self.classify(x * mask), mask
        factual, counterfactual, mask = self.cal_module(x, attention)
        return self.classify(factual), self.classify(counterfactual), mask


def build_resnet50(num_classes: int):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(config: dict, num_classes: int):
    if config["model"]["name"].lower() == "resnet50":
        return build_resnet50(num_classes)
    return BoTNet50(
        num_classes=num_classes,
        heads=config["model"]["attention_heads"],
        input_size=tuple(config["data"]["image_size"]),
    )
