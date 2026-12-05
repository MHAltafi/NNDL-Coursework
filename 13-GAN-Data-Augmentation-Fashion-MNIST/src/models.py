import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        batch, channels, height, width = inputs.shape
        positions = height * width
        query = self.query(inputs).view(batch, -1, positions).permute(0, 2, 1)
        key = self.key(inputs).view(batch, -1, positions)
        attention = torch.softmax(torch.bmm(query, key), dim=-1)
        value = self.value(inputs).view(batch, -1, positions)
        output = torch.bmm(value, attention.permute(0, 2, 1))
        output = output.view(batch, channels, height, width)
        return self.gamma * output + inputs


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        batch, channels, _, _ = inputs.shape
        weights = self.fc(self.pool(inputs).view(batch, channels)).view(batch, channels, 1, 1)
        return self.gamma * (inputs * weights) + inputs


class MixedAttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.spatial = SelfAttention(channels)
        self.channel = ChannelAttention(channels)

    def forward(self, inputs):
        return self.channel(self.spatial(inputs))


class Generator(nn.Module):
    def __init__(self, z_dim=100, num_classes=10, embedding_dim=100, channels=1):
        super().__init__()
        self.embedding = nn.Embedding(num_classes, embedding_dim)
        self.linear = nn.Linear(z_dim + embedding_dim, 256 * 7 * 7)
        self.blocks = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            MixedAttentionBlock(128),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, channels, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        inputs = torch.cat([noise, self.embedding(labels)], dim=1)
        return self.blocks(self.linear(inputs).view(-1, 256, 7, 7))


class ProjectionDiscriminator(nn.Module):
    def __init__(self, num_classes=10, embedding_dim=100, channels=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(channels, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            MixedAttentionBlock(64),
            nn.utils.spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(128, 256, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.embedding = nn.utils.spectral_norm(nn.Embedding(num_classes, 256))
        self.linear = nn.utils.spectral_norm(nn.Linear(256, 1))

    def forward(self, images, labels):
        features = self.main(images).sum(dim=(2, 3))
        return self.linear(features) + (features * self.embedding(labels)).sum(dim=1, keepdim=True)


class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, inputs):
        inputs = F.avg_pool2d(F.relu(self.conv1(inputs)), 2)
        inputs = F.avg_pool2d(F.relu(self.conv2(inputs)), 2)
        inputs = inputs.view(inputs.size(0), -1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(inputs)))))
