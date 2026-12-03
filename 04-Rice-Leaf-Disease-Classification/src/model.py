import torch
import torch.nn as nn
import torchvision.models as models


class AlexNet(nn.Module):
    def __init__(self, num_classes: int = 4, dropout_p: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, 11, stride=4, padding=2), nn.ReLU(True), nn.MaxPool2d(3, 2),
            nn.Conv2d(96, 256, 5, padding=2), nn.ReLU(True), nn.MaxPool2d(3, 2),
            nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(384, 384, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(3, 2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_p), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(True),
            nn.Dropout(dropout_p), nn.Linear(4096, 4096), nn.ReLU(True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))


class InceptionModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        mid = out_channels // 4
        self.branch1 = nn.Sequential(nn.Conv2d(in_channels, mid, 1), nn.ReLU(True))
        self.branch2 = nn.Sequential(nn.Conv2d(in_channels, mid, 1), nn.ReLU(True), nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(True))
        self.branch3 = nn.Sequential(nn.Conv2d(in_channels, mid, 1), nn.ReLU(True), nn.Conv2d(mid, mid, 5, padding=2), nn.ReLU(True))
        self.branch4 = nn.Sequential(nn.MaxPool2d(3, 1, 1), nn.Conv2d(in_channels, mid, 1), nn.ReLU(True))

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)


class INC_VGGN(nn.Module):
    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        vgg19 = models.vgg19(weights=weights)
        self.base_layers = vgg19.features[:28]
        for parameter in self.base_layers.parameters():
            parameter.requires_grad = False
        self.extra_conv = nn.Sequential(nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.SiLU(True))
        self.inception1 = InceptionModule(512, 256)
        self.inception2 = InceptionModule(256, 256)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.base_layers(x)
        x = self.inception2(self.inception1(self.extra_conv(x)))
        return self.classifier(torch.flatten(self.global_pool(x), 1))


def build_model(name: str, num_classes: int) -> nn.Module:
    if name.lower() == "alexnet":
        return AlexNet(num_classes=num_classes)
    if name.lower() in {"inc_vggn", "inc-vggn"}:
        return INC_VGGN(num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")
