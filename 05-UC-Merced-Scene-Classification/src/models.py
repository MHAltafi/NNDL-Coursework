import torch.nn as nn
import timm

class CNNMLP(nn.Module):
    def __init__(self, num_classes: int = 21, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model("xception", pretrained=pretrained, num_classes=0)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.mlp = nn.Sequential(
            nn.BatchNorm1d(self.backbone.num_features), nn.Sigmoid(), nn.Dropout(p=0.4),
            nn.Linear(self.backbone.num_features, num_classes),
        )

    def forward(self, x):
        return self.mlp(self.backbone(x))

class XceptionClassifier(nn.Module):
    def __init__(self, num_classes: int = 21, pretrained: bool = True, fine_tune: bool = False):
        super().__init__()
        self.network = timm.create_model("xception", pretrained=pretrained, num_classes=num_classes)
        for parameter in self.network.parameters():
            parameter.requires_grad = False
        if fine_tune:
            for layer in list(self.network.children())[-10:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
        else:
            for parameter in self.network.get_classifier().parameters():
                parameter.requires_grad = True

    def forward(self, x):
        return self.network(x)

def create_model(name: str, num_classes: int = 21, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name in {"cnn_mlp", "cnn-mlp"}:
        return CNNMLP(num_classes, pretrained)
    if name in {"xception", "xception_head"}:
        return XceptionClassifier(num_classes, pretrained, fine_tune=False)
    if name in {"xception_finetune", "xception_ft"}:
        return XceptionClassifier(num_classes, pretrained, fine_tune=True)
    raise ValueError(f"Unknown model: {name}")
