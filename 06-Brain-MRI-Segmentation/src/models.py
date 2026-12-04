import numpy as np
import torch
import torch.nn as nn


def weights_init_lecun(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
        nn.init.normal_(module.weight, 0, np.sqrt(1.0 / fan_in))
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class Conv1x1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv(x)


class Conv3x3(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv(x)


class MNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.left1, self.left2 = Conv1x1(in_channels, 64), Conv1x1(in_channels, 128)
        self.left3, self.left4 = Conv1x1(in_channels, 256), Conv1x1(in_channels, 512)
        self.enc1_a, self.enc1_b = Conv1x1(in_channels, 64), Conv1x1(128, 64)
        self.enc2_a, self.enc2_b = Conv1x1(64, 128), Conv1x1(256, 128)
        self.enc3_a, self.enc3_b = Conv1x1(128, 256), Conv1x1(512, 256)
        self.enc4_a, self.enc4_b = Conv1x1(256, 512), Conv1x1(1024, 512)
        self.up1, self.up2, self.up3 = nn.ConvTranspose2d(512, 512, 2, 2), nn.ConvTranspose2d(256, 256, 2, 2), nn.ConvTranspose2d(128, 128, 2, 2)
        self.dec1_a, self.dec1_b = Conv3x3(768, 256), Conv3x3(256, 256)
        self.dec2_a, self.dec2_b = Conv3x3(384, 128), Conv3x3(128, 128)
        self.dec3_a, self.dec3_b = Conv3x3(192, 64), Conv3x3(64, 64)
        self.up_r1, self.up_r2, self.up_r3 = nn.ConvTranspose2d(512, 256, 2, 2), nn.ConvTranspose2d(512, 128, 2, 2), nn.ConvTranspose2d(256, 64, 2, 2)
        self.final = nn.Conv2d(128, num_classes, 1)
        self.apply(weights_init_lecun)

    def forward(self, x):
        x1, x2, x3 = self.pool(x), self.pool(self.pool(x)), self.pool(self.pool(self.pool(x)))
        l1, l2, l3, l4 = self.left1(x), self.left2(x1), self.left3(x2), self.left4(x3)
        e1 = self.enc1_b(torch.cat([self.enc1_a(x), l1], 1)); e1p = self.pool(e1)
        e2 = self.enc2_b(torch.cat([self.enc2_a(e1p), l2], 1)); e2p = self.pool(e2)
        e3 = self.enc3_b(torch.cat([self.enc3_a(e2p), l3], 1)); e3p = self.pool(e3)
        e4 = self.enc4_b(torch.cat([self.enc4_a(e3p), l4], 1))
        d1 = self.dec1_b(self.dec1_a(torch.cat([self.up1(e4), e3], 1)))
        d2 = self.dec2_b(self.dec2_a(torch.cat([self.up2(d1), e2], 1)))
        d3 = self.dec3_b(self.dec3_a(torch.cat([self.up3(d2), e1], 1)))
        r1 = torch.cat([self.up_r1(e4), d1], 1)
        r2 = torch.cat([self.up_r2(r1), d2], 1)
        r3 = torch.cat([self.up_r3(r2), d3], 1)
        return self.final(r3)
