"""Original CIFAR-style post-activation ResNet with parameter-free option-A shortcuts."""
import torch.nn.functional as F
from torch import nn
from ..activations import make_activation


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride, activation):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = make_activation(activation)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act2 = make_activation(activation)
        self.stride = stride
        self.pad = (channels - in_channels) // 2

    def forward(self, x):
        shortcut = x
        if self.stride != 1:
            shortcut = shortcut[:, :, ::self.stride, ::self.stride]
        if self.pad:
            shortcut = F.pad(shortcut, (0, 0, 0, 0, self.pad, self.pad))
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(out + shortcut)


class CIFARResNet(nn.Module):
    def __init__(self, depth=20, num_classes=10, activation="relu"):
        super().__init__()
        if depth not in (20, 56):
            raise ValueError("Supported depths: 20 and 56")
        n = (depth - 2) // 6
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            make_activation(activation),
        )
        stages = []
        in_channels = 16
        for channels in (16, 32, 64):
            blocks = []
            for i in range(n):
                stride = 2 if i == 0 and channels != in_channels else 1
                blocks.append(BasicBlock(in_channels, channels, stride, activation))
                in_channels = channels
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)
        # Same initialization for every activation: control the initialization confound.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stages(self.stem(x))
        return self.fc(self.pool(x).flatten(1))


def build_model(architecture, num_classes, activation):
    return CIFARResNet({"resnet20": 20, "resnet56": 56}[architecture],
                       num_classes, activation)
