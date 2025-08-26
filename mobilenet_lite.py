import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.quantization import QuantStub, DeQuantStub

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class MobileNetLite(nn.Module):
    def __init__(self, num_classes=10, width_mult=1.0, num_layers=3, quantize=False):
        super().__init__()
        self.quantize = quantize
        if quantize:
            self.quant = QuantStub()
        in_channels = int(16 * width_mult)
        layers = [nn.Conv2d(3, in_channels, 3, stride=1, padding=1), nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True)]
        for i in range(num_layers):
            out_channels = int(in_channels * 2)
            layers.append(DepthwiseSeparableConv(in_channels, out_channels, stride=2))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, num_classes)
        if quantize:
            self.dequant = DeQuantStub()

    def forward(self, x):
        if self.quantize:
            x = self.quant(x)
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        if self.quantize:
            x = self.dequant(x)
        return x

def adjust_model_size(memory_gb, device_type):
    """
    Dynamically adjust model size based on available memory and device type.
    Returns: width_mult, num_layers, dtype
    """
    if device_type == 'cuda':
        if memory_gb > 8:
            return 1.0, 5, torch.float32
        elif memory_gb > 4:
            return 0.75, 4, torch.float16
        else:
            return 0.5, 3, torch.float16
    else:
        if memory_gb > 4:
            return 0.75, 4, torch.float32
        else:
            return 0.5, 3, torch.float32
