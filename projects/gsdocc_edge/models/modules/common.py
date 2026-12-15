import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval


def _conv(in_ch, out_ch, kernel, stride=1, padding=0, bias=False):
    return nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                     padding=padding, bias=bias)


def _conv_bn_relu(in_ch, out_ch, kernel_size=1, stride=1, groups=1):
    groups = groups if int(out_ch) % groups == 0 else 1
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                  padding=kernel_size // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def _fuse_conv_bn_relu(seq):
    """Fuse every adjacent Conv2d+BN2d pair; keep other modules in order."""
    if not isinstance(seq, nn.Sequential):
        return seq
    modules = list(seq)
    fused = []
    i = 0
    while i < len(modules):
        if (i + 1 < len(modules)
                and isinstance(modules[i], nn.Conv2d)
                and isinstance(modules[i + 1], nn.BatchNorm2d)):
            fused.append(fuse_conv_bn_eval(modules[i], modules[i + 1]))
            i += 2
        else:
            fused.append(modules[i])
            i += 1
    return nn.Sequential(*fused)


class _Bottleneck(nn.Module):
    def __init__(self, channels, shortcut=True):
        super().__init__()        
        self.cv = _conv_bn_relu(channels, channels, 3, groups=2)
        self.shortcut = bool(shortcut)

    def forward(self, x):
        y = self.cv(x)
        return x + y if self.shortcut else y


class _CSPLayer(nn.Module):
    """YOLOX CSPLayer with ReLU activation."""

    def __init__(self, in_ch, out_ch, depth=1, expansion=0.5, shortcut=True):
        super().__init__()
        hidden = max(1, int(out_ch * expansion))
        self.cv1 = _conv_bn_relu(in_ch, hidden, 1)
        self.cv2 = _conv_bn_relu(in_ch, hidden, 1)
        self.m = nn.Sequential(*[
            _Bottleneck(hidden, shortcut)
            for _ in range(max(1, int(depth)))])
        self.cv3 = _conv_bn_relu(2 * hidden, out_ch, 1)

    def forward(self, x):
        return self.cv3(torch.cat([self.m(self.cv1(x)), self.cv2(x)], 1))
