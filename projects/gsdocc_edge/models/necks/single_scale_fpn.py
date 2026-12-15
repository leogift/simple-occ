import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet3d.models import NECKS

from ..modules.common import _conv_bn_relu


@NECKS.register_module()
class SingleScaleFPN(nn.Module):
    """Fuse three image levels into one stride-8 map.

    Args:
        in_channels (tuple[int]): Channels of the stride-8/16/32 inputs.
        out_channel (int): Output channels.
    """

    def __init__(self,
                 in_channels=(128, 288, 672), out_channel=128):
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError('SingleScaleFPN expects 3 input levels, got %d'
                             % len(in_channels))
        in_channels = tuple(int(c) for c in in_channels)

        self.conv_s4 = _conv_bn_relu(
            in_channels[2], in_channels[1], 3, groups=1)
        self.conv_s2 = _conv_bn_relu(
            in_channels[1], in_channels[0], 3, groups=1)
        self.conv_s1 = _conv_bn_relu(
            in_channels[0], out_channel, 3, groups=1)
        
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, inputs):
        if len(inputs) != 3:
            raise ValueError('expected 3 feature maps, got %d' % len(inputs))
        x1, x2, x3 = inputs

        x = self.conv_s4(x3)
        x = F.interpolate(x, scale_factor=2.0, mode='nearest')
        x = self.conv_s2(x + x2)
        x = F.interpolate(x, scale_factor=2.0, mode='nearest')
        return [self.conv_s1(x + x1)]
