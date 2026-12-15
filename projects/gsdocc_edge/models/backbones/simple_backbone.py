"""YOLOX-style BEV backbone, ported from GSDOCC.

Input is a BEV feature map ``(B, in_channel, H, W)``.  The three outputs are
stride 1 / 2 / 4 relative to the BEV lattice, with channels
``(128, 256, 512)``.
"""

import torch.nn as nn

from mmdet.models.builder import BACKBONES
from ..modules.common import _conv_bn_relu, _CSPLayer
from ..modules.sppf import SPPF


@BACKBONES.register_module()
class SimpleBackbone(nn.Module):
    def __init__(self,
                 in_channel=128, out_channels=(128, 256, 512),
                 csp_depths=(1, 1, 1),
                 csp_expansion=0.5, shortcut=True, use_sppf=False):
        super().__init__()
        if len(out_channels) != 3:
            raise ValueError('SimpleBackbone expects 3 output levels, got %d'
                             % len(out_channels))

        self.conv_s1 = _CSPLayer(in_channel, out_channels[0], 
                                 csp_depths[0], csp_expansion, shortcut)
        self.conv_s2 = nn.Sequential(*[
            _conv_bn_relu(out_channels[0], out_channels[1], 3, 2),
            _CSPLayer(out_channels[1], out_channels[1], 
                      csp_depths[1], csp_expansion, shortcut)
        ])
        self.conv_s4 = nn.Sequential(*[
            _conv_bn_relu(out_channels[1], out_channels[2], 3, 2),
            _CSPLayer(out_channels[2], out_channels[2],
                      csp_depths[2], csp_expansion, shortcut)
        ])
        # SPPF lives at the deepest stage (stride 4), not in the head: the same
        # 13-cell receptive field costs 16x less area here than at stride-1, and
        # the FPN already carries it up. Head-side SPPF measured 6.47 GMAC total.
        self.sppf = SPPF(out_channels[2], out_channels[2]) \
            if use_sppf else nn.Identity()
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

    def forward(self, x):
        x_s1 = self.conv_s1(x)
        x_s2 = self.conv_s2(x_s1)
        x_s4 = self.sppf(self.conv_s4(x_s2))
        return (x_s1, x_s2, x_s4)
