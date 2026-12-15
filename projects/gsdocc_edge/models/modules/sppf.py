import torch
import torch.nn as nn

from .common import _conv_bn_relu




class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (YOLOv5).

    Args:
        in_channels (int): Input channels.
        out_channels (int): Output channels.

    Each of the three stages is ``MaxPool2d(3) -> Conv3x3``, so a stage adds 4
    to the field and the block's receptive field is ``1 + 3*4 = 13``.

    Shape:
        ``(B, C_in, H, W) -> (B, C_out, H, W)`` (stride 1, same padding).
    """

    def __init__(self, in_channels=128, out_channels=128):
        super().__init__()

        hidden = max(1, int(in_channels) // 2)
        self.cv1 = _conv_bn_relu(in_channels, hidden, 1)
        self.cv2 = _conv_bn_relu(in_channels, hidden, 1)
        # One 3x3 conv + one kxk max-pool per stage, applied three times. The
        # conv smooths what the pool would otherwise make blocky; the pool is
        # what grows the field. Per stage the field grows by 2 + (k-1), so
        # RF = 1 + 3*(k+1).
        self.pool = nn.Sequential(*[
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            _conv_bn_relu(hidden, hidden, 3),
        ])
        self.cv3 = _conv_bn_relu(hidden * 2, out_channels, 1)

    def forward(self, x):
        y = self.cv1(x)
        z = self.cv2(x)
        z1 = self.pool(z)
        z2 = self.pool(z1)
        z3 = self.pool(z2)
        return self.cv3(torch.cat([y, z+z1+z2+z3], dim=1))
