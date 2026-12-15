#---------------------------------------------------------------------------------------#
# Depth head: depthwise 3x3 + 1x1. In the graph when depth is used for lifting.         #
#---------------------------------------------------------------------------------------#
"""A compact depth classifier on the image-neck features.

Why this shape:

* The LSS depth head was removed when the BEV constructor became a per-sample LUT,
  which also removed *all* depth supervision -- GSD-OCC's second contribution.
  Without it the front end has no incentive to encode distance, and the geometric
  branch can only learn an occupancy prior.
* A 1x1 probe on stride-8 features plateaued at CE ~3.2-3.5 against log(80)=4.38;
  a depthwise 3x3 stem adds local context at 1/9 the cost of a dense 3x3.  The
  current head is therefore depthwise 3x3 + 1x1, not a 1x1 classifier.
* With ``depth_weighted=True`` the head is part of the export graph: its softmax
  probabilities are sampled by the same LUT as the image features.  It is not
  training-only in that mode.  The exporter keeps ``depth_head.*`` and drops only
  the loss balancer.
* ``cam_aware`` adds a per-camera affine on the depth logits.  The fixed rig order
  is the camera-major row layout (B*Ncams); this is a small stand-in for the
  public camera-parameter MLP/SE, not a replacement for it.

Target: per-pixel distance to the nearest GT-occupied voxel seen by that camera,
binned into ``num_bins`` intervals over ``[min_depth, max_depth]``.
"""
import torch
import torch.nn as nn


class DepthHead(nn.Module):

    def __init__(self, in_channel, num_bins=60, min_depth=1.0, max_depth=60.0,
                 hidden=None, num_cams=6, cam_aware=False):
        super().__init__()
        self.num_bins = int(num_bins)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.num_cams = int(num_cams)
        self.cam_aware = bool(cam_aware)
        if self.cam_aware:
            # Lightweight per-camera affine on depth logits (a stand-in for the
            # public camera-aware MLP/SE; fixed rig order).  It lets each camera
            # calibrate its distance bias/scale without a new graph input and
            # stays a tiny elementwise op in the static graph.
            self.cam_gain = nn.Parameter(torch.ones(self.num_cams, self.num_bins))
            self.cam_bias = nn.Parameter(torch.zeros(self.num_cams, self.num_bins))
        # A 1x1 probe on stride-8 features never learned depth: five runs
        # plateaued at CE ~3.2-3.5 against log(80)=4.38. One *depthwise* 3x3
        # gives local context at 1/9 the cost of a dense 3x3 (a dense one at
        # 6x32x88 was 8 GMAC, i.e. 10% of the whole network); still kernel<=3,
        # no norm, NPU-native.
        self.stem = nn.Conv2d(int(in_channel), int(in_channel), 3, padding=1,
                              groups=int(in_channel), bias=True)
        self.proj = nn.Conv2d(int(in_channel), self.num_bins, 1, bias=True)
        # Start close to uniform: a zero projection makes the initial CE the
        # uniform-distribution value and keeps the plumbing observable.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feats):
        """``(N, C, h, w)`` -> ``(N, num_bins, h, w)`` depth logits."""
        logits = self.proj(torch.relu(self.stem(feats)))
        if not self.cam_aware:
            return logits
        total = int(logits.shape[0])
        if total % self.num_cams:
            raise ValueError('cam_aware depth head needs a camera-major batch, '
                             'got %d rows for %d cameras'
                             % (total, self.num_cams))
        b = total // self.num_cams
        parts = []
        for bi in range(b):
            for ci in range(self.num_cams):
                row = logits[bi * self.num_cams + ci:bi * self.num_cams + ci + 1]
                g = self.cam_gain[ci].view(1, -1, 1, 1)
                o = self.cam_bias[ci].view(1, -1, 1, 1)
                parts.append(row * g + o)
        return torch.cat(parts, dim=0)

    def bin_centers(self, device=None):
        edges = torch.linspace(self.min_depth, self.max_depth,
                               self.num_bins + 1, device=device)
        return 0.5 * (edges[:-1] + edges[1:])

    def depth_to_bin(self, depth):
        """Metric depth -> bin index (clamped to the valid range)."""
        step = (self.max_depth - self.min_depth) / self.num_bins
        idx = torch.floor((depth - self.min_depth) / step).long()
        return idx.clamp_(0, self.num_bins - 1)
