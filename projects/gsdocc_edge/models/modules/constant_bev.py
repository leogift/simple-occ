#---------------------------------------------------------------------------------------#
# Ported from FlashOCC StaticGridBEV + LaneSegNet ConstantSimpleBEV, merged for GSDOCC. #
#---------------------------------------------------------------------------------------#
"""Per-sample or baked SimpleBEV view transformer, native or gather sampling.

The 3D -> 2D lookup table is built per sample by the loader (``BuildBEVGrid``) or
baked once for a fixed rig and either passed as
``bev_grid`` or registered as a buffer. Runtime keeps one 2D sample over all
cameras and height layers, then fuses cameras with ``max`` / ``sum`` /
``masked_mean``. There is no temporal state.

Deployment contracts (do not mix them in one export):

* **baked LUT** -- ``grid`` given at construction; ``bev_grid`` is then a
  constant initializer and the graph has no coordinate subgraph.
* **per-sample LUT** -- ``bev_grid`` is a graph input produced by the loader.

Sampler choice:

* ``sampler='grid'`` -- native ``GridSample`` (J6 / SA8775P / M57).
* ``sampler='gather'`` -- explicit four-corner gather, for a target with no
  texture unit or an observed CPU fallback of ``GridSample`` (some J6B builds).

This replaces the public GSDOCC ``LSSViewTransformerFunction3D`` which calls the
CUDA ``bev_pool_v2`` scatter. LSS -> SimpleBEV is a semantic change (retrain).
"""

import os

import numpy as np
import torch
import torch.nn as nn

from ...utils.bev_grid import load_grid
from .samplers import bilinear_gather_sample, bilinear_grid_sample
from .common import _conv_bn_relu, _fuse_conv_bn_relu

try:  # mmcv optional for standalone probes
    from ...utils.builder import BEV_CONSTRUCTOR
except Exception:  # pragma: no cover
    BEV_CONSTRUCTOR = None


def _register(name):
    def _deco(cls):
        if BEV_CONSTRUCTOR is not None:
            try:
                BEV_CONSTRUCTOR.register_module(name=name)(cls)
            except KeyError:
                pass
        return cls
    return _deco


def _as_grid_payload(grid):
    if isinstance(grid, (str, os.PathLike)):
        return load_grid(str(grid))
    if isinstance(grid, dict):
        return grid
    raise TypeError('grid must be a .npz path or a dict, got %r' % type(grid))


@_register('ConstantSimpleBEV')
class ConstantSimpleBEV(nn.Module):
    """Sample a 3D->2D LUT (per-sample or baked) with the bilinear unit.

    Args:
        in_channels (int): Image feature channels.
        out_channels (int): BEV feature channels (2D map ``(B, out, H, W)``).
        num_z (int): Height layers folded into the channel axis.
        bev_h, bev_w (int): BEV lattice size.
        mid_channels (int): Width after the pre-sample channel reduction.
        num_cams (int): Number of cameras.
        grid (str | dict | None): Baked LUT (path or payload dict). ``None``
            means the LUT must be passed per sample at forward time.
        input_size (tuple[int]): ``(H, W)`` of the padded network input.
        stride (int): Feature stride, for the shape guard.
        cam_names (sequence[str] | None): Camera order, for diagnostics.
        fusion_mode (str): ``max`` (default) / ``sum`` / ``masked_mean``.
        sampler (str): ``grid`` (native) / ``gather`` (fallback).
    """

    def __init__(self,
                 in_channels=128,
                 out_channels=128,
                 num_z=2,
                 bev_h=100,
                 bev_w=200,
                 mid_channels=64,
                 num_cams=7,
                 grid=None,
                 input_size=None,
                 stride=0,
                 cam_names=None,
                 fusion_mode='max',
                 sampler='grid',
                 height_fusion='learned',
                 depth_feat=False,
                 depth_weighted=False,
                 depth_super_bins=8,
                 depth_floor=0.1,
                 z_fold_channels=16,
                 depth_bins=80,
                 depth_min=2.0,
                 depth_max=42.0):
        super().__init__()
        if sampler not in ('grid', 'gather'):
            raise ValueError("sampler must be 'grid' or 'gather', got %r"
                             % (sampler,))
        if fusion_mode not in ('max', 'sum', 'masked_mean'):
            raise ValueError('fusion_mode must be max/sum/masked_mean')
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_z = int(num_z)
        self.bev_h = int(bev_h)
        self.bev_w = int(bev_w)
        self.mid_channels = int(mid_channels)
        self.num_cams = int(num_cams)
        self.fusion_mode = fusion_mode
        self.sampler_mode = sampler
        self.masked_mean_eps = 1e-4
        self.gather_chunk = 0
        self.expected_input_size = tuple(int(v) for v in (input_size or ()))
        self.grid_stride = int(stride or 0)
        self.cam_names = [str(v) for v in (cam_names or [])]

        # Channel accounting, stated explicitly: ``mid_channels`` is the width
        # of one height slice after the pre-sample reduction, and
        # ``folded_channels = mid_channels * num_z`` is what ``height_reduction``
        # consumes. Reading ``out_channels`` as "channels per z slice" (or vice
        # versa) is the classic 8x bookkeeping error here, so both numbers are
        # exposed as properties and checked by tools/verify_edge_config.py.
        if self.mid_channels <= 0 or self.num_z <= 0:
            raise ValueError('mid_channels and num_z must be positive')
        if fusion_mode == 'sum':
            import warnings
            warnings.warn(
                'fusion_mode="sum" scales the BEV feature by the number of '
                'overlapping cameras and can overflow an INT8/FP16 range; '
                '"max" relies on ReLU features plus zero padding and is the '
                'deployment default', stacklevel=2)

        grid_shape = (self.num_cams, self.num_z * self.bev_h, self.bev_w, 2)
        if grid is None:
            # Explicit absence; a zeros placeholder would be a decoy grid that a
            # caller could silently sample from.
            self.has_baked_grid = False
            self.sampling_grid = None
        else:
            payload = _as_grid_payload(grid)
            grid_array = np.asarray(payload['grid'], dtype=np.float32)
            if grid_array.shape != grid_shape:
                raise ValueError('grid is %r, module expects %r'
                                 % (grid_array.shape, grid_shape))
            self.has_baked_grid = True
            self.register_buffer('sampling_grid',
                                 torch.from_numpy(grid_array),
                                 persistent=True)
            if not self.expected_input_size and payload.get('input_size'):
                self.expected_input_size = tuple(
                    int(v) for v in payload['input_size'])
            if not self.grid_stride and payload.get('stride'):
                self.grid_stride = int(payload['stride'])

        self.height_fusion = str(height_fusion)
        if self.height_fusion not in ('learned', 'mean', 'zfold'):
            raise ValueError("height_fusion must be 'learned', 'mean' or 'zfold', "
                             "got %r" % (height_fusion,))
        self.z_fold_channels = int(z_fold_channels)
        self.trans_net = _conv_bn_relu(self.in_channels, self.mid_channels, 1)
        self.height_reduction = None
        self.height_mean = None
        self.z_reduce = None
        self.z_conv_c = self.z_conv_p = self.z_conv_n = None
        self.z_dw = self.z_pointwise = None
        if self.height_fusion == 'learned':
            # 1x1 from mid*num_z -> out: 8x more MACs than the mean variant,
            # and its benefit has never been ablated. Kept as the default so
            # existing runs stay comparable.
            self.height_reduction = _conv_bn_relu(
                self.mid_channels * self.num_z, self.out_channels, 1)
        elif self.height_fusion == 'mean':
            # Arm 2 of the F8 ablation AND an NPU optimisation: average the
            # num_z slices (rank-4 split + add, no 5-D tensor) then a 1x1
            # mid->out. Same channel layout downstream, ~1/num_z of the MACs,
            # mid*num_z -> mid weights removed.
            self.height_mean = _conv_bn_relu(
                self.mid_channels, self.out_channels, 1)
        else:
            # P1-2: preserve z groups and mix neighbouring heights.  Input is
            # (B, Z*mid, H, W) with z-major channel blocks; z_reduce is a
            # grouped 1x1 (groups=Z) so each height is compressed independently
            # to z_fold_channels.  The three 1x1 grouped convs on shifted
            # tensors implement kz=3 with rank-4 Conv2d only (no Conv3d/5D).
            if self.num_z <= 1:
                raise ValueError('height_fusion="zfold" needs num_z > 1')
            if self.z_fold_channels <= 0:
                raise ValueError('z_fold_channels must be positive')
            zc = self.z_fold_channels
            self.z_reduce = _conv_bn_relu(
                self.mid_channels * self.num_z, zc * self.num_z, 1,
                groups=self.num_z)
            self.z_conv_c = nn.Conv2d(zc * self.num_z, zc * self.num_z, 1,
                                      groups=self.num_z, bias=False)
            self.z_conv_p = nn.Conv2d(zc * self.num_z, zc * self.num_z, 1,
                                      groups=self.num_z, bias=False)
            self.z_conv_n = nn.Conv2d(zc * self.num_z, zc * self.num_z, 1,
                                      groups=self.num_z, bias=False)
            nn.init.zeros_(self.z_conv_p.weight)
            nn.init.zeros_(self.z_conv_n.weight)
            self.z_dw = _conv_bn_relu(zc * self.num_z, zc * self.num_z, 3,
                                      groups=zc * self.num_z)
            self.z_pointwise = _conv_bn_relu(
                zc * self.num_z, self.out_channels, 1)
        self.post_conv = _conv_bn_relu(self.out_channels, self.out_channels, 3)

        # Depth-conditioned lifting (P0-2 fix). The removed multiplicative gate
        # failed because an untrained depth head could zero BEV cells. Here the
        # depth summary is ADDED, never multiplied: softmax -> [E[d], peak] is
        # sampled by the same LUT and injected through a zero-initialised 1x1
        # (identity at init). Depth supervision is the LiDAR-projected target.
        self.depth_feat = bool(depth_feat)
        self.depth_weighted = bool(depth_weighted)
        if self.depth_feat and self.depth_weighted:
            raise ValueError('depth_feat (additive 2-ch) and depth_weighted '
                             '(K-tap weighting) are mutually exclusive')
        self.depth_bins = int(depth_bins)
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        self.depth_super_bins = int(depth_super_bins)
        self.depth_floor = float(depth_floor)
        if self.depth_feat or self.depth_weighted:
            if self.depth_bins <= 0:
                raise ValueError('depth_bins must be positive')
            centers = (self.depth_min
                       + (np.arange(self.depth_bins, dtype=np.float64) + 0.5)
                       * (self.depth_max - self.depth_min)
                       / self.depth_bins) / max(self.depth_max, 1e-3)
            self.register_buffer('depth_centers',
                                 torch.from_numpy(centers.astype(np.float32)),
                                 persistent=True)
        if self.depth_feat:
            self.depth_proj = nn.Conv2d(2, self.mid_channels, 1)
            nn.init.zeros_(self.depth_proj.weight)
            nn.init.zeros_(self.depth_proj.bias)
        if self.depth_weighted:
            if self.depth_super_bins <= 0 or self.depth_bins % self.depth_super_bins:
                raise ValueError('depth_bins % depth_super_bins must be 0')
            if not (0.0 <= self.depth_floor < 1.0):
                raise ValueError('depth_floor must be in [0, 1)')
            centers_s = (self.depth_min
                         + (np.arange(self.depth_super_bins, dtype=np.float64) + 0.5)
                         * (self.depth_max - self.depth_min)
                         / self.depth_super_bins) / max(self.depth_max, 1e-3)
            self.register_buffer('depth_super_centers',
                                 torch.from_numpy(centers_s.astype(np.float32)),
                                 persistent=True)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    @torch.no_grad()
    def deploy_fuse(self):
        self.eval()
        self.trans_net = _fuse_conv_bn_relu(self.trans_net)
        if self.height_reduction is not None:
            self.height_reduction = _fuse_conv_bn_relu(self.height_reduction)
        if self.height_mean is not None:
            self.height_mean = _fuse_conv_bn_relu(self.height_mean)
        for name in ('z_reduce', 'z_dw', 'z_pointwise'):
            mod = getattr(self, name, None)
            if mod is not None:
                setattr(self, name, _fuse_conv_bn_relu(mod))
        self.post_conv = _fuse_conv_bn_relu(self.post_conv)
        return self

    @property
    def per_z_channels(self):
        """Channels of a single height slice after the pre-sample reduction."""
        return self.mid_channels

    @property
    def folded_channels(self):
        """Channels fed to ``height_reduction``: ``per_z_channels * num_z``."""
        return self.mid_channels * self.num_z

    def check_feature_shape(self, feature_hw):
        if not self.grid_stride or not self.expected_input_size:
            return
        expected = (self.expected_input_size[0] // self.grid_stride,
                    self.expected_input_size[1] // self.grid_stride)
        if tuple(int(v) for v in feature_hw) != expected:
            raise RuntimeError(
                'feature map is %r but the LUT expects %r (input_size=%r, '
                'stride=%d); re-bake or pass a matching bev_grid'
                % (tuple(feature_hw), expected, self.expected_input_size,
                   self.grid_stride))

    def flatten_grid(self, grid, batch, device, dtype):
        """Normalise ``grid`` to ``(B*num_cams, P, W, 2)``, rows b-major."""
        if grid is None:
            if not self.has_baked_grid:
                raise ValueError(
                    'no bev_grid passed and no baked grid: pass the per-sample '
                    'LUT or construct with grid=...')
            grid = self.sampling_grid
        # Only cast when actually needed: an unconditional ``.to()`` traces an
        # extra Cast node on the grid input even when the dtype already matches.
        if grid.device != device or grid.dtype != dtype:
            grid = grid.to(device=device, dtype=dtype)
        if grid.dim() == 5:
            if int(grid.shape[0]) != batch:
                raise ValueError('bev_grid batch %d != feature batch %d'
                                 % (int(grid.shape[0]), batch))
            if int(grid.shape[1]) != self.num_cams:
                raise ValueError('bev_grid has %d cameras, module expects %d'
                                 % (int(grid.shape[1]), self.num_cams))
            return grid.reshape(batch * self.num_cams, int(grid.shape[2]),
                                int(grid.shape[3]), int(grid.shape[4]))
        if grid.dim() == 4:
            if batch != 1:
                raise ValueError('a 4-D bev_grid is one rig; pass '
                                 '(B, N, P, W, 2) for batch > 1')
            if int(grid.shape[0]) != self.num_cams:
                raise ValueError('bev_grid has %d cameras, module expects %d'
                                 % (int(grid.shape[0]), self.num_cams))
            return grid
        raise ValueError('bev_grid must be 4-D or 5-D, got %d-D' % grid.dim())

    def _combine(self, running, part):
        if running is None:
            return part
        if self.fusion_mode == 'max':
            return torch.maximum(running, part)
        return running + part

    def sample_all_cameras(self, features, flat_grid, mask=None):
        """One sample path over every camera; fuse cameras, keep rank <= 4.

        ``mask`` is the per-camera validity flag when the LUT carries it as a
        third channel. Without it, masked_mean falls back to an arithmetic mask
        (Abs/Clamp only) -- no Greater/Less/And, which the target NPU rejects.
        """
        n = self.num_cams
        if self.sampler_mode == 'gather':
            fused = None
            for camera in range(n):
                cam_grid = flat_grid[camera::n]
                cam_feat = features[camera::n]
                sampled = bilinear_gather_sample(
                    cam_feat, cam_grid, chunk_points=self.gather_chunk)
                fused = self._combine(fused, sampled)
            return torch.clamp(fused, max=65504.0) \
                if self.fusion_mode == 'sum' else fused

        sampled = bilinear_grid_sample(features, flat_grid)
        batch = int(features.shape[0]) // n

        if batch == 1:
            # (n, C, P, W): fuse cameras with one ReduceMax/ReduceSum over the
            # camera axis instead of n per-camera Slices + (n-1) Max nodes.
            s = sampled
            if self.fusion_mode == 'max':
                return s.max(dim=0, keepdim=True).values
            if self.fusion_mode == 'sum':
                return torch.clamp(s.sum(dim=0, keepdim=True), max=65504.0)
            if mask is None:
                mask = self._arith_mask(flat_grid, features)  # (n, 1, P, W)
            num = (s * mask).sum(dim=0, keepdim=True)
            den = mask.sum(dim=0, keepdim=True)
            return num / (den + self.masked_mean_eps)

        if self.fusion_mode in ('max', 'sum'):
            fused = None
            for camera in range(n):
                fused = self._combine(fused, sampled[camera::n])
            return torch.clamp(fused, max=65504.0) \
                if self.fusion_mode == 'sum' else fused

        if mask is None:
            mask = self._arith_mask(flat_grid, features)
        num = None
        den = None
        for camera in range(n):
            num = self._combine(num, sampled[camera::n] * mask[camera::n])
            den = mask[camera::n] if den is None else den + mask[camera::n]
        return num / (den + self.masked_mean_eps)

    def _depth_weighted_mean(self, num, w, eps=1e-4):
        """Normalise a depth-weighted sum per BEV cell, keeping z groups.

        ``num`` is ``(1, C, Z*H, W)`` and ``w`` is ``(N, 1, Z*H, W)`` for one
        batch item.  The denominator is summed over cameras and z, so the
        eight z taps keep their relative depth probability; dividing only by
        the camera mask (the previous form) turned the depth probability into
        an absolute confidence scale and shrank the whole feature map when the
        depth head was uncertain.  All views stay rank-4.
        """
        import torch as _t
        z, h, width = self.num_z, self.bev_h, self.bev_w
        den = w.sum(dim=0, keepdim=True)                     # (1,1,Z*H,W)
        # Sum z without materialising a 5-D tensor: view as (1,1,Z,H*W).
        den = den.reshape(1, 1, z, h * width).sum(dim=2)     # (1,1,H*W)
        den = den.reshape(1, 1, h, width)
        # Repeat the per-cell denominator over z with Concat, not Expand:
        # Expand introduces a dynamic shape in this graph and fails the
        # static-graph and operator-hygiene gates.
        den = _t.cat([den] * z, dim=2)
        return num / (den + eps)

    def _sample_depth_weighted(self, aug_feats, sample_grid, mask,
                               depth_lut, feat_channels, num_super,
                               eps=1e-4):
        """K-super-bin depth weighting over the existing z samples.

        ``aug_feats`` is ``(N, C+K, H, W)``: image features followed by the
        predicted depth super-bin probabilities at the same feature stride.
        One GridSample samples both; the depth weight multiplies each
        (camera, z, cell) tap, then the denominator is summed over cameras and
        z per BEV cell, so the eight z taps keep their relative depth
        probability.  No scatter, no dynamic index, rank-4 ops only.
        ``depth_floor`` keeps a uniform fallback so a confident-but-wrong
        depth cannot zero a BEV cell.
        """
        import torch as _t
        sampled = bilinear_grid_sample(aug_feats, sample_grid)
        sf = sampled[:, :feat_channels]
        sp = sampled[:, feat_channels:feat_channels + num_super]
        if depth_lut is None:
            raise ValueError('depth_weighted needs a 4th LUT channel (d_z)')
        # depth_lut: (N, 1, P, W), already normalised by depth_max.
        centers = self.depth_super_centers.view(1, num_super, 1, 1)
        # abs(x) = relu(x) + relu(-x) avoids the Abs op (not on every NPU
        # allowlist); dividing by width=1/K is the same as multiplying by K,
        # so the constant Div is folded into a Mul.
        diff = depth_lut - centers
        absdiff = _t.relu(diff) + _t.relu(-diff)
        kern = _t.clamp(1.0 - absdiff * float(num_super), 0.0, 1.0)
        w = (sp * kern).sum(dim=1, keepdim=True)     # (N, 1, P, W)
        w = self.depth_floor + (1.0 - self.depth_floor) * w
        if mask is None:
            mask = self._arith_mask(sample_grid, sf)
        w = w * mask
        n = self.num_cams
        batch = int(sf.shape[0] // n)
        if batch == 1:
            num = (sf * w).sum(dim=0, keepdim=True)
            return self._depth_weighted_mean(num, w, eps=eps)
        outs = []
        for b in range(batch):
            sl = slice(b * n, (b + 1) * n)
            num = (sf[sl] * w[sl]).sum(dim=0, keepdim=True)
            outs.append(self._depth_weighted_mean(num, w[sl], eps=eps))
        return _t.cat(outs, dim=0)

    def _zfold_features(self, fused, batch):
        """P1-2: preserve z groups, kz=3 depthwise on channel blocks."""
        z = fused.reshape(batch, self.mid_channels, self.num_z,
                          self.bev_h * self.bev_w)
        folded = z.transpose(1, 2).reshape(
            batch, self.mid_channels * self.num_z, self.bev_h, self.bev_w)
        zc = self.z_fold_channels
        z_in = self.z_reduce(folded)
        zero = torch.zeros_like(z_in[:, :zc])
        prev = torch.cat([zero, z_in[:, :-zc]], dim=1)
        nxt = torch.cat([z_in[:, zc:], zero], dim=1)
        out = (self.z_conv_c(z_in) + self.z_conv_p(prev)
               + self.z_conv_n(nxt))
        out = self.z_dw(out)
        out = self.z_pointwise(out)
        return self.post_conv(out)

    @staticmethod
    def _arith_mask(flat_grid, features):
        """Validity as Abs/Clamp arithmetic, not comparisons.

        Valid taps satisfy |g| <= 1 - 1/W (feature-centre interval). With a
        sharpness of W the ramp is 0 at |g|=1 and 1 at |g|<=1-1/W, so the mask
        matches the comparison version without emitting Greater/Less/And.
        """
        feat_h, feat_w = int(features.shape[-2]), int(features.shape[-1])
        g = flat_grid
        tw = 1.0 - 1.0 / feat_w
        th = 1.0 - 1.0 / feat_h
        mx = torch.clamp(1.0 + (tw - g[..., 0:1].abs()) * feat_w, 0.0, 1.0)
        my = torch.clamp(1.0 + (th - g[..., 1:2].abs()) * feat_h, 0.0, 1.0)
        return (mx * my).permute(0, 3, 1, 2).to(features.dtype)

    def forward(self, img_feats, grid=None, img_metas=None, bev_grid=None,
                depth_logits=None, depth_gt_probs=None, depth_mix=1.0,
                **kwargs):
        if isinstance(img_feats, (list, tuple)):
            img_feats = img_feats[0]
        if grid is None:
            grid = bev_grid
        if img_feats.dim() == 5:
            batch, num_cams, channels = [int(v) for v in img_feats.shape[:3]]
            if num_cams != self.num_cams:
                raise ValueError('features have %d cameras, module expects %d'
                                 % (num_cams, self.num_cams))
            feats = img_feats.reshape(batch * num_cams, channels,
                                      img_feats.shape[-2], img_feats.shape[-1])
        elif img_feats.dim() == 4:
            feats = img_feats
            if feats.shape[0] % self.num_cams:
                raise ValueError('batch %d is not divisible by cameras %d'
                                 % (feats.shape[0], self.num_cams))
            batch = int(feats.shape[0] // self.num_cams)
        else:
            raise ValueError('img_feats must be 4-D or 5-D')

        feats = self.trans_net(feats)
        depth_aux = None
        if self.depth_feat:
            if depth_logits is None:
                raise ValueError('depth_feat=True needs depth_logits '
                                 '(B*N, bins, H, W) at the same stride')
            if tuple(depth_logits.shape[-2:]) != tuple(feats.shape[-2:]):
                raise ValueError('depth_logits spatial %r != features %r'
                                 % (tuple(depth_logits.shape[-2:]),
                                    tuple(feats.shape[-2:])))
            prob = depth_logits.softmax(dim=1)
            centers = self.depth_centers.view(1, -1, 1, 1)
            mean_d = (prob * centers).sum(dim=1, keepdim=True)
            peak = prob.max(dim=1, keepdim=True).values
            depth_aux = torch.cat([mean_d, peak], dim=1)      # (B*N, 2, H, W)
            feats = torch.cat([feats, depth_aux], dim=1)
        elif self.depth_weighted:
            if depth_logits is None:
                raise ValueError('depth_weighted=True needs depth_logits')
            if tuple(depth_logits.shape[-2:]) != tuple(feats.shape[-2:]):
                raise ValueError('depth_logits spatial %r != features %r'
                                 % (tuple(depth_logits.shape[-2:]),
                                    tuple(feats.shape[-2:])))
            n_flat = int(feats.shape[0])
            k = self.depth_super_bins
            g = self.depth_bins // k
            prob = depth_logits.softmax(dim=1)
            hh, ww = int(prob.shape[-2]), int(prob.shape[-1])
            # rank-4 grouping (N*K, G, H, W) -> sum -> (N, K, H, W); a direct
            # 5-D reshape would violate the rank <= 4 contract.
            prob = prob.reshape(n_flat * k, g, hh, ww).sum(dim=1) \
                .reshape(n_flat, k, hh, ww)
            if depth_gt_probs is not None:
                if tuple(depth_gt_probs.shape) != tuple(prob.shape):
                    raise ValueError('depth_gt_probs %r != predicted %r'
                                     % (tuple(depth_gt_probs.shape),
                                        tuple(prob.shape)))
                prob = (float(depth_mix) * prob
                        + (1.0 - float(depth_mix)) * depth_gt_probs)
            # Append K depth-super-bin channels: the SAME GridSample samples
            # features and depth probabilities at each (z, cell) tap.
            feats = torch.cat([feats, prob], dim=1)
        self.check_feature_shape(feats.shape[-2:])

        flat_grid = self.flatten_grid(grid, batch, feats.device, feats.dtype)
        p, w = int(flat_grid.shape[1]), int(flat_grid.shape[2])
        if p != self.num_z * self.bev_h or w != self.bev_w:
            raise ValueError(
                'bev_grid spatial shape %r does not match num_z*bev_h x bev_w '
                '= %r' % ((p, w), (self.num_z * self.bev_h, self.bev_w)))

        # Grid may carry a third channel (0/1 validity flag) and optionally a
        # fourth (normalised projected depth d_z for depth-weighted lifting).
        # Slicing them out keeps the sampler's grid at 2 channels and removes
        # every comparison (Greater/Less/And) from the graph.
        sample_grid = flat_grid
        mask = None
        depth_lut = None
        grid_ch = int(flat_grid.shape[-1])
        if grid_ch >= 3:
            sample_grid = flat_grid[..., 0:2]
            mask = flat_grid[..., 2:3].permute(0, 3, 1, 2)
            if grid_ch >= 4:
                depth_lut = flat_grid[..., 3:4].permute(0, 3, 1, 2)
        elif self.fusion_mode == 'masked_mean':
            mask = self._arith_mask(flat_grid, feats)
        if self.depth_weighted:
            if depth_lut is None:
                raise ValueError('depth_weighted needs a 4-channel LUT '
                                 '(x, y, valid, d_z); got %d channels' % grid_ch)
            fused = self._sample_depth_weighted(
                feats, sample_grid, mask, depth_lut, self.mid_channels,
                self.depth_super_bins, eps=self.masked_mean_eps)
        else:
            fused = self.sample_all_cameras(feats, sample_grid, mask=mask)
        if self.depth_feat:
            # Additive injection, never multiplicative: a bad depth prediction
            # at init moves nothing because depth_proj is zero-initialised.
            feat_part = fused[:, :self.mid_channels]
            aux_part = fused[:, self.mid_channels:self.mid_channels + 2]
            fused = feat_part + self.depth_proj(aux_part)
        # Explicit ints rather than flatten(2): ONNX may lower flatten to a
        # Shape -> Slice -> Concat -> Reshape chain that defeats static shapes.
        # ``sample_all_cameras`` already returns (B, C, Z*H, W); the explicit
        # 4-D reshape that used to sit here was a no-op and still cost a node.
        if self.num_z == 1:
            # num_z == 1: the tensor is already (B, C, H, W); no fold to do.
            conv = (self.height_reduction if self.height_fusion == 'learned'
                    else self.height_mean)
            return self.post_conv(conv(fused))
        if self.height_fusion == 'zfold':
            return self._zfold_features(fused, batch)

        # The sampled tensor is (B, C, Z*H, W): z lives in the *spatial* axis.
        # Viewing it as (B, C, Z, H*W) is a contiguous rank-4 reshape.
        z = fused.reshape(batch, self.mid_channels, self.num_z,
                          self.bev_h * self.bev_w)
        if self.height_fusion == 'mean':
            # Mean over the Z groups directly -- no fold into channels and no
            # unfold back. The previous version did Split(dim=2)+Concat into
            # 1024 channels and then Split(dim=1)+7 Adds+Mul to average them,
            # i.e. it folded the height axis and immediately unfolded it:
            # 18 nodes became 3 (Reshape / ReduceMean / Reshape).
            avg = z.mean(dim=2).reshape(batch, self.mid_channels,
                                        self.bev_h, self.bev_w)
            return self.post_conv(self.height_mean(avg))
        # learned fusion needs the Z*C channel layout; a transpose says that
        # directly instead of Split(dim=2) x Z + Concat.
        folded = z.transpose(1, 2).reshape(
            batch, self.mid_channels * self.num_z, self.bev_h, self.bev_w)
        return self.post_conv(self.height_reduction(folded))
