#---------------------------------------------------------------------------------------#
# NPU-friendly GSDOCC occupancy head: 2D folded, ReLU only, rank <= 4, no ConvTranspose.#
#---------------------------------------------------------------------------------------#
"""2D folded occupancy head replacing the public ``DecoupleOccHead``.

The public head (``gsdocc/heads/decouple_occ_head.py``) runs on 5D voxels
``(B, C, H, W, D)`` and uses ``nn.ConvTranspose3d`` / ``nn.Conv3d`` / a 3D
``UniRepLKNetBlock`` with ``GELU`` + ``GRN`` (``ReduceL2``). None of those are
NPU-native. This head keeps the same *task* (geometric-semantic disentangled
occupancy) but expresses it entirely with 2D convs:

* geometric occupancy prior: ``Conv2d -> (B, Dz, H, W)``, sigmoid;
* semantic occupancy logits: ``Conv2d -> (B, num_cls*Dz, H, W)`` (class-major);
* 4D gating: ``sem * geo.repeat(num_cls)`` -- no 5D unsqueeze/permute.

Resolution is restored with a **nearest upsample + 3x3 conv**, not a
``ConvTranspose2d``. FlashOCC's experience and the MCT report both note that
``ConvTranspose2d + BN`` folding is far less numerically stable than
``Conv2d + BN`` (atol 1e-3 vs 1e-5), so this head avoids the operator entirely.

The exported graph output is rank-4 ``(B, num_cls*Dz, H, W)``. The loss reshapes
it to ``(B, num_cls, H, W, Dz)`` in loss code only. Structural rewrite: retrain.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner import BaseModule, force_fp32
from mmdet3d.models import HEADS
from ..losses import lovasz_softmax, CustomFocalLoss
from ..losses import nusc_class_frequencies
from ..losses import geo_scal_loss, sem_scal_loss, CE_ssc_loss

from ..modules.common import _conv, _conv_bn_relu


@HEADS.register_module()
class HardwareFriendlyDecoupleOccHead(BaseModule):
    """2D-folded geometric-semantic decoupled occupancy head.

    Args:
        in_channel (int): BEV feature channels.
        out_channel (int): Number of semantic classes.
        Dz (int): Number of height layers folded into the channel axis.
        mid_channel (int | None): Hidden width; defaults to ``in_channel // 2``.
        final_occ_size (tuple[int]): ``(H, W, D)`` of the target occupancy.
        upsample_scale (int): Nearest-upsample factor restoring resolution.
        balance_cls_weight (bool): Class-frequency balanced CE weights.
        use_focal_loss (bool): Focal loss instead of cross-entropy.
        loss_weight_cfg (dict | None): Loss weight overrides.
    """

    def __init__(self,
                 in_channel,
                 out_channel,
                 Dz=16,
                 mid_channel=None,
                 final_occ_size=(200, 200, 16),
                 upsample_scale=2,
                 # --- layout of the head (lowres 2D folded) ---
                 head_variant='lowres',
                 refine_3x3=True,
                 use_z_mix=True,
                 z_mix_level='feature',
                 z_feat_per_layer=8,
                 geo_loss_weight=0.0,
                 balance_cls_weight=True,
                 class_weight_mode='counts_log',
                 class_frequencies=None,
                 use_focal_loss=False,
                 focal_form='softmax',
                 focal_center_weight=False,
                 gate_mode='logit',
                 free_index=17,
                 surface_loss_weight=0.0,
                 loss_weight_cfg=None):
        super().__init__()
        self.in_channel = int(in_channel)
        self.out_channel = int(out_channel)
        self.Dz = int(Dz)
        self.mid_channel = int(mid_channel or self.in_channel // 2)
        self.final_occ_size = tuple(int(v) for v in final_occ_size)
        self.upsample_scale = int(upsample_scale)
        self.use_focal_loss = use_focal_loss
        # RayIoU depends on the *first hit* along a ray, i.e. on surface voxels.
        # A dense CE spread over the whole volume under-weights them, so this
        # optional term adds CE on the GT surface shell only. 0 disables it.
        self.surface_loss_weight = float(surface_loss_weight)
        self.free_index = int(free_index)

        if loss_weight_cfg is None:
            self.loss_weight_cfg = {
                'loss_voxel_ce_weight': 1.0,
                'loss_voxel_sem_scal_weight': 1.0,
                'loss_voxel_geo_scal_weight': 1.0,
                'loss_voxel_lovasz_weight': 1.0,
            }
        else:
            self.loss_weight_cfg = loss_weight_cfg
        self.loss_voxel_ce_weight = self.loss_weight_cfg.get(
            'loss_voxel_ce_weight', 1.0)
        self.loss_voxel_sem_scal_weight = self.loss_weight_cfg.get(
            'loss_voxel_sem_scal_weight', 1.0)
        self.loss_voxel_geo_scal_weight = self.loss_weight_cfg.get(
            'loss_voxel_geo_scal_weight', 1.0)
        self.loss_voxel_lovasz_weight = self.loss_weight_cfg.get(
            'loss_voxel_lovasz_weight', 1.0)

        self.focal_form = str(focal_form)
        self.focal_center_weight = bool(focal_center_weight)
        if self.use_focal_loss:
            self.focal_loss = CustomFocalLoss(
                loss_weight=1.0, form=self.focal_form,
                center_weight=self.focal_center_weight)

        self.head_variant = str(head_variant)
        self.refine_3x3 = bool(refine_3x3)
        self.use_z_mix = bool(use_z_mix)
        self.z_mix_level = str(z_mix_level)
        self.geo_loss_weight = float(geo_loss_weight)
        self.gate_mode = str(gate_mode)
        if self.gate_mode not in ('logit', 'feature'):
            raise ValueError("gate_mode must be 'logit' or 'feature', got %r"
                             % (self.gate_mode,))
        if self.head_variant not in ('lowres', 'high'):
            raise ValueError('head_variant must be "lowres" or "high", got %r'
                             % (self.head_variant,))

        # 1x1 channel reduction on the input BEV map.
        self.deblock = nn.Sequential(
            _conv(self.in_channel, self.mid_channel, 1),
            nn.BatchNorm2d(self.mid_channel),
            nn.ReLU(inplace=True))

        if self.head_variant == 'lowres':
            # Mixing happens at the feature resolution (100x100); the output
            # resolution (200x200) only carries 1x1 projections. Doing 3x3 on a
            # nearest-upsampled field cannot recover detail and was 28% of the
            # whole network's MACs: 25.89 -> ~6.3 GMAC for the head.
            self.mix = _conv_bn_relu(self.mid_channel, self.mid_channel, 3)
            # SPPF moved to SimpleBackbone's stride-4 stage: same receptive
            # field, 16x less area, and it is shared with the FPN.
            # Optional single 3x3 at output resolution ("改法 B"): keeps some
            # neighbourhood smoothing at the cost of ~2.95 GMAC.
            self.refine = (_conv_bn_relu(self.mid_channel, self.mid_channel, 3)
                           if self.refine_3x3 else nn.Identity())
            self.geo_head = _conv(self.mid_channel, self.Dz, 1, bias=True)
            if self.z_mix_level not in ('feature', 'logit', 'none'):
                raise ValueError('z_mix_level must be feature/logit/none, got %r'
                                 % (z_mix_level,))
            if self.z_mix_level == 'feature':
                # Mix at the FEATURE level: a shared 1x1 lifts the BEV feature to
                # Dz*k per-height features, a grouped 1x1 (groups=Dz) lets the
                # 16 layers talk, and only the final 1x1 produces class logits.
                # Same cost as the old logit-level path (0.33+0.04+1.47 vs
                # 1.47+0.37) but the mixing happens before the classifier.
                k = int(z_feat_per_layer)
                self.z_feat = _conv_bn_relu(self.mid_channel, self.Dz * k, 1)
                # z_feat is built even when ``use_z_mix`` is False: that keeps
                # the ablation a pure on/off of the *mixing* rather than a
                # different architecture (64 vs 128 channels into the classifier).
                self.z_mix = (nn.Conv2d(self.Dz * k, self.Dz * k, 1,
                                        groups=self.Dz, bias=True)
                              if use_z_mix else None)
                if self.z_mix is not None:
                    nn.init.zeros_(self.z_mix.weight)
                    nn.init.zeros_(self.z_mix.bias)
                self.sem_head = _conv(self.Dz * k,
                                      self.out_channel * self.Dz, 1, bias=True)
            else:
                self.sem_head = _conv(self.mid_channel,
                                      self.out_channel * self.Dz, 1, bias=True)
            # Logit-level arm only (kept for A/B). The feature-level arm built
            # its own z_mix above; an unconditional assignment here would
            # overwrite it with the wrong shape.
            if self.use_z_mix and self.z_mix_level == 'logit':
                self.z_mix = nn.Conv2d(self.out_channel * self.Dz,
                                       self.out_channel * self.Dz, 1,
                                       groups=self.out_channel, bias=True)
                nn.init.zeros_(self.z_mix.weight)
                nn.init.zeros_(self.z_mix.bias)
            elif self.z_mix_level != 'feature':
                self.z_mix = None
        else:
            # Legacy 'high' layout: every 3x3 at 200x200.
            self.upsample = nn.Sequential(
                _conv_bn_relu(self.mid_channel, self.mid_channel, 3))
            self.geo_occ_conv = nn.Sequential(
                _conv_bn_relu(self.mid_channel, self.mid_channel, 3),
                _conv(self.mid_channel, self.Dz, 3, padding=1))
            self.semantic_occ_conv = nn.Sequential(
                _conv_bn_relu(self.mid_channel, self.mid_channel, 3),
                _conv(self.mid_channel, self.out_channel * self.Dz, 3, padding=1))
            self.z_mix = (nn.Conv2d(self.out_channel * self.Dz,
                                    self.out_channel * self.Dz, 1,
                                    groups=self.out_channel, bias=True)
                          if self.use_z_mix else None)
            if self.z_mix is not None:
                nn.init.zeros_(self.z_mix.weight)
                nn.init.zeros_(self.z_mix.bias)

        if self.gate_mode == 'feature':
            # P2 NPU-only feature-level gate: 1x1 maps the Dz geometry logits to
            # BEV feature channels; multiply the feature map before the class
            # classifier (no 5D/voxel branch, still rank-4 static).
            self.geo_to_feat = _conv(self.Dz, self.mid_channel, 1, bias=True)

        # ``counts_log`` is the SSC formula, kept as the default so existing runs
        # reproduce. It is *not* inverse-frequency: the counts span ~12,000x but
        # the resulting weights span only 0.047-0.084 (1.8x). ``inverse_freq`` is
        # the actual balancing option, clipped so a rare class cannot dominate.
        #
        # ``class_frequencies`` comes from the dataset actually being trained on
        # (the trainer scans GT and passes it). The nuScenes table is only the
        # fallback for export/random-weight graphs, where the loss never runs.
        mode = 'none' if not balance_cls_weight else str(class_weight_mode)
        self.class_weight_mode = mode
        if class_frequencies is None:
            freq = np.asarray(nusc_class_frequencies, dtype=np.float64)
            self.class_freq_source = 'nuscenes'
        else:
            freq = np.asarray(class_frequencies, dtype=np.float64).reshape(-1)
            if freq.size != self.out_channel:
                raise ValueError('class_frequencies has %d entries, expected %d'
                                 % (freq.size, self.out_channel))
            self.class_freq_source = 'dataset'
        if mode == 'counts_log':
            # unchanged from the original SSC formula: absolute values
            # (0.047-0.084), so runs stay comparable with earlier checkpoints
            weights = 1.0 / np.log(freq + 0.001)
        elif mode == 'inverse_freq':
            p_c = freq / freq.sum()
            weights = 1.0 / np.clip(p_c, 1e-6, None)
            weights = np.clip(weights / weights.mean(), 0.1, 10.0)
        elif mode == 'none':
            weights = np.ones(self.out_channel)
        else:
            raise ValueError('class_weight_mode must be counts_log / inverse_freq '
                             '/ none, got %r' % (class_weight_mode,))
        weights = torch.from_numpy(weights.astype(np.float32))
        self.register_buffer('class_weights', weights)
        # Class names live in the config only. The head used to keep a second
        # copy (``nusc_class_names``, 17 entries + an implied 'free'), which was
        # never read and could drift from the config's 18-entry list.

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
        # After the generic loop, so kaiming cannot undo it: the cross-height
        # mixing must start as an exact no-op.
        if self.head_variant == 'lowres' and self.use_z_mix:
            nn.init.zeros_(self.z_mix.weight)
            nn.init.zeros_(self.z_mix.bias)

    def forward(self, bev_feats, return_aux=False, **kwargs):
        """Return rank-4 occupancy logits ``(B, num_cls*Dz, H, W)``.

        ``return_aux=True`` also returns the geometric logits, which the head's
        own loss supervises directly (the branch otherwise only receives
        gradient through the multiplicative gate and drifts to a constant).
        """
        x = self.deblock(bev_feats)
        if self.head_variant == 'lowres':
            x = self.mix(x)
            if self.upsample_scale > 1:
                x = F.interpolate(x, scale_factor=float(self.upsample_scale),
                                  mode='nearest')
            x = self.refine(x)
            geo_logits = self.geo_head(x)
            if self.gate_mode == 'feature':
                x = x * torch.sigmoid(self.geo_to_feat(geo_logits))
            if self.z_mix_level == 'feature':
                # Feature-level: the 16 layers mix as features (z_feat -> grouped
                # 1x1) before the classifier sees them, so the model has exactly
                # one cross-height mechanism (arm C, replacing the logit arm).
                f = self.z_feat(x)
                if self.z_mix is not None:
                    f = f + self.z_mix(f)
                sem = self.sem_head(f)
            elif self.use_z_mix and self.z_mix_level == 'logit':
                sem = self.sem_head(x)
                sem = sem + self.z_mix(sem)
            else:
                sem = self.sem_head(x)
        else:
            if self.upsample_scale > 1:
                x = F.interpolate(x, scale_factor=float(self.upsample_scale),
                                  mode='nearest')
            x = self.upsample(x)
            geo_logits = self.geo_occ_conv(x)
            if self.gate_mode == 'feature':
                x = x * torch.sigmoid(self.geo_to_feat(geo_logits))
            sem = self.semantic_occ_conv(x)
            if self.z_mix is not None:
                sem = sem + self.z_mix(sem)

        if self.gate_mode == 'feature':
            # Geometry already gated the semantic feature path; class logits
            # are the output (feature-level gate semantics, rank-4).
            occ = sem
        else:
            geo = geo_logits.sigmoid()                  # (B, Dz, H', W')
            # Public GSD-OCC form: sem[k = cls*Dz + d] *= geo[d]. ``cat`` of C
            # copies lowers to one Concat; ``repeat`` would lower to
            # ConstantOfShape/Expand/Tile, and ConstantOfShape is the risky one on
            # a fixed-point compiler.
            gate = torch.cat([geo] * self.out_channel, dim=1)
            occ = sem * gate
        if return_aux:
            return occ, geo_logits
        return occ

    def _to_5d(self, occ):
        b = int(occ.shape[0])
        return occ.view(b, self.out_channel, self.Dz,
                        occ.shape[2], occ.shape[3]).permute(
                            0, 1, 3, 4, 2).contiguous()

    @force_fp32()
    def forward_train(self, bev_feats, gt_occupancy=None, **kwargs):
        occ, geo_logits = self.forward(bev_feats, return_aux=True)
        return self.loss(self._to_5d(occ), gt_occupancy,
                         geo_logits=geo_logits)

    @force_fp32()
    def loss_voxel(self, output_voxels, target_voxels, tag, geo_logits=None):
        B, C, H, W, D = output_voxels.shape
        # No NaN asserts here: each one forced a full reduction + a device sync
        # every step, and ``assert`` disappears under ``python -O`` anyway. The
        # training loop does the explicit check once per step:
        #     if not torch.isfinite(step_loss): raise SystemExit(...)

        loss_dict = {}
        class_weights = self.class_weights.type_as(output_voxels)
        if self.use_focal_loss:
            loss_dict['loss_voxel_ce_%s' % tag] = (
                self.loss_voxel_ce_weight * self.focal_loss(
                    output_voxels, target_voxels, class_weights,
                    ignore_index=255))
        else:
            loss_dict['loss_voxel_ce_%s' % tag] = (
                self.loss_voxel_ce_weight * CE_ssc_loss(
                    output_voxels, target_voxels, class_weights,
                    ignore_index=255))
        loss_dict['loss_voxel_sem_scal_%s' % tag] = (
            self.loss_voxel_sem_scal_weight * sem_scal_loss(
                output_voxels, target_voxels))
        loss_dict['loss_voxel_geo_scal_%s' % tag] = (
            self.loss_voxel_geo_scal_weight * geo_scal_loss(
                output_voxels, target_voxels, free_index=17, is_geo_pred=False))
        loss_dict['loss_voxel_lovasz_%s' % tag] = (
            self.loss_voxel_lovasz_weight * lovasz_softmax(
                torch.softmax(output_voxels, dim=1), target_voxels,
                ignore=255))

        if self.geo_loss_weight > 0 and geo_logits is not None:
            loss_dict['loss_voxel_geo_bce_%s' % tag] = (
                self.geo_loss_weight * self._geo_bce(geo_logits,
                                                     target_voxels))

        if self.surface_loss_weight > 0:
            loss_dict['loss_voxel_surface_%s' % tag] = (
                self.surface_loss_weight
                * self._surface_ce(output_voxels, target_voxels))
        return loss_dict

    def _surface_ce(self, output_voxels, target_voxels):
        """CE restricted to GT surface voxels (occupied with a free neighbour).

        This is the differentiable signal aligned with RayIoU: ray metrics only
        look at the first occupied voxel, so the shell is what decides them.
        """
        occupied = (target_voxels != self.free_index) \
            & (target_voxels != 255)
        free = (target_voxels == self.free_index)
        # 3x3x3 neighbourhood of free space, without max_pool3d: 3-D pooling has
        # no MPS kernel and would silently fall back to CPU. A max filter over a
        # box is separable, so one 1-D dilation per axis equals the 3x3x3 cube --
        # six axis shifts would only cover a cross, not the 26-neighbourhood.
        nb_free = free
        for axis in range(1, 4):
            cur = nb_free
            nxt = cur.clone()
            lo = [slice(None)] * 4
            hi = [slice(None)] * 4
            lo[axis] = slice(1, None)
            hi[axis] = slice(None, -1)
            nxt[tuple(lo)] |= cur[tuple(hi)]
            nxt[tuple(hi)] |= cur[tuple(lo)]
            nb_free = nxt
        surface = occupied & nb_free
        if not bool(surface.any()):
            return output_voxels.sum() * 0.0
        logits = output_voxels.permute(0, 2, 3, 4, 1).reshape(
            -1, self.out_channel)
        targets = target_voxels.reshape(-1)
        ce = F.cross_entropy(logits, targets, reduction='none',
                             ignore_index=255)
        ce = ce.view(target_voxels.shape)
        return ce[surface].mean()

    @force_fp32()
    def loss(self, output_voxels, target_voxels, geo_logits=None, **kwargs):
        target_voxels = target_voxels.long()
        return self.loss_voxel(output_voxels, target_voxels, tag='c_0',
                               geo_logits=geo_logits)

    def _geo_bce(self, geo_logits, target_voxels):
        """Binary CE on "is this (x,y,d) occupied", for the geometric branch.

        Without this term the branch's only gradient comes through the gate, and
        it collapses to a constant (measured 0.9937 +- 0.029 after 120 steps).
        """
        t = target_voxels.permute(0, 3, 1, 2).float()      # (B, Dz, H, W)
        valid = (t != 255).float()
        occ = ((t != 255) & (t != self.free_index)).float()
        bce = F.binary_cross_entropy_with_logits(geo_logits, occ,
                                                 reduction='none') * valid
        return bce.sum() / valid.sum().clamp(min=1.0)
