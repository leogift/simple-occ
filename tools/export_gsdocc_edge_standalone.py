#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Standalone ONNX export for the GSDOCC edge package (no mmdet3d / mmcv install).       #
#---------------------------------------------------------------------------------------#
"""Export ``img + bev_grid -> occ logits`` from the real edge modules.

The edge modules live inside ``mmdet3d`` and normally import mmcv / the mmdet3d
registry. That stack (mmcv 1.x + mmdet3d 1.0.0rc4 + compiled CUDA ops) does not
install on a plain CPU box. This script stubs the registry and mmcv, then loads
the *actual* source files by path, so the exported graph is the real module graph,
not a reimplementation.

Graph (``--grid-input``, default)::

    img       (1, 6, 3, 256, 704)
    bev_grid  (6, 800, 100, 3)          # x, y, valid-flag (masked_mean)
    -> RegNet_X_800MF -> SingleScaleFPN
    -> ConstantSimpleBEV (native GridSample)
    -> HardwareFriendlyDecoupleOccHead
    -> occ_logits (1, 288, 200, 200)    # num_cls*Dz = 18*16

Weights: without ``--checkpoint`` the model is **randomly initialised**. The graph
is correct but the numbers are not trained; ``--allow-random-weights`` is required
so a random-weight artifact cannot be produced by accident.
"""
import argparse
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Project code lives under projects/gsdocc_edge (mirrors projects/lanesegnet);
# the upstream mmdet3d tree is not modified.
EDGE = os.path.join(ROOT, 'projects', 'gsdocc_edge')


# --------------------------------------------------------------------------- #
# Registry / mmcv stubs so the real source files import without the ML stack.
# --------------------------------------------------------------------------- #
class _Registry:
    def __init__(self, name):
        self.name = name

    def register_module(self, name=None):
        def _deco(cls):
            return cls
        if callable(name):            # used as @REG.register_module
            cls, name = name, None
            return cls
        return _deco

    def build(self, cfg):             # pragma: no cover - not used here
        raise NotImplementedError


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def _pkg(name, path):
    m = types.ModuleType(name)
    m.__path__ = [str(path)]
    m.__package__ = name
    sys.modules[name] = m
    return m


def install_stubs():
    # mmcv.runner: BaseModule / force_fp32
    def force_fp32(*a, **k):
        if a and callable(a[0]) and not k:
            return a[0]
        return lambda fn: fn

    m150 = _stub('mmcv')
    m150.__path__ = []
    _stub('mmcv.runner', BaseModule=nn.Module, force_fp32=force_fp32,
          auto_fp16=lambda *a, **k: (lambda fn: fn))
    _stub('mmcv.cnn')
    _stub('mmcv.utils')

    # mmcv.ops.sigmoid_focal_loss: the occ loss package imports it at module
    # scope, so it must exist even when only the loss (not training) is used.
    import torch.nn.functional as _F

    def _sigmoid_focal_loss(pred, target, gamma=2.0, alpha=0.25, weight=None,
                            reduction='mean', avg_factor=None):
        pred_sigmoid = pred.sigmoid()
        target = target.type_as(pred)
        pt = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target)
        focal_weight = (alpha * target + (1 - alpha) * (1 - target)) \
            * pt.pow(gamma)
        loss = _F.binary_cross_entropy_with_logits(
            pred, target, reduction='none') * focal_weight
        if weight is not None:
            loss = loss * weight
        if reduction == 'mean':
            if avg_factor is None:
                avg_factor = max(float(target.eq(1).sum()), 1.0)
            loss = loss.sum() / max(float(avg_factor), 1.0)
        elif reduction == 'sum':
            loss = loss.sum()
        return loss

    _stub('mmcv.ops', sigmoid_focal_loss=_sigmoid_focal_loss)

    # mmdet.models surface used by the loss files.
    def _weight_reduce_loss(loss, weight=None, reduction='mean',
                            avg_factor=None):
        if weight is not None:
            loss = loss * weight
        if reduction == 'mean':
            loss = loss.sum() / max(float(avg_factor if avg_factor is not None
                                          else max(loss.numel(), 1)), 1.0)
        elif reduction == 'sum':
            loss = loss.sum()
        return loss

    _pkg('mmdet', os.path.join(ROOT, 'mmdet'))
    _pkg('mmdet.models', os.path.join(ROOT, 'mmdet', 'models'))
    _stub('mmdet.models.builder', LOSSES=_Registry('losses'),
          BACKBONES=_Registry('backbones'), NECKS=_Registry('necks'),
          HEADS=_Registry('heads'), DETECTORS=_Registry('detectors'))
    _pkg('mmdet.models.losses', os.path.join(ROOT, 'mmdet', 'models', 'losses'))
    _stub('mmdet.models.losses.utils',
          weight_reduce_loss=_weight_reduce_loss)

    # The standalone path does not require mmdet3d; the stubs only
    # need to exist so `from mmdet3d.models import NECKS` resolves -- they never
    # read a file from the path below.
    _pkg('mmdet3d', '<installed-mmdet3d>')
    _pkg('mmdet3d.models', '<installed-mmdet3d>/models')
    sys.modules['mmdet3d.models'].BACKBONES = _Registry('backbones')
    sys.modules['mmdet3d.models'].NECKS = _Registry('necks')
    sys.modules['mmdet3d.models'].HEADS = _Registry('heads')

    # Dataset pipeline packages: ``datasets/__init__.py`` imports mmcv, so the
    # subpackages are stubbed by path. This lets tools import the real
    # ``BuildBEVGrid`` / ``build_lidar2img`` without the full stack.
    _pkg('mmdet3d.datasets', '<installed-mmdet3d>/datasets')
    sys.modules['mmdet3d.datasets'].PIPELINES = _Registry('pipelines')
    _pkg('mmdet3d.datasets.pipelines', '<installed-mmdet3d>/datasets/pipelines')

    # Project packages, stubbed by path so importing a leaf does not run
    # ``projects/gsdocc_edge/__init__.py`` (which imports the detector, which
    # needs the full mmdet3d stack).
    _pkg('projects', os.path.join(ROOT, 'projects'))
    _pkg('projects.gsdocc_edge', EDGE)
    _pkg('projects.gsdocc_edge.utils', os.path.join(EDGE, 'utils'))
    _pkg('projects.gsdocc_edge.datasets', os.path.join(EDGE, 'datasets'))
    _pkg('projects.gsdocc_edge.datasets.pipelines',
         os.path.join(EDGE, 'datasets', 'pipelines'))
    _pkg('projects.gsdocc_edge.models', os.path.join(EDGE, 'models'))
    # `modules` is NOT stubbed: its __init__ re-exports the shared helpers in
    # modules/common.py, and `from ..modules.common import ...` needs the real
    # package. Everything it imports is stubbed, so it loads for real.
    for sub in ('backbones', 'necks', 'heads', 'detectors'):
        _pkg('projects.gsdocc_edge.models.' + sub,
             os.path.join(EDGE, 'models', sub))

    # The numpy LUT baker is real (numpy only) and is also reachable as an
    # attribute of the stubbed utils package, which is how the pipeline imports
    # it (``from ...utils import bev_grid``).
    import importlib
    bg = importlib.import_module('projects.gsdocc_edge.utils.bev_grid')
    sys.modules['projects.gsdocc_edge.utils'].bev_grid = bg

    # NOTE: the real ``losses`` package is imported by the head and must NOT be
    # stubbed -- a stand-in returns 0.0 for every loss, which silently makes
    # training look converged. Its modules import ``mmcv.ops`` and
    # ``mmdet.models.*``, both stubbed above, so it loads for real.
    importlib.import_module('projects.gsdocc_edge.models.losses')


def import_edge():
    """Return the classes the exporter wires together.

    Order: image backbone, image neck, BEV constructor, occupancy head,
    BEV backbone, BEV fpn. The BEV backbone/fpn pair is SimpleBackbone +
    SingleScaleFPN (YOLOX CSP style); the image neck reuses the same FPN class.
    """
    from projects.gsdocc_edge.models.backbones.torchvision_regnet import (
        TorchvisionRegNet)
    from projects.gsdocc_edge.models.backbones.simple_backbone import (
        SimpleBackbone)
    from projects.gsdocc_edge.models.necks.single_scale_fpn import (
        SingleScaleFPN)
    from projects.gsdocc_edge.models.modules.constant_bev import (
        ConstantSimpleBEV)
    from projects.gsdocc_edge.models.heads.decouple_occ_head import (
        HardwareFriendlyDecoupleOccHead)
    from projects.gsdocc_edge.models.modules.depth_head import DepthHead
    return (TorchvisionRegNet, SingleScaleFPN, ConstantSimpleBEV,
            HardwareFriendlyDecoupleOccHead, SimpleBackbone, SingleScaleFPN,
            DepthHead)


# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #
CAM_NAMES = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')


def build_edge_model(num_cams=6, img_h=256, img_w=704, bev_h=100, bev_w=100,
                     num_z=8, ch=256, num_cls=18, dz=16, sampler='grid',
                     grid_input=True, use_sppf=False,
                     pretrained=False, use_bev_fpn=False,
                     bev_channels=(128, 256, 512), bev_depth=1,
                     bev_expansion=0.5,
                     head_variant='lowres', refine_3x3=True, use_z_mix=True,
                     use_focal_loss=False, class_weight_mode='counts_log',
                     class_frequencies=None,
                     height_fusion='learned', z_mix_level='feature',
                     z_feat_per_layer=8, temporal_frames=1,
                     fusion_mode='max',
                     use_depth_feat=False, use_depth_weighted=False,
                     depth_super_bins=8, depth_floor=0.1,
                     z_fold_channels=16,
                     focal_form='softmax', focal_center_weight=False,
                     gate_mode='logit',
                     depth_bins=80, depth_min=2.0, depth_max=42.0):
    (TorchvisionRegNet, SingleScaleFPN, ConstantSimpleBEV, Head,
     BevBackbone, BevFPN, DepthHead) = import_edge()

    backbone = TorchvisionRegNet(arch='regnet_x_800mf', out_indices=(1, 2, 3),
                                 pretrained=pretrained).eval()
    # ``shortcut`` must follow the config: with False the CSP bottleneck has no
    # residual, which changes the graph (fewer Add nodes) and the weights the
    # block can learn. Defaults to False because that is what the edge config
    # sets for both the image neck and the BEV FPN.
    neck = SingleScaleFPN(in_channels=[128, 288, 672], out_channel=ch).eval()
    bev = ConstantSimpleBEV(num_cams=num_cams, num_z=num_z, in_channels=ch,
                            out_channels=ch, mid_channels=128, bev_h=bev_h,
                            bev_w=bev_w, input_size=(img_h, img_w), stride=8,
                            cam_names=CAM_NAMES, fusion_mode=fusion_mode,
                            sampler=sampler,
                            height_fusion=height_fusion,
                            depth_feat=use_depth_feat,
                            depth_weighted=use_depth_weighted,
                            depth_super_bins=depth_super_bins,
                            depth_floor=depth_floor,
                            z_fold_channels=z_fold_channels,
                            depth_bins=depth_bins,
                            depth_min=depth_min, depth_max=depth_max)
    head = Head(in_channel=ch, out_channel=num_cls, Dz=dz, mid_channel=ch // 2,
                final_occ_size=(bev_h * 2, bev_w * 2, dz), upsample_scale=2,
                head_variant=head_variant,
                refine_3x3=refine_3x3, use_z_mix=use_z_mix,
                use_focal_loss=use_focal_loss,
                focal_form=focal_form,
                focal_center_weight=focal_center_weight,
                gate_mode=gate_mode,
                class_weight_mode=class_weight_mode,
                class_frequencies=class_frequencies,
                z_mix_level=z_mix_level,
                z_feat_per_layer=z_feat_per_layer).eval()

    # SimpleBackbone -> stride 1/2/4; SingleScaleFPN fuses back to stride 1.
    # ``use_sppf`` applies at the stride-4 stage (was inside the head).
    if use_bev_fpn:
        bev_backbone = BevBackbone(
            in_channel=ch, out_channels=tuple(bev_channels),
            csp_depths=(bev_depth,) * 3,
            csp_expansion=bev_expansion, use_sppf=use_sppf).eval()
        bev_fpn = BevFPN(in_channels=tuple(bev_channels), out_channel=ch).eval()
    else:
        bev_backbone, bev_fpn = None, None

    class EdgeNet(nn.Module):
        def __init__(self):
            super().__init__()
            # 2-frame temporal: fuse the previous BEV into the current one with a
            # 1x1 over 2C channels. The warp that aligns prev into the current
            # ego frame is the RUNTIME's job (documented in the manifest) -- it
            # is a data transform like the BEV LUT, and keeping it out of the
            # graph keeps the graph static and rank-4.
            self.temporal = int(temporal_frames) > 1
            if self.temporal:
                self.bev_fuse = nn.Conv2d(2 * ch, ch, 1, bias=True)
                nn.init.zeros_(self.bev_fuse.weight)
                nn.init.zeros_(self.bev_fuse.bias)
            self.backbone = backbone
            self.neck = neck
            self.bev = bev
            self.bev_backbone = bev_backbone
            self.bev_fpn = bev_fpn
            self.head = head
            # Depth-conditioned lifting needs the depth logits at inference, so
            # the head is part of the graph when use_depth_feat is on.
            self.depth_head = (DepthHead(ch, num_bins=depth_bins,
                                         min_depth=depth_min,
                                         max_depth=depth_max,
                                         num_cams=num_cams,
                                         cam_aware=use_depth_weighted)
                               if (use_depth_feat or use_depth_weighted) else None)

        @torch.no_grad()
        def deploy_fuse(self):
            self.eval()
            self.bev.deploy_fuse()
            from projects.gsdocc_edge.utils.deploy_fuse import deploy_fuse
            return deploy_fuse(self, inplace=True)

        def encode_bev(self, img, bev_grid, prev_bev=None,
                       return_img_feats=False,
                       depth_gt_probs=None, depth_mix=1.0):
            """Image -> BEV feature (everything before the head).

            Split out so the streaming trainer can produce the next frame's
            ``prev_bev`` with one forward pass instead of a second full model
            call (which would also run the head for nothing).
            """
            if img.dim() == 5:
                b, n, c, h, w = [int(v) for v in img.shape]
                flat = img.reshape(b * n, c, h, w)
            else:
                flat = img
            feats = self.backbone(flat)
            feats = self.neck(list(feats))
            depth_logits = (self.depth_head(feats[0])
                            if self.depth_head is not None else None)
            bev_feat = self.bev(feats[0], bev_grid=bev_grid,
                                depth_logits=depth_logits,
                                depth_gt_probs=depth_gt_probs,
                                depth_mix=depth_mix)
            if self.temporal:
                if prev_bev is None:
                    prev_bev = torch.zeros_like(bev_feat)
                bev_feat = bev_feat + self.bev_fuse(
                    torch.cat([bev_feat, prev_bev], dim=1))
            if self.bev_backbone is not None:
                levels = self.bev_backbone(bev_feat)
                bev_feat = self.bev_fpn(list(levels))[0] \
                    if self.bev_fpn is not None else levels[0]
            if return_img_feats:
                return bev_feat, feats[0]
            return bev_feat

        def forward(self, img, bev_grid, prev_bev=None, return_aux=False,
                    return_feats=False, return_bev=False,
                    depth_gt_probs=None, depth_mix=1.0):
            # 4-D (N, C, H, W) input keeps every graph input at rank <= 4 (the
            # HTP hard limit). A 5-D (B, N, C, H, W) input is also accepted.
            if return_feats:
                bev_feat, img_feats = self.encode_bev(
                    img, bev_grid, prev_bev, return_img_feats=True,
                    depth_gt_probs=depth_gt_probs, depth_mix=depth_mix)
            else:
                bev_feat = self.encode_bev(img, bev_grid, prev_bev,
                                           depth_gt_probs=depth_gt_probs,
                                           depth_mix=depth_mix)
            out = self.head(bev_feat, return_aux=return_aux)
            if return_bev:
                # B1: the streaming contract. The runtime feeds this tensor back
                # as next frame's prev_bev; without it a 2-frame model cannot be
                # deployed at all.
                return out, bev_feat
            return (out, img_feats) if return_feats else out

    net = EdgeNet().eval()
    if not grid_input:
        raise SystemExit('standalone exporter currently ships the two-input '
                         'graph; use --grid-input')
    return net


def synth_ring_grid(num_cams=6, bev_h=100, bev_w=100, num_z=8, img_h=256,
                    img_w=704, pc_range=(-40, -40, -1, 40, 40, 5.4),
                    stride=8, include_depth=False, depth_scale=42.0):
    """A plausible 6-camera ring rig so the traced grid is not degenerate.

    Not a real calibration -- it only produces in-range taps so the graph traces
    with realistic shapes. Replace with a bake from real ``lidar2img``.
    """
    from projects.gsdocc_edge.utils import bev_grid as bg

    f = 250.0
    K = np.array([[f, 0, img_w / 2.0, 0],
                  [0, f, img_h / 2.0, 0],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]], dtype=np.float64)
    l2i = []
    for i in range(num_cams):
        yaw = np.deg2rad(60.0 * i)
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0],
                       [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        # camera looks along +x of the ego after yaw; camera frame z is forward
        Rt = np.eye(4)
        Rt[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
                              dtype=np.float64)
        l2i.append(K @ Rt @ np.linalg.inv(Rz))
    payload = bg.build_constant_grid(
        pc_range=list(pc_range), bev_h=bev_h, bev_w=bev_w, num_z=num_z,
        lidar2img=np.asarray(l2i), input_size=(img_h, img_w), stride=stride,
        cam_names=list(CAM_NAMES), half_pixel='exact', include_valid=True,
        include_depth=include_depth, depth_scale=depth_scale)
    return payload


def run_export(argv=None):
    """Run the full export. Returns a result dict (also usable by the pipeline)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'work_dirs', 'gsdocc_edge', 'gsdocc_edge_two_input.onnx'))
    ap.add_argument('--opset', type=int, default=16,
                    help='GridSample needs opset>=16')
    ap.add_argument('--sampler', default='grid', choices=('grid', 'gather'))
    ap.add_argument('--fusion-mode', default='max',
                    choices=('max', 'sum', 'masked_mean'),
                    help='multi-camera fusion in ConstantSimpleBEV')
    ap.add_argument('--ch', type=int, default=256,
                    help='BEV/neck width; must match _dim_ in the config '
                         '(the config currently uses 128)')
    ap.add_argument('--sppf', action='store_true',
                    help='insert the YOLOv5 SPPF block in the occupancy head '
                         '(receptive field 3*k-2)')
    ap.add_argument('--head-variant', default='lowres',
                    choices=('lowres', 'high'),
                    help='lowres: 3x3 mixing at feature resolution, 1x1 at '
                         'output resolution (the report\'s P0-1); high: legacy, '
                         'every 3x3 at output resolution')
    ap.add_argument('--no-refine-3x3', dest='refine_3x3',
                    action='store_false', default=True,
                    help='drop the single 3x3 at output resolution (改法 A)')
    ap.add_argument('--focal', dest='use_focal_loss', action='store_true',
                    default=True,
                    help='multi-class focal loss instead of CE (config: True)')
    ap.add_argument('--no-focal', dest='use_focal_loss', action='store_false')
    ap.add_argument('--temporal-frames', type=int, default=1, choices=(1, 2),
                    help='2 adds a prev_bev input and a 1x1 fusion; the runtime '
                         'warps prev_bev into the current ego frame')
    ap.add_argument('--z-mix-level', default='feature',
                    choices=('feature', 'logit', 'none'),
                    help='feature: mix per-height features before the classifier '
                         '(default); logit: legacy 1x1 on class logits')
    ap.add_argument('--z-feat-per-layer', type=int, default=8)
    ap.add_argument('--height-fusion', default='learned',
                    choices=('learned', 'mean', 'zfold'),
                    help='learned: 1x1 over mid*num_z (default); mean: average '
                         'the z slices then 1x1 (F8 arm 2 / NPU saving)')
    ap.add_argument('--class-weight-mode', default='counts_log',
                    choices=('counts_log', 'inverse_freq', 'none'))
    ap.add_argument('--no-z-mix', dest='use_z_mix', action='store_false',
                    default=True,
                    help='drop the grouped 1x1 cross-height mixing')
    ap.add_argument('--depth-feat', action='store_true',
                    help='inject depth summary channels into the LUT sampling')
    ap.add_argument('--depth-weighted', action='store_true',
                    help='P0-2: K-super-bin depth weighting over the 8 z samples')
    ap.add_argument('--depth-super-bins', type=int, default=8)
    ap.add_argument('--depth-floor', type=float, default=0.1)
    ap.add_argument('--z-fold-channels', type=int, default=16)
    ap.add_argument('--focal-form', default='softmax',
                    choices=('softmax', 'sigmoid'))
    ap.add_argument('--focal-center-weight', action='store_true')
    ap.add_argument('--gate-mode', default='logit',
                    choices=('logit', 'feature'))
    ap.add_argument('--depth-bins', type=int, default=80)
    ap.add_argument('--depth-min', type=float, default=2.0)
    ap.add_argument('--depth-max', type=float, default=42.0)
    ap.add_argument('--bev-fpn', action='store_true',
                    help='insert the 3-level CSP BEV pyramid before the head')
    ap.add_argument('--bev-channels', type=int, nargs=3, default=[128, 256, 512],
                    help='SimpleBackbone widths for stride 1/2/4')
    ap.add_argument('--bev-depth', type=int, default=1,
                    help='CSP bottlenecks per level in the BEV backbone')
    ap.add_argument('--bev-expansion', type=float, default=0.5)
    ap.add_argument('--neck-shortcut', action='store_true',
                    help='residual inside the FPN CSP bottlenecks; the config '
                         'uses False, so this defaults to off')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--use-ema', action='store_true',
                    help='export the checkpoint\'s EMA weights instead of the raw '
                         'state_dict (EMA is what validation reported)')
    ap.add_argument('--allow-partial-weights', action='store_true',
                    help='permit a checkpoint that leaves some layers at their '
                         'random init (the manifest records weights_status)')
    ap.add_argument('--allow-random-weights', action='store_true',
                    help='required when no --checkpoint is given')
    ap.add_argument('--no-embed-shapes', action='store_true')
    ap.add_argument('--target', default='m57',
                    choices=('j6', 'sa8775p', 'm57', 'rk3588'))
    ap.add_argument('--no-audit', action='store_true')
    ap.add_argument('--no-deploy-fuse', action='store_true',
                    help='skip Conv+BN folding before export (default: fold)')
    args = ap.parse_args(argv)

    install_stubs()
    net = build_edge_model(sampler=args.sampler, grid_input=True, ch=args.ch,
                           num_cls=18, dz=16, bev_h=100, bev_w=100,
                           use_sppf=args.sppf,
                           use_bev_fpn=args.bev_fpn,
                           bev_channels=tuple(args.bev_channels),
                           bev_depth=args.bev_depth,
                           bev_expansion=args.bev_expansion,
                           head_variant=args.head_variant,
                           refine_3x3=args.refine_3x3,
                           use_z_mix=args.use_z_mix,
                           z_mix_level=args.z_mix_level,
                           z_feat_per_layer=args.z_feat_per_layer,
                           use_focal_loss=args.use_focal_loss,
                           class_weight_mode=args.class_weight_mode,
                           height_fusion=args.height_fusion,
                           z_fold_channels=args.z_fold_channels,
                           temporal_frames=args.temporal_frames,
                           fusion_mode=args.fusion_mode,
                           use_depth_feat=args.depth_feat,
                           use_depth_weighted=args.depth_weighted,
                           depth_super_bins=args.depth_super_bins,
                           depth_floor=args.depth_floor,
                           focal_form=args.focal_form,
                           focal_center_weight=args.focal_center_weight,
                           gate_mode=args.gate_mode,
                           depth_bins=args.depth_bins,
                           depth_min=args.depth_min,
                           depth_max=args.depth_max)

    # Guard: the built model must match what the manifest will claim.
    built = dict(
        head_variant=net.head.head_variant,
        refine_3x3=bool(net.head.refine_3x3),
        z_mix_level=net.head.z_mix_level,
        use_z_mix=bool(net.head.use_z_mix),
        use_focal_loss=bool(net.head.use_focal_loss),
        class_weight_mode=str(getattr(net.head, 'class_weight_mode', '')),
        height_fusion=getattr(net.bev, 'height_fusion', ''),
        temporal_frames=2 if getattr(net, 'temporal', False) else 1,
        fusion_mode=str(getattr(net.bev, 'fusion_mode', '')),
        depth_feat=bool(getattr(net.bev, 'depth_feat', False)),
        depth_weighted=bool(getattr(net.bev, 'depth_weighted', False)),
        z_fold_channels=int(getattr(net.bev, 'z_fold_channels', 0)),
        focal_form=str(getattr(net.head, 'focal_form', 'softmax')),
        gate_mode=str(getattr(net.head, 'gate_mode', 'logit')),
    )
    requested = dict(head_variant=args.head_variant, refine_3x3=bool(args.refine_3x3),
                     z_mix_level=args.z_mix_level, use_z_mix=bool(args.use_z_mix),
                     use_focal_loss=bool(args.use_focal_loss),
                     class_weight_mode=args.class_weight_mode,
                     height_fusion=args.height_fusion,
                     temporal_frames=int(args.temporal_frames),
                     fusion_mode=str(args.fusion_mode),
                     depth_feat=bool(args.depth_feat),
                     depth_weighted=bool(args.depth_weighted),
                     z_fold_channels=int(args.z_fold_channels),
                     focal_form=str(args.focal_form),
                     gate_mode=str(args.gate_mode))
    mismatch = {k: (requested[k], built[k]) for k in requested
                if str(requested[k]) != str(built[k])}
    if mismatch:
        raise SystemExit('build/CLI mismatch (the export would not be the model '
                         'the manifest describes): %s' % mismatch)
    print('build/CLI check: %s' % built)

    weights_status = 'random'
    missing, unexpected = [], []
    ema_updates = None
    training_only = []          # defined even when no checkpoint is given
    if args.checkpoint:
        raw = torch.load(args.checkpoint, map_location='cpu')
        sd = raw.get('state_dict', raw)
        ema_updates = None
        if args.use_ema:
            ema = raw.get('ema') if isinstance(raw, dict) else None
            if not ema or not ema.get('shadow'):
                raise SystemExit('--use-ema: checkpoint has no EMA shadow')
            # Shadow holds every floating-point parameter and buffer; integer
            # buffers (BN num_batches_tracked) stay from the raw state.
            merged = dict(sd)
            merged.update(ema['shadow'])
            sd = merged
            ema_updates = int(ema.get('num_updates', 0))
            print('weights: EMA (updates=%d), not the raw state_dict'
                  % ema_updates)
        # With depth-conditioned lifting the depth head IS in the graph; without
        # it, it is training-only. The balancer is always training-only.
        TRAINING_ONLY = (('loss_balancer.',)
                         if (args.depth_feat or args.depth_weighted)
                         else ('depth_head.', 'loss_balancer.'))
        training_only = [k for k in list(sd)
                         if k.startswith(TRAINING_ONLY)]
        for k in training_only:
            sd.pop(k)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        print('checkpoint loaded: missing=%d unexpected=%d (%d training-only key(s) '
              'dropped: %s)'
              % (len(missing), len(unexpected), len(training_only),
                 'loss_balancer' if (args.depth_feat or args.depth_weighted)
                 else 'depth_head/loss_balancer'))
        weights_status = ('complete' if not (missing or unexpected) else 'partial')
        # A partial load is the dangerous case: the graph exports fine and the
        # ONNX-vs-torch parity still passes, because both sides run the same
        # half-random model. Refuse unless the caller says the mismatch is known.
        if (missing or unexpected) and not args.allow_partial_weights:
            print('  missing (first 5): %s' % ', '.join(missing[:5]))
            print('  unexpected (first 5): %s' % ', '.join(unexpected[:5]))
            raise SystemExit(
                'checkpoint does not fit this architecture (%d missing, '
                '%d unexpected). The checkpoint was built for a different '
                'structure -- pass --allow-partial-weights only if you know '
                'which layers stay random, or export structure only with '
                '--allow-random-weights.' % (len(missing), len(unexpected)))
    elif not args.allow_random_weights:
        raise SystemExit('no --checkpoint: pass --allow-random-weights to export '
                         'an UNTRAINED graph (weights are random)')

    payload = synth_ring_grid(include_depth=bool(args.depth_weighted),
                              depth_scale=float(args.depth_max))
    grid = torch.from_numpy(payload['grid'].astype(np.float32))
    # 4-D image input (N, C, H, W): rank <= 4 for every graph input.
    img = torch.zeros(6, 3, 256, 704)
    print('inputs: img=%s  bev_grid=%s' % (tuple(img.shape), tuple(grid.shape)))

    # Fold drift: the ONNX-vs-torch parity below compares the graph against the
    # *folded* model, so it cannot see an error introduced by folding itself.
    # Folding is exact in exact arithmetic, but b' = beta + (b - mean) * scale
    # cancels catastrophically when a BN has a tiny running_var (an untrained or
    # rarely-updated channel): measured 3.5e-3 on a 40-step model whose
    # running_var bottoms out at 1e-11. Record the drift so the deploy gate sees
    # it instead of reporting a green parity that silently hides it.
    prev = None
    if getattr(net, 'temporal', False):
        prev = torch.zeros(1, int(net.bev.out_channels),
                           int(net.bev.bev_h), int(net.bev.bev_w))
        print('temporal: 2 frames, prev_bev input %s; the runtime must warp it '
              'into the current ego frame' % (tuple(prev.shape),))
    feed = (img, grid, prev) if prev is not None else (img, grid)

    # torch.onnx.export traces ``forward`` with its DEFAULT kwargs, so a model
    # that only returns the BEV when asked would export a single output. Wrap it
    # so the trace matches the declared outputs.
    class _ExportWrapper(torch.nn.Module):
        def __init__(self, inner, want_bev):
            super().__init__()
            self.inner = inner
            self.want_bev = bool(want_bev)

        def forward(self, img, bev_grid, prev=None):
            return self.inner(img, bev_grid, prev, return_bev=self.want_bev)

    export_net = _ExportWrapper(net, getattr(net, 'temporal', False))
    input_names = ['img', 'bev_grid'] + (['prev_bev'] if prev is not None else [])

    with torch.no_grad():
        pre_fuse = net(*feed).clone()
    folded = 0
    if not args.no_deploy_fuse:
        folded = net.deploy_fuse()
        print('deploy_fuse: folded %d Conv+BN pair(s)' % folded)

    with torch.no_grad():
        ref = net(*feed, return_bev=bool(getattr(net, 'temporal', False)))
    ref_logits = ref[0] if isinstance(ref, tuple) else ref
    ref_bev = ref[1] if isinstance(ref, tuple) else None
    fold_drift = 0.0
    fold_drift_rel = 0.0
    if folded:
        # compare the logits only; the BEV output has a different scale
        _a = pre_fuse[0] if isinstance(pre_fuse, tuple) else pre_fuse
        _b = ref[0] if isinstance(ref, tuple) else ref
        d = (_a - _b).abs()
        fold_drift = float(d.max())
        scale = float(_a.abs().max())
        fold_drift_rel = fold_drift / scale if scale > 0 else 0.0
    print('output: occ_logits=%s%s'
          % (tuple(ref_logits.shape),
             '' if ref_bev is None else ' | bev_feat=%s' % (tuple(ref_bev.shape),)))
    if not args.checkpoint:
        print('WARNING: weights are RANDOM (untrained). Graph is valid; numbers '
              'are not. Re-run with --checkpoint for a deployable artifact.')

    # Export and post-process on local /tmp, then copy to --out: a 60 MiB file
    # written straight onto this volume can be unreadable for a moment right
    # after the write (exFAT refresh lag), which breaks the follow-up onnx.load.
    import shutil
    import tempfile
    fd, work = tempfile.mkstemp(suffix='.onnx', dir='/tmp')
    os.close(fd)
    try:
        with torch.no_grad():
            try:
                torch.onnx.export(export_net, feed, work, dynamo=False,
                                  input_names=input_names,
                                  output_names=(['occ_logits', 'bev_feat']
                                                if ref_bev is not None
                                                else ['occ_logits']),
                                  opset_version=args.opset,
                                  do_constant_folding=True)
            except TypeError:
                torch.onnx.export(export_net, feed, work,
                                  input_names=input_names,
                                  output_names=(['occ_logits', 'bev_feat']
                                                if ref_bev is not None
                                                else ['occ_logits']),
                                  opset_version=args.opset,
                                  do_constant_folding=True)
        print('exported (%.1f MiB)'
              % (os.path.getsize(work) / 2.0 ** 20))

        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        if not args.no_embed_shapes:
            import onnx
            from optimize_gsdocc_onnx import (remove_identity,
                                              prune_orphan_constants,
                                              constant_to_initializer,
                                              fold_static_shape_nodes)
            m = onnx.load(work)
            n_id = remove_identity(m)
            n_c = prune_orphan_constants(m)
            # Re-run identity removal: converting Constant -> initializer does
            # not create new Identity nodes, but re-wiring may expose more.
            n_id += remove_identity(m)
            n_c2 = constant_to_initializer(m)
            # flatten/unflatten inside the head export as Shape->Slice->Reshape;
            # fold those away so the static-graph law stays meaningful.
            m, n_shape = fold_static_shape_nodes(m)
            if n_shape:
                print('folded %d static Shape node(s)' % n_shape)
                onnx.save(m, work)
            onnx.checker.check_model(m)
            onnx.save(m, work)
            print('slim: Identity removed=%d  Constant pruned=%d  '
                  'Constant->initializer=%d' % (n_id, n_c, n_c2))
            from embed_onnx_shapes import embed_shapes
            embed_shapes(work, strict_gate=False, rank_limit=4)

        ok = True
        if not args.no_audit:
            from verify_npu_conformance import audit_onnx, parity_onnx
            ok = audit_onnx(work, target=args.target, verbose=True)
            if ok:
                from projects.gsdocc_edge.utils.occ_layout import (
                    logits_to_label_map)
                ok = parity_onnx(
                    work, net, feed, ref,
                    label_fn=lambda lg: logits_to_label_map(
                        lg, dz=int(net.head.Dz)))

        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        shutil.copyfile(work, args.out)
        print('wrote %s' % args.out)
    finally:
        if os.path.exists(work):
            os.remove(work)

    return {
        'ok': bool(ok),
        'onnx': args.out,
        'sampler': args.sampler,
        'fusion_mode': args.fusion_mode,
        'target': args.target,
        'head_variant': args.head_variant,
        'refine_3x3': bool(args.refine_3x3),
        'use_z_mix': bool(args.use_z_mix),
        'use_focal_loss': bool(args.use_focal_loss),
        'class_weight_mode': args.class_weight_mode,
        'height_fusion': args.height_fusion,
        'z_mix_level': args.z_mix_level,
        'temporal_frames': int(args.temporal_frames),
        'bev_output': bool(getattr(net, 'temporal', False)),
        'z_feat_per_layer': int(args.z_feat_per_layer),
        'sppf': bool(args.sppf),
        'depth_feat': bool(args.depth_feat),
        'depth_weighted': bool(args.depth_weighted),
        'depth_super_bins': int(args.depth_super_bins),
        'depth_floor': float(args.depth_floor),
        'z_fold_channels': int(args.z_fold_channels),
        'focal_form': str(args.focal_form),
        'focal_center_weight': bool(args.focal_center_weight),
        'gate_mode': str(args.gate_mode),
        'depth_bins': int(args.depth_bins),
        'folded_pairs': int(folded),
        'training_only_keys': len(training_only),
        'fold_drift': fold_drift,
        'fold_drift_rel': fold_drift_rel,
        'checkpoint': args.checkpoint,
        'weights': 'ema' if args.use_ema else 'raw',
        'ema_updates': ema_updates,
        'random_weights': args.checkpoint is None,
        'weights_status': weights_status,
        'missing_keys': len(missing),
        'unexpected_keys': len(unexpected),
        'inputs': ({'img': list(img.shape), 'bev_grid': list(grid.shape)}
                   | ({'prev_bev': list(prev.shape)} if prev is not None else {})),
        'output': list(ref_logits.shape),
    }


def main(argv=None):
    res = run_export(argv)
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
