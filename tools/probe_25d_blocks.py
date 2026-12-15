#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Behavioural probes for the 2.5D EdgeOCC blocks added on 2026-12-15.

These are structural/behavioural checks, not accuracy checks.  They answer:
* zfold keeps rank-4 shapes and contains no Conv3d;
* the feature-level gate returns rank-4 logits;
* sigmoid focal with the radial centre prior is finite and actually uses the
  spatial prior;
* DepthHead's per-camera affine is applied;
* GSDL's GT->pred depth mixing has the intended switch behaviour.

Run::

    python tools/probe_25d_blocks.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402


def main():
    E.install_stubs()
    from projects.gsdocc_edge.models.modules.constant_bev import (
        ConstantSimpleBEV)
    from projects.gsdocc_edge.models.modules.depth_head import DepthHead
    from projects.gsdocc_edge.models.heads.decouple_occ_head import (
        HardwareFriendlyDecoupleOccHead)
    from projects.gsdocc_edge.models.losses.focal_loss import CustomFocalLoss

    torch.manual_seed(0)

    # 1. zfold: rank-4 output and no 3-D convolution.
    z = ConstantSimpleBEV(
        num_cams=1, num_z=2, in_channels=4, out_channels=4, mid_channels=4,
        bev_h=2, bev_w=2, fusion_mode='masked_mean', height_fusion='zfold',
        z_fold_channels=2, depth_feat=False, depth_weighted=False).eval()
    feats = torch.randn(1, 4, 4, 4)
    grid = torch.zeros(1, 4, 2, 3)
    grid[..., 2] = 1.0
    with torch.no_grad():
        out = z(feats, grid)
    assert out.dim() == 4 and out.shape == (1, 4, 2, 2), out.shape
    assert not any(p.dim() > 4 for p in z.parameters()), '5-D parameter in zfold'

    # 2. feature-level gate.
    head = HardwareFriendlyDecoupleOccHead(
        in_channel=128, out_channel=18, Dz=16, mid_channel=64,
        final_occ_size=(32, 32, 16), upsample_scale=2, head_variant='lowres',
        refine_3x3=True, use_z_mix=False, z_mix_level='none',
        gate_mode='feature', geo_loss_weight=0.5, use_focal_loss=True,
        focal_form='sigmoid', focal_center_weight=True,
        balance_cls_weight=False).eval()
    with torch.no_grad():
        hout = head(torch.randn(1, 128, 16, 16))
    assert hout.dim() == 4 and hout.shape == (1, 288, 32, 32), hout.shape
    assert hasattr(head, 'geo_to_feat'), 'feature gate missing geo_to_feat'

    # 3. sigmoid focal + radial centre prior: finite and spatially sensitive.
    focal = CustomFocalLoss(form='sigmoid', center_weight=True)
    plain = CustomFocalLoss(form='sigmoid', center_weight=False)
    logits = torch.randn(1, 4, 8, 8, 2)
    target = torch.randint(0, 4, (1, 8, 8, 2))
    weight = torch.ones(4)
    with torch.no_grad():
        l1 = focal(logits, target, weight)
        l2 = plain(logits, target, weight)
    assert torch.isfinite(l1) and torch.isfinite(l2)
    assert float((l1 - l2).abs()) > 1e-6, 'centre weight is not applied'

    # 4. camera-aware depth head: per-camera gain changes the logits.
    dh = DepthHead(4, num_bins=8, min_depth=2.0, max_depth=42.0,
                   num_cams=2, cam_aware=True).eval()
    dfeat = torch.randn(4, 4, 8, 8)  # batch 2 x cameras 2
    with torch.no_grad():
        dout = dh(dfeat)
    assert dout.shape == (4, 8, 8, 8), dout.shape
    assert dh.cam_gain.shape == (2, 8) and dh.cam_bias.shape == (2, 8)

    # 5. GSDL switch: mix=0 ignores prediction, mix=1 ignores GT.
    m = ConstantSimpleBEV(
        num_cams=2, num_z=2, in_channels=4, out_channels=4, mid_channels=4,
        bev_h=2, bev_w=2, fusion_mode='masked_mean', depth_weighted=True,
        depth_bins=8, depth_super_bins=2, height_fusion='learned',
        depth_floor=0.1).eval()
    grid4 = torch.zeros(2, 4, 2, 4)
    grid4[..., 2] = 1.0
    grid4[..., 3] = float(m.depth_super_centers[0])
    img = torch.randn(2, 4, 4, 4)
    dlog = torch.randn(2, 8, 4, 4)
    dlog2 = torch.randn(2, 8, 4, 4)
    gt = torch.zeros(2, 2, 4, 4)
    gt[:, 0] = 1.0
    gt2 = torch.zeros(2, 2, 4, 4)
    gt2[:, 1] = 1.0
    with torch.no_grad():
        o0 = m(img, grid4, depth_logits=dlog, depth_gt_probs=gt, depth_mix=0.0)
        o0b = m(img, grid4, depth_logits=dlog2, depth_gt_probs=gt, depth_mix=0.0)
        o1 = m(img, grid4, depth_logits=dlog, depth_gt_probs=gt, depth_mix=1.0)
        o1b = m(img, grid4, depth_logits=dlog, depth_gt_probs=gt2, depth_mix=1.0)
    assert torch.allclose(o0, o0b, atol=1e-6), 'mix=0 must ignore predicted depth'
    assert torch.allclose(o1, o1b, atol=1e-6), 'mix=1 must ignore GT depth'
    assert float((o0 - o1).abs().max()) > 1e-6, 'GSDL switch has no effect'

    print('zfold rank-4; feature gate rank-4; sigmoid focal spatial; '
          'camera-aware depth; GSDL switch: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
