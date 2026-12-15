#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Depth-weighted lifting probe: normalisation and all-invalid behaviour.

The weighted lifting normalises per BEV cell over cameras *and* z.  With a
constant feature map and equal depth confidence on every z tap the output must
be the same for any positive depth weight; the previous mask-only denominator
scaled the whole feature map by the depth confidence (1.0 vs depth_floor=0.1).
The all-invalid case must be zero, not NaN/Inf.

This probe uses a small stand-in module rather than the full image pipeline; the
property under test is the arithmetic of `_sample_depth_weighted`.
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

    torch.manual_seed(0)
    m = ConstantSimpleBEV(
        num_cams=2, num_z=2, in_channels=4, out_channels=4, mid_channels=4,
        bev_h=2, bev_w=2, fusion_mode='masked_mean', depth_weighted=True,
        depth_bins=80, depth_super_bins=2, height_fusion='learned',
        depth_floor=0.1).eval()
    n, c, k, fh, fw, p, w = 2, 4, 2, 4, 4, 4, 2
    feat = torch.ones(n, c, fh, fw)
    grid = torch.zeros(n, p, w, 2)
    mask = torch.ones(n, 1, p, w)
    depth = torch.full((n, 1, p, w), float(m.depth_super_centers[0]))
    high = torch.zeros(n, k, fh, fw)
    high[:, 0] = 1.0
    low = torch.zeros(n, k, fh, fw)

    with torch.no_grad():
        out_high = m._sample_depth_weighted(
            torch.cat([feat, high], 1), grid, mask, depth, c, k)
        out_low = m._sample_depth_weighted(
            torch.cat([feat, low], 1), grid, mask, depth, c, k)
        out_invalid = m._sample_depth_weighted(
            torch.cat([feat, low], 1), grid, torch.zeros_like(mask), depth, c, k)

    # Directional check: z0's projected depth matches the high-probability
    # bin while z1's matches another bin; z0 must receive a larger response.
    # (The invariant check above only tests normalisation on constant inputs.)
    depth_dir = depth.clone()
    # depth_lut layout is (N, 1, P, W), P = Z * H.  Set all rows of the first
    # z block to centre[0], second block to centre[1].
    depth_dir[:, :, :m.bev_h, :] = float(m.depth_super_centers[0])
    depth_dir[:, :, m.bev_h:, :] = float(m.depth_super_centers[1])
    with torch.no_grad():
        out_dir = m._sample_depth_weighted(
            torch.cat([feat, high], 1), grid, mask, depth_dir, c, k)
    z0 = out_dir[:, :, :m.bev_h, :].mean()
    z1 = out_dir[:, :, m.bev_h:, :].mean()
    assert z0 > z1 * 1.5, (float(z0), float(z1))
    # Two z taps and two cameras -> a constant one map produces 1/2 per z.
    expected = 0.5
    assert out_high.dim() == 4, out_high.shape
    assert out_high.shape == (1, c, 4, 2), out_high.shape
    assert torch.allclose(out_high, torch.full_like(out_high, expected),
                          atol=2e-4), (out_high.min().item(), out_high.max().item())
    assert torch.allclose(out_low, out_high, atol=2e-4), \
        'normalisation depends on absolute depth confidence'
    assert out_invalid.abs().max().item() == 0.0, out_invalid.abs().max().item()
    feat_g = feat.clone().requires_grad_(True)
    out_g = m._sample_depth_weighted(
        torch.cat([feat_g, high], 1), grid, mask, depth, c, k)
    out_g.sum().backward()
    assert feat_g.grad is not None and torch.isfinite(feat_g.grad).all(), \
        'no finite depth gradient'
    print('depth weighting: high/low invariant %.6f; all-invalid %.3e; '
          'z0/z1 %.3f/%.3f'
          % (out_high.mean().item(), out_invalid.abs().max().item(),
             float(z0), float(z1)))
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
