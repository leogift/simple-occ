#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Probe for the comparison-free masked_mean.                                            #
#---------------------------------------------------------------------------------------#
"""The LUT now carries the 0/1 validity flag as a third channel; the graph keeps
only Slice/Mul/ReduceSum/Div. Two checks:

1. The baked mask and the arithmetic fallback (Abs/Clamp, used only when a 2-ch
   grid is passed by a diagnostic) agree within 0.05 -- the fallback is a soft
   ramp at the boundary, not an exact copy.
2. A grid whose taps are all invalid yields ~0 BEV output (denominator is the
   eps), which is what masked_mean should do.

Usage::

    python tools/probe_masked_mean.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402
E.install_stubs()
from projects.gsdocc_edge.models.modules.constant_bev import ConstantSimpleBEV  # noqa: E402


def main():
    torch.manual_seed(0)
    m = ConstantSimpleBEV(in_channels=8, out_channels=8, mid_channels=8,
                          num_z=2, bev_h=4, bev_w=4, num_cams=6,
                          fusion_mode='masked_mean',
                          height_fusion='mean').eval()
    feats = torch.randn(6, 8, 4, 8)
    grid = torch.rand(6, 8, 4, 2) * 2 - 1
    valid = torch.ones(6, 8, 4, 1)
    grid[0, :2] = -2.0
    valid[0, :2] = 0.0
    with torch.no_grad():
        baked = m(feats, torch.cat([grid, valid], -1))
        arith = m(feats, grid)
    diff = float((baked - arith).abs().max())

    # All taps invalid: every camera's flag is 0.
    with torch.no_grad():
        zero = m(feats, torch.cat([torch.full_like(grid, -2.0),
                                   torch.zeros_like(valid)], -1))
    empty = float(zero.abs().max())

    print('baked vs arith max|diff| %.3e (expect < 5e-2)' % diff)
    print('all-invalid output max %.3e (expect ~0)' % empty)
    ok = diff < 5e-2 and empty < 1e-3
    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
