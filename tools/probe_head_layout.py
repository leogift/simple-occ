#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Probes for the lowres head: init neutrality, per-class z-mix, output blockiness.     #
#---------------------------------------------------------------------------------------#
"""Three falsifiable checks for the occupancy head layout.

1. **Init neutrality** — with ``use_z_mix=True`` and its zero initialisation, the
   head must be *bit-identical* to ``use_z_mix=False`` given shared weights.
   A residual block that changes the function at step 0 is a bug.
2. **Per-class scope** — writing a shift into one class's 16x16 sub-block must
   change only that class's logits. This is what proves the grouped conv's
   boundary matches the class-major layout ``k = cls*Dz + d``.
3. **Output blockiness** — with ``refine_3x3=False`` the 200x200 logits are
   produced by a 1x1 projection of a nearest-upsampled field, so adjacent
   pixels inside a 2x2 block must be *exactly* equal. With ``refine_3x3=True``
   they must not be. This is the measurement that caps the effective output
   resolution at the feature grid.

Usage::

    python tools/probe_head_layout.py
"""
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402

BASE = dict(ch=128, use_sppf=True, use_bev_fpn=True,
            head_variant='lowres', refine_3x3=True)
IMG_SIZE = (6, 3, 256, 704)
GRID_SIZE = (6, 800, 100, 2)


def _inputs(seed=1):
    gen = torch.Generator().manual_seed(seed)
    img = torch.rand(IMG_SIZE, generator=gen)
    grid = torch.rand(GRID_SIZE, generator=gen) * 2 - 1
    return img, grid


def check_init_neutral(ok):
    torch.manual_seed(0)
    a = E.build_edge_model(use_z_mix=True, **BASE).eval()
    b = E.build_edge_model(use_z_mix=False, **BASE).eval()
    b.load_state_dict(a.state_dict(), strict=False)
    img, grid = _inputs()
    with torch.no_grad():
        d = (a(img, grid) - b(img, grid)).abs().max().item()
    print('%-22s zero-init z_mix vs no-z_mix: max|diff| %.3e' % ('init neutral', d))
    ok = ok and d == 0.0
    print('%-22s z_mix |W| sum = %.3e (must be 0 at init)' %
          ('', float(a.head.z_mix.weight.abs().sum())))
    return ok


def check_class_scope(ok):
    torch.manual_seed(0)
    openet = E.build_edge_model(use_z_mix=True, **dict(BASE, z_mix_level='logit')).eval()
    img, grid = _inputs()
    net = openet
    with torch.no_grad():
        base = net(img, grid).clone()
    C, D = 18, 16
    with torch.no_grad():
        net.head.z_mix.weight.zero_()
        net.head.z_mix.bias.zero_()
        for d in range(D - 1):                       # class 1 only: out_d <- in_{d+1}
            net.head.z_mix.weight[1 * D + d, d + 1, 0, 0] = 1.0
        after = net(img, grid)
    per_class = (after - base).abs()[0].reshape(C, -1).amax(dim=1)
    touched = [i for i, v in enumerate(per_class) if float(v) > 1e-6]
    print('%-22s classes changed after touching only class 1: %s'
          % ('class scope', touched))
    ok = ok and touched == [1]
    return ok


def check_blockiness(ok):
    C, D = 18, 16
    img, grid = _inputs()
    for refine in (False, True):
        torch.manual_seed(0)
        net = E.build_edge_model(use_z_mix=False, **dict(BASE, refine_3x3=refine)).eval()
        with torch.no_grad():
            o = net(img, grid)[0].reshape(C, D, 200, 200)
        within = (o[:, :, :, 0::2] - o[:, :, :, 1::2]).abs().mean().item()
        across = (o[:, :, :, 1:-1:2] - o[:, :, :, 2::2]).abs().mean().item()
        print('%-22s refine=%-5s within-block %.4f  across-block %.4f'
              % ('blockiness', refine, within, across))
        # 1x1 projection of a nearest-upsampled field: exactly constant per 2x2
        ok = ok and ((within == 0.0) if not refine else (within > 1e-6))
    return ok


def main():
    E.install_stubs()
    ok = True
    ok = check_init_neutral(ok)
    ok = check_class_scope(ok)
    ok = check_blockiness(ok)
    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
