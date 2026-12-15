#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Numerical probe for deploy_fuse: Conv+BN folding, at three levels.                    #
#---------------------------------------------------------------------------------------#
"""Prove the BN folding is exact.

The transposed-conv case that used to live here was removed together with the
operator: nothing in the edge model builds a ``ConvTranspose2d`` any more, so
``deploy_fuse`` no longer carries that rule. The lesson it encoded -- BN channels
sit on dim 1 for a transposed conv, so the generic helper scales the wrong axis
and is silently wrong when in == out -- is documented in deploy_fuse.py.

Three checks:

1. a single ``Conv2d + BN`` folds exactly;
2. a whole block (the head's SPPF) folds exactly and leaves zero BN modules;
3. a two-pair ``Sequential`` keeps inference identical after folding.
"""
import importlib.util
import os
import sys

import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_sppf():
    # sppf.py imports ``_conv_bn_relu`` from ``.common``, so it must be loaded
    # inside a package with a __path__, not as a bare file.
    import types
    pkg_dir = os.path.join(ROOT, 'projects', 'gsdocc_edge', 'models', 'modules')
    pkg_name = 'gsdocc_edge_modules'
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [pkg_dir]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg
    path = os.path.join(pkg_dir, 'sppf.py')
    spec = importlib.util.spec_from_file_location(pkg_name + '.sppf', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_fuse():
    path = os.path.join(ROOT, 'projects', 'gsdocc_edge', 'utils',
                        'deploy_fuse.py')
    spec = importlib.util.spec_from_file_location('gsdocc_edge_deploy_fuse',
                                                  path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _random_bn(channels):
    bn = nn.BatchNorm2d(channels).eval()
    with torch.no_grad():
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.5, 2.0)
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.normal_()
    return bn


def main():
    fuse = _load_fuse()
    torch.manual_seed(0)
    ok = True

    # 1) single Conv2d + BN
    conv = nn.Conv2d(4, 6, 3, padding=1, bias=False).eval()
    bn = _random_bn(6)
    x = torch.randn(2, 4, 16, 16)
    with torch.no_grad():
        ref = bn(conv(x))
        got = fuse_conv_bn_eval(conv, bn)(x)
    d1 = float((ref - got).abs().max())
    print('Conv2d+BN            max|diff| = %.3e' % d1)
    ok = ok and d1 < 1e-5

    # 2) block level: the head's SPPF must fold to zero BN
    blk = _load_sppf().SPPF(8, 8).eval()
    with torch.no_grad():
        for m in blk.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_()
                m.running_var.uniform_(0.5, 2.0)
        inp = torch.randn(2, 8, 16, 16)
        before = blk(inp)
    fuse.deploy_fuse(blk)
    with torch.no_grad():
        after = blk(inp)
    d2 = float((before - after).abs().max())
    bn_left = sum(isinstance(m, nn.BatchNorm2d) for m in blk.modules())
    print('SPPF block           max|diff| = %.3e  BN left = %d' % (d2, bn_left))
    ok = ok and d2 < 1e-5 and bn_left == 0

    # 3) two folded pairs inside one Sequential, owned by a module (deploy_fuse
    #    does not fold a bare root Sequential -- see its docstring)
    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.stack = nn.Sequential(
                nn.Conv2d(3, 5, 3, padding=1, bias=False), _random_bn(5),
                nn.ReLU(inplace=True),
                nn.Conv2d(5, 2, 1, bias=False), _random_bn(2),
                nn.ReLU(inplace=True))

        def forward(self, x):
            return self.stack(x)

    seq = Holder().eval()
    inp = torch.randn(1, 3, 12, 12)
    with torch.no_grad():
        y0 = seq(inp)
    fuse.deploy_fuse(seq)
    with torch.no_grad():
        y1 = seq(inp)
    d3 = float((y0 - y1).abs().max())
    left = sum(isinstance(m, nn.BatchNorm2d) for m in seq.modules())
    print('Sequential(2 pairs)  max|diff| = %.3e  BN left = %d' % (d3, left))
    ok = ok and d3 < 1e-5 and left == 0

    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
