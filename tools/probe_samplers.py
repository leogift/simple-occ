#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Numerical parity probe: gather sampler vs native grid_sample.                        #
#---------------------------------------------------------------------------------------#
"""Prove the gather fallback is numerically equivalent to ``grid_sample``.

The gather sampler (``bilinear_gather_sample``) is the fallback for targets with
no texture unit (RK3588) or a J6B CPU fallback of ``GridSample``. If it is not
bit-equivalent to the native sampler, switching targets silently changes the
geometry. This probe checks that equivalence.

Runs the real modules when torch is importable; otherwise falls back to a pure
numpy transcription so the weight/mask math can still be validated in a torch-less
environment (the sandbox, CI without CUDA). Exits non-zero on any mismatch.
"""
import sys

import numpy as np


def _corner(ff, xi, yi, W, B, C, p):
    idx = (yi * W + xi).reshape(B, 1, p)
    return np.take_along_axis(ff, np.broadcast_to(idx, (B, C, p)).astype(np.int64),
                              axis=2)


def _grid_sample_np(feat, grid):
    B, C, H, W = feat.shape
    g = grid.reshape(B, -1, 2)
    p = g.shape[1]
    ff = feat.reshape(B, C, H * W)
    x = ((g[..., 0] + 1.0) * W - 1.0) * 0.5
    y = ((g[..., 1] + 1.0) * H - 1.0) * 0.5
    xf, yf = np.floor(x), np.floor(y)
    wx, wy = x - xf, y - yf
    out = np.zeros((B, C, p))
    for dx, dy, w in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)),
                      (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
        xi = xf.astype(np.int64) + dx
        yi = yf.astype(np.int64) + dy
        keep = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        vals = _corner(ff, np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1), W, B, C, p)
        out += vals * (w * keep)[:, None, :]
    return out.reshape(B, C, grid.shape[1], grid.shape[2])


def _gather_np(feat, grid):
    B, C, H, W = feat.shape
    flat = grid.reshape(B, -1, 2)
    p = flat.shape[1]
    x = np.clip(((flat[..., 0] + 1.0) * W - 1.0) * 0.5, -2.0, W + 1.0)
    y = np.clip(((flat[..., 1] + 1.0) * H - 1.0) * 0.5, -2.0, H + 1.0)
    xf, yf = np.floor(x), np.floor(y)
    wx, wy = (x - xf)[:, None, :], (y - yf)[:, None, :]
    wxi, wyi = 1.0 - wx, 1.0 - wy
    x0 = xf.astype(np.int32)[:, None, :]
    y0 = yf.astype(np.int32)[:, None, :]
    kx0 = ((x0 >= 0) & (x0 <= W - 1)).astype(np.float64)
    kx1 = ((x0 >= -1) & (x0 <= W - 2)).astype(np.float64)
    ky0 = ((y0 >= 0) & (y0 <= H - 1)).astype(np.float64)
    ky1 = ((y0 >= -1) & (y0 <= H - 2)).astype(np.float64)
    w00 = (wxi * kx0) * (wyi * ky0)
    w10 = (wx * kx1) * (wyi * ky0)
    w01 = (wxi * kx0) * (wy * ky1)
    w11 = (wx * kx1) * (wy * ky1)
    x0c, y0c = np.clip(x0, 0, W - 1), np.clip(y0, 0, H - 1)
    x1c, y1c = np.clip(x0 + 1, 0, W - 1), np.clip(y0 + 1, 0, H - 1)
    ff = feat.reshape(B, C, H * W)
    s = _corner(ff, x0c, y0c, W, B, C, p) * w00
    s += _corner(ff, x1c, y0c, W, B, C, p) * w10
    s += _corner(ff, x0c, y1c, W, B, C, p) * w01
    s += _corner(ff, x1c, y1c, W, B, C, p) * w11
    return s.reshape(B, C, grid.shape[1], grid.shape[2])


def probe_numpy():
    rng = np.random.default_rng(7)
    B, C, H, W = 2, 3, 8, 11
    feat = rng.random((B, C, H, W))
    grid = rng.uniform(-1.6, 1.6, size=(B, 6, 5, 2))
    # Pin corner/edge/outside taps so the padding branch is exercised.
    grid[0, 0, 0] = [-1.0, -1.0]
    grid[0, 0, 1] = [1.0, 1.0]
    grid[0, 0, 2] = [0.0, 0.0]
    grid[0, 1, 0] = [0.999, -0.999]
    grid[0, 1, 1] = [-1.5, 0.0]
    diff = np.abs(_grid_sample_np(feat, grid) - _gather_np(feat, grid))
    return float(diff.max())


def _load_samplers():
    """Load ``samplers.py`` by path so the probe runs without the mmdet3d pkg."""
    import importlib.util
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, '..', 'projects', 'gsdocc_edge', 'models',
                        'modules', 'samplers.py')
    spec = importlib.util.spec_from_file_location('gsdocc_edge_samplers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe_torch():
    import torch
    _s = _load_samplers()
    bilinear_gather_sample = _s.bilinear_gather_sample
    bilinear_grid_sample = _s.bilinear_grid_sample
    torch.manual_seed(7)
    feat = torch.rand(2, 3, 8, 11, dtype=torch.float64)
    grid = (torch.rand(2, 6, 5, 2, dtype=torch.float64) * 3.2) - 1.6
    grid[0, 0, 0] = torch.tensor([-1.0, -1.0], dtype=torch.float64)
    grid[0, 0, 1] = torch.tensor([1.0, 1.0], dtype=torch.float64)
    grid[0, 1, 1] = torch.tensor([-1.5, 0.0], dtype=torch.float64)
    a = bilinear_grid_sample(feat, grid)
    b = bilinear_gather_sample(feat, grid)
    # Chunked gather must match the unchunked gather.
    c = bilinear_gather_sample(feat, grid, chunk_points=7)
    return float((a - b).abs().max()), float((b - c).abs().max())


def main():
    try:
        import torch  # noqa: F401
        has_torch = True
    except Exception:                              # noqa: BLE001
        has_torch = False

    if has_torch:
        d_native, d_chunk = probe_torch()
        print('torch: gather vs grid_sample      max|diff| = %.3e' % d_native)
        print('torch: chunked vs unchunked gather max|diff| = %.3e' % d_chunk)
        ok = d_native < 1e-9 and d_chunk < 1e-9
    else:
        d = probe_numpy()
        print('numpy: gather vs grid_sample max|diff| = %.3e (transcribed math)'
              % d)
        ok = d < 1e-12

    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
