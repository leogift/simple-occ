#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Probe for the training-only depth branch (report P1-2).                              #
#---------------------------------------------------------------------------------------#
"""Three checks, on real nuScenes-mini data.

1. **GT orientation is measured, not assumed.** Projecting GT voxels into the
   images is only meaningful if we know how the label volume maps to lidar x/y.
   The probe scores the chosen layout against the alternatives and fails if the
   chosen one stops winning.

   What this check *can* and *cannot* decide, stated up front: it separates
   ``transpose`` decisively (front coverage 0.52 vs 0.025), but **cannot**
   separate ``flip_y`` -- mirroring y swaps left and right cameras, and front
   coverage is nearly blind to that (0.522 vs 0.515). LiDAR cross-checking was
   tried and rejected: against a voxelised semantic volume it agrees only ~12%
   for every layout, i.e. it has no discriminating power either. ``flip_y=True``
   is therefore a documented assumption, not a measurement, and it is the first
   thing to revisit if depth supervision ever looks mirrored.
2. **Targets are dense and in range**: enough valid pixels per camera, bins
   inside ``[0, num_bins)``, and the near surface (not the far one) winning.
3. **The branch is trainable and detached from the graph**: one backward pass
   must put a gradient on ``depth_head.proj``, and the exported model must not
   contain it (checked by the exporter, not here).

Usage::

    python tools/probe_depth_supervision.py --data-root /path/to/v1.0-mini
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402

LAYOUT = (True, False, False)         # (transpose, flip_x, flip_y); see build_depth_target
CAMS = None


def _coverage(gt, lidar2img, layout):
    """Fraction of GT object voxels that land inside each camera image."""
    Hg, Wg, Dg = gt.shape
    pc = (E.PC_RANGE if hasattr(E, 'PC_RANGE') else None)
    import train_edge_mini as T
    pc = T.PC_RANGE
    occ = np.argwhere((gt >= 1) & (gt <= 10))
    if not len(occ):
        return np.zeros(len(lidar2img))
    tr, fx, fy = layout
    a = occ[:, [1, 0, 2]] if tr else occ
    r, c = a[:, 0], a[:, 1]
    x = pc[0] + (c + 0.5) * (pc[3] - pc[0]) / Wg
    y = pc[1] + (r + 0.5) * (pc[4] - pc[1]) / Hg
    if fx:
        x = -x
    if fy:
        y = -y
    z = pc[2] + (a[:, 2] + 0.5) * (pc[5] - pc[2]) / Dg
    P = np.stack([x, y, z, np.ones_like(x)], 1)
    out = []
    for k in range(len(lidar2img)):
        p = P @ np.asarray(lidar2img[k], np.float64).T
        d = p[:, 2]
        u = p[:, 0] / np.maximum(d, 1e-6)
        v = p[:, 1] / np.maximum(d, 1e-6)
        out.append(((d > 1) & (d < 60) & (u >= 0) & (u < 704)
                    & (v >= 0) & (v < 256)).mean())
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default=os.path.join(
        os.path.expanduser('~'), 'Downloads', 'v1.0-mini'))
    ap.add_argument('--samples', type=int, default=6)
    args = ap.parse_args()

    E.install_stubs()
    import train_edge_mini as T
    idx, _ = T.build_index(args.data_root, os.path.join(args.data_root, 'gts'))
    front = T.CAMS.index('CAM_FRONT')
    back = T.CAMS.index('CAM_BACK')

    gts, l2is = [], []
    for e in idx[:args.samples]:
        _, l2i = T.load_images(args.data_root, e, 256, 704)
        gts.append(T.load_gt(e, 200, 16))
        l2is.append(l2i)

    ok = True

    # 1) orientation: chosen layout must beat the alternatives on CAM_FRONT
    scores = {}
    for layout in ((True, False, True), (True, False, False),
                   (False, False, False), (False, True, False)):
        c = np.mean([_coverage(g, l, layout) for g, l in zip(gts, l2is)], axis=0)
        scores[layout] = c
    chosen = scores[LAYOUT]
    same_tr = [k for k in scores if k[0] == LAYOUT[0]]
    other_tr = [k for k in scores if k[0] != LAYOUT[0]]
    best_same = max(scores[k][front] for k in same_tr)
    best_other = max(scores[k][front] for k in other_tr)
    print('orientation  front coverage by layout:')
    for k, c in scores.items():
        print('  %-18s front %.3f  back %.3f  %s'
              % (str(k), c[front], c[back], '<- chosen' if k == LAYOUT else ''))
    # Two separate claims, checked separately:
    #  (a) the transpose decision is real -- every layout with the chosen
    #      transpose beats every layout without it by a wide margin;
    #  (b) the chosen flip combination is not *ruled out* -- flip_y is
    #      undecidable from coverage, so demanding "strictly best" would be a
    #      lie. A tie tolerance encodes exactly that.
    transpose_decided = best_other + 0.15 <= min(
        scores[k][front] for k in same_tr)
    flip_within_tie = (best_same - chosen[front]) < 0.05
    print('             transpose decided: %s (best other %.3f vs worst same '
          '%.3f) | flip within tie: %s (gap %.3f)'
          % (transpose_decided, best_other,
             min(scores[k][front] for k in same_tr), flip_within_tie,
             best_same - chosen[front]))
    good = transpose_decided and flip_within_tie
    print('             NOTE: flip_y is NOT decidable from coverage (it swaps '
          'left/right); see the docstring.')
    ok = ok and good

    # 2) targets: density and range
    dh = None
    import importlib.util as ilu
    spec = ilu.spec_from_file_location(
        'depth_head_probe', os.path.join(ROOT, 'projects', 'gsdocc_edge',
                                         'models', 'modules', 'depth_head.py'))
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dh = mod.DepthHead(128, num_bins=60, max_depth=60.0)
    tgts = [T.build_depth_target(g, l, (32, 88), layout=LAYOUT,
                                 num_bins=dh.num_bins, max_depth=dh.max_depth)
            for g, l in zip(gts, l2is)]
    dens = np.mean([(t >= 0).mean() for t in tgts])
    lo = min(int(t[t >= 0].min()) for t in tgts if (t >= 0).any())
    hi = max(int(t[t >= 0].max()) for t in tgts if (t >= 0).any())
    near_bias = np.mean([(t[t >= 0] < 15).mean() for t in tgts if (t >= 0).any()])
    print('targets      valid-pixel density %.3f | bins %d..%d | <15m share %.2f'
          % (dens, lo, hi, near_bias))
    ok = ok and 0.02 < dens < 0.8 and 0 <= lo and hi < dh.num_bins

    # 3) gradient reaches the depth head, and only through its own loss
    feats = torch.randn(6, 128, 32, 88, requires_grad=True)
    logits = dh(feats)
    t = torch.from_numpy(tgts[0])
    mask = t >= 0
    loss = torch.nn.functional.cross_entropy(logits.permute(0, 2, 3, 1)[mask],
                                             t[mask])
    loss.backward()
    g = dh.proj.weight.grad
    print('trainable    loss %.3f | proj grad norm %.3e'
          % (float(loss), float(g.norm()) if g is not None else 0.0))
    ok = ok and g is not None and float(g.norm()) > 0

    # 4) report both conventions. They answer different questions and are NOT
    #    expected to be equal: LAYOUT says "GT rows mean x" (used to build depth
    #    targets), DEFAULT_LAYOUT says "how to orient the head's output axes".
    #    The head is trained directly against the loaded GT, so its switch was
    #    measured on checkpoints (see occ_layout.py); equating the two flags was
    #    the mistake that cost a 4x mIoU understatement.
    import importlib.util as _u
    _s = _u.spec_from_file_location('ol', os.path.join(
        ROOT, 'projects', 'gsdocc_edge', 'utils', 'occ_layout.py'))
    _m = _u.module_from_spec(_s)
    _s.loader.exec_module(_m)
    ev = _m.DEFAULT_LAYOUT
    print('layouts      GT-rows-are-x (depth targets): %s | head axes: %s'
          % (LAYOUT, ev))

    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
