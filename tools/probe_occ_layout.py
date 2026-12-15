#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Determine the logits -> (X, Y, Z) layout by sweeping all eight axis permutations.     #
#---------------------------------------------------------------------------------------#
"""Score every spatial-axis permutation of the occupancy map against real GT.

The head emits ``(H, W)``; the GT is ``(X, Y, Z)``. Which permutation connects
them is a property of the BEV lattice, and getting it wrong silently halves the
metric without breaking anything. This sweeps all ``(transpose, flip_h, flip_w)``
combinations on real samples and prints the ranking.

Caveat: a lightly trained model may separate the top cases poorly. Re-run after
a full training run before treating the winner as final.

Usage::

    python tools/probe_occ_layout.py \
        --data-root /Users/dora/Downloads/v1.0-mini \
        --gt-root /Users/dora/Downloads/v1.0-mini/gts \
        --checkpoint work_dirs/gsdocc_edge_mini/latest.pth --samples 8
"""
import argparse
import importlib
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402


def _miou(pred, gt, num_classes=18, free=17):
    mask = gt != 255
    p, g = pred[mask], gt[mask]
    inter = np.zeros(num_classes)
    union = np.zeros(num_classes)
    for c in range(num_classes):
        inter[c] = ((p == c) & (g == c)).sum()
        union[c] = ((p == c) | (g == c)).sum()
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    keep = [c for c in range(num_classes) if c != free]
    return float(np.nanmean(iou[keep])) * 100


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', default='/Users/dora/Downloads/v1.0-mini')
    ap.add_argument('--gt-root', default='/Users/dora/Downloads/v1.0-mini/gts')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--img-h', type=int, default=128)
    ap.add_argument('--img-w', type=int, default=352)
    ap.add_argument('--bev', type=int, default=50)
    ap.add_argument('--num-z', type=int, default=8)
    ap.add_argument('--dz', type=int, default=8)
    ap.add_argument('--ch', type=int, default=128)
    args = ap.parse_args()

    E.install_stubs()
    import train_edge_mini as T
    import edge_imports
    logits_to_label_map = edge_imports.occ_layout().logits_to_label_map

    net = E.build_edge_model(img_h=args.img_h, img_w=args.img_w,
                             bev_h=args.bev, bev_w=args.bev, num_z=args.num_z,
                             ch=args.ch, dz=args.dz,
                             use_sppf=True).eval()
    sd = torch.load(args.checkpoint, map_location='cpu')
    net.load_state_dict(sd.get('state_dict', sd), strict=False)

    index, _ = T.build_index(args.data_root, args.gt_root)
    rows = {}
    for entry in index[:args.samples]:
        img, l2i = T.load_images(args.data_root, entry, args.img_h, args.img_w)
        grid, _ = T.build_grid(l2i, args.bev, args.bev, args.num_z,
                               args.img_h, args.img_w)
        gt = T.load_gt(entry, args.bev * 2, args.dz)
        with torch.no_grad():
            out = net(torch.from_numpy(img), torch.from_numpy(grid))
        for tr in (False, True):
            for fh in (False, True):
                for fw in (False, True):
                    pred = logits_to_label_map(out, dz=args.dz, transpose=tr,
                                               flip_h=fh, flip_w=fw)
                    if pred.shape != gt.shape:
                        continue
                    rows.setdefault((tr, fh, fw), []).append(_miou(pred, gt))

    ranked = sorted(rows.items(), key=lambda kv: -np.mean(kv[1]))
    print('samples: %d' % args.samples)
    print('NOTE: this sweep ranks layouts by mIoU on whatever checkpoint you '
          'pass in. With an undertrained model the ranking has no meaning; the '
          'orientation itself is fixed geometrically by '
          'tools/probe_depth_supervision.py (GT-projection coverage). Use this '
          'tool only to confirm a trained model prefers the same layout.')
    print('%-10s %-7s %-7s %8s' % ('transpose', 'flip_h', 'flip_w', 'mIoU'))
    for (tr, fh, fw), vals in ranked:
        print('%-10s %-7s %-7s %8.2f' % (tr, fh, fw, float(np.mean(vals))))
    best = ranked[0][0]
    print('\nbest: transpose=%s flip_h=%s flip_w=%s (%.2f)'
          % (best[0], best[1], best[2], float(np.mean(ranked[0][1]))))
    print('current DEFAULT_LAYOUT is applied by the detector; update '
          'DEFAULT_LAYOUT in edge/utils/occ_layout.py to the winner once a '
          'fully trained model confirms it.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
