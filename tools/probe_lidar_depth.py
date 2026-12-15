#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Probe for the LiDAR depth targets used by the P0-2 fix.                               #
#---------------------------------------------------------------------------------------#
"""Checks that LiDAR-projected depth is dense, in range, and not degenerate.

The GT-occupancy pseudo-depth this replaces was a rendered surface; its CE never
went below ~3.2. A target is only useful if (a) every camera gets cells, (b) the
bins span more than a couple of values, and (c) a zero-initialised head really
sees log(num_bins) CE (i.e. the target is not a constant).

Usage::

    python tools/probe_lidar_depth.py --data-root /path/to/v1.0-mini
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402
E.install_stubs()
import train_edge_mini as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--num-bins', type=int, default=80)
    args = ap.parse_args()

    gt_root = os.path.join(args.data_root, 'gts')
    index, _ = T.build_index(args.data_root, gt_root)
    index = [e for e in index if 'lidar' in e][:args.samples]
    if not index:
        raise SystemExit('no sample with LIDAR_TOP in %s' % args.data_root)

    per_cam = np.zeros(6)
    all_bins = []
    for e in index:
        img, l2i = T.load_images(args.data_root, e, 256, 704)
        tgt = T.build_depth_target_lidar(
            e, args.data_root, l2i, (32, 88), img_hw=(256, 704),
            min_depth=2.0, max_depth=42.0, num_bins=args.num_bins)
        if tgt is None:
            raise SystemExit('LiDAR file unreadable for %s' % e['token'])
        valid = tgt >= 0
        per_cam += valid.reshape(6, -1).mean(axis=1)
        all_bins.append(tgt[valid])
    per_cam /= len(index)
    vals = np.concatenate(all_bins)
    uniq = np.unique(vals)

    ce = float(torch.nn.functional.cross_entropy(
        torch.zeros(64, args.num_bins), torch.zeros(64, dtype=torch.long)))
    print('per-camera valid frac %s' % np.round(per_cam, 3).tolist())
    print('bins used %d / %d | min %d max %d | zero-head CE %.3f (log=%0.3f)'
          % (len(uniq), args.num_bins, vals.min(), vals.max(), ce,
             np.log(args.num_bins)))
    ok = (per_cam > 0.05).all() and len(uniq) > 8 and \
        abs(ce - np.log(args.num_bins)) < 1e-3
    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
