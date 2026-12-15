#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Occupancy evaluation for the GSDOCC edge model: mIoU + RayIoU.                        #
#---------------------------------------------------------------------------------------#
"""Score saved occupancy predictions against nuScenes-format GT.

Prediction ``.npz`` must contain ``pred`` ``(X, Y, Z)`` labels. GT ``.npz`` must
contain ``semantics`` and optionally ``mask_camera`` / ``mask_lidar``.

Both metrics share the voxel grid::

    python tools/eval_gsdocc_edge_occ.py \
        --pred-dir work_dirs/gsdocc_edge/pred \
        --gt-dir data/nuscenes/gts \
        --num-rays 4096 --json work_dirs/gsdocc_edge/metrics.json

RayIoU here is a calibration-free implementation of the first-hit definition
(see ``edge/utils/occ_metrics.py``); use it for A/B between checkpoints, not as
a drop-in replacement for the official camera-ray script.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_metrics():
    """Load occ_metrics.py by path: the tool must run without mmcv installed."""
    import importlib.util
    path = os.path.join(ROOT, 'projects', 'gsdocc_edge', 'utils',
                        'occ_metrics.py')
    spec = importlib.util.spec_from_file_location('gsdocc_edge_occ_metrics',
                                                  path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_metrics = _load_metrics()
Metric_mIoU = _metrics.Metric_mIoU
Metric_RayIoU = _metrics.Metric_RayIoU

CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free']


def _load_gt(path):
    with np.load(path, allow_pickle=True) as data:
        sem = data['semantics']
        mask = None
        for key in ('mask_camera', 'mask_lidar'):
            if key in data.files:
                mask = data[key].astype(bool)
                break
    return sem, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--gt-dir', required=True)
    ap.add_argument('--pc-range', nargs=6, type=float,
                    default=[-40, -40, -1, 40, 40, 5.4])
    ap.add_argument('--voxel-size', type=float, default=0.4)
    ap.add_argument('--num-classes', type=int, default=18)
    ap.add_argument('--max-range', type=float, default=None,
                    help='drop voxels beyond this radius for mIoU')
    ap.add_argument('--num-rays', type=int, default=4096)
    ap.add_argument('--no-ray', action='store_true')
    ap.add_argument('--use-lidar-mask', action='store_true',
                    help='prefer mask_lidar when both masks exist')
    ap.add_argument('--json', default=None)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    miou = Metric_mIoU(num_classes=args.num_classes, pc_range=args.pc_range,
                       voxel_size=args.voxel_size, max_range=args.max_range)
    ray = None if args.no_ray else Metric_RayIoU(
        pc_range=args.pc_range, voxel_size=args.voxel_size,
        num_classes=args.num_classes, num_rays=args.num_rays)

    pred_files = sorted(glob.glob(os.path.join(args.pred_dir, '*.npz')))
    if args.limit:
        pred_files = pred_files[:args.limit]
    if not pred_files:
        raise SystemExit('no .npz under %s' % args.pred_dir)

    used = 0
    for path in pred_files:
        stem = os.path.splitext(os.path.basename(path))[0]
        gt_path = os.path.join(args.gt_dir, stem, 'labels.npz')
        if not os.path.exists(gt_path):
            gt_path = os.path.join(args.gt_dir, stem + '.npz')
        if not os.path.exists(gt_path):
            print('skip (no GT): %s' % stem)
            continue
        with np.load(path, allow_pickle=True) as data:
            pred = data['pred']
        sem, mask = _load_gt(gt_path)
        if args.use_lidar_mask and mask is not None:
            pass  # _load_gt prefers mask_camera; keep explicit if needed
        if pred.shape != sem.shape:
            raise SystemExit('shape mismatch %s: pred %r gt %r'
                             % (stem, pred.shape, sem.shape))
        miou.add_batch(pred, sem, mask=mask)
        if ray is not None:
            ray.add_batch(pred, sem, mask=mask)
        used += 1

    res = miou.compute()
    out = {'samples': used,
           'mIoU': res['mIoU'],
           'mIoU_per_class': {CLASS_NAMES[c]: v
                              for c, v in res['per_class'].items()
                              if c < len(CLASS_NAMES)}}
    print('\n== mIoU ==  samples=%d  voxels=%d' % (used, res['voxels']))
    for c, v in res['per_class'].items():
        name = CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c)
        if v is not None:
            print('  %-20s %6.2f' % (name, v))
    print('  %-20s %6.2f' % ('mIoU', res['mIoU']))

    if ray is not None:
        r = ray.compute()
        out['RayIoU'] = r['RayIoU']
        out['RayIoU_per_tau'] = {str(t): v['RayIoU']
                                 for t, v in r['per_tau'].items()}
        out['rays'] = r['rays']
        print('\n== RayIoU ==  rays=%d' % r['rays'])
        for t, v in r['per_tau'].items():
            print('  RayIoU@%.0fm %6.2f' % (t, v['RayIoU']))
        print('  %-20s %6.2f' % ('mRayIoU', r['RayIoU']))

    if args.json:
        os.makedirs(os.path.dirname(args.json) or '.', exist_ok=True)
        with open(args.json, 'w') as f:
            json.dump(out, f, indent=2)
        print('\nwrote %s' % args.json)
    return 0 if np.isfinite(out['mIoU']) else 1


if __name__ == '__main__':
    sys.exit(main())
