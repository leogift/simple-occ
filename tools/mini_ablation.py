#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run one mini single-variable ablation with the trainer's --set switches.

Mini is for relative comparisons only (5/10-fold scene CV), never for the
final full Occ3D accuracy claim.  This wrapper only builds the command; it
does not alter the model defaults.
"""
import argparse
import json
import os
import subprocess
import sys

VARIANTS = {
    'baseline': [],
    'zfold_learned': ['height_fusion=learned'],
    'depth_off': ['depth_weighted=false'],
    'depth_additive': ['depth_weighted=false', 'depth_feat=true'],
    'gsdl_off': ['depth_gt_mix=false'],
    'gate_logit': ['gate_mode=logit'],
    'focal_softmax': ['focal_form=softmax', 'focal_center_weight=false'],
    'super16': ['depth_super_bins=16'],
    'floor005': ['depth_floor=0.05'],
    'floor02': ['depth_floor=0.2'],
    'class_inverse': ['class_weight_mode=inverse_freq'],
    'depth_w05': ['depth_weight=0.5'],
    'class_inverse_depth_w05': ['class_weight_mode=inverse_freq',
                                'depth_weight=0.5'],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--list', action='store_true', help='list variants and exit')
    ap.add_argument('--variant', default='baseline', choices=sorted(VARIANTS))
    ap.add_argument('--config', default='projects/configs/gsdocc_edge_regnet.py')
    ap.add_argument('--data-root', required=False,
                    default=os.path.expanduser('~/Downloads/v1.0-mini'))
    ap.add_argument('--gt-root', default=None)
    ap.add_argument('--out-root', default='work_dirs/mini_ablation')
    ap.add_argument('--folds', type=int, default=5,
                    help='scene CV folds; 10 = leave-one-scene-out; 0 = off')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=float, default=10)
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--val-samples', type=int, default=40)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.list:
        print('\n'.join(sorted(VARIANTS)))
        return 0

    gt_root = args.gt_root or os.path.join(args.data_root, 'gts')
    out_dir = os.path.join(args.out_root, args.variant,
                           'fold%d' % args.fold)
    cmd = [sys.executable, 'tools/train_edge_mini.py',
           '--from-config', args.config,
           '--data-root', args.data_root, '--gt-root', gt_root,
           '--out-dir', out_dir, '--device', args.device,
           '--seed', str(args.seed), '--epochs', str(args.epochs),
           '--val-samples', str(args.val_samples),
           '--val-every-epochs', '1', '--ckpt-every-epochs', '1']
    if args.folds and args.folds > 1:
        cmd += ['--cv-folds', str(args.folds), '--cv-fold', str(args.fold)]
    if args.max_steps is not None:
        cmd += ['--max-steps', str(args.max_steps)]
    for item in VARIANTS[args.variant]:
        cmd += ['--set', item]
    print(' '.join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


if __name__ == '__main__':
    sys.exit(main())
