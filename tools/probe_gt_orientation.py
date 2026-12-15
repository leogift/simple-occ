#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Decide the GT<->ego orientation from ego-motion, not from coverage or mIoU fitting.   #
#---------------------------------------------------------------------------------------#
"""Which 2x2 signed permutation maps GT (row, col) to ego (x, y)?

Coverage can separate ``transpose`` (17x margin) but not a mirror: mirroring y
only swaps the left and right cameras. LiDAR cross-checking failed too (the GT is
a voxelised semantic volume; agreement is ~12% for every orientation).

Ego motion is the independent source of truth:

1. for two consecutive samples in a scene, ``d = R1^T (t2 - t1)`` gives the
   displacement in the first sample's ego frame -- no orientation assumption;
2. the occupancy content shifts by ``-d`` in the ego frame, so the *observed*
   pixel shift of the GT occupancy must equal ``-M d`` for the correct mapping
   ``M``;
3. fit all 8 signed permutations and compare residuals. A 3x improvement picks
   the winner; less than that is reported as inconclusive rather than guessed.

Usage::

    python tools/probe_gt_orientation.py --data-root /path/to/v1.0-mini
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CELL = 0.4          # GT voxel size (200 cells over 80 m)
PC_RANGE = (-40.0, -40.0, -1.0, 40.0, 40.0, 5.4)


def _load(path):
    with open(path) as f:
        return json.load(f)


def quat_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], np.float64)


def occupancy_2d(path):
    with np.load(path) as d:
        sem = d['semantics']
    occ = (sem != 17) & (sem != 255)          # 17 = free, 255 = ignore
    return occ.max(axis=2).astype(np.float32)  # (200, 200) max over height


def shift_of(a, b):
    """Return ``-s`` where ``b`` is ``a`` shifted by ``s``.

    Verified on synthetic shifts: ``shift_of(a, roll(a, +3, +5))`` returns
    ``(-3, -5)``. The probe's prediction must use the same convention -- an
    inverted sign silently fits ``-M`` instead of ``M`` (which is exactly what
    happened on the first run: it reported ``rows_-x_cols_y`` at 0.86 while the
    true mapping ``rows_x_cols_y`` sat at 16.55, i.e. twice the motion).
    """
    a = a - a.mean()
    b = b - b.mean()
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    cc = np.fft.irfft2(fa * np.conj(fb), s=a.shape)
    idx = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dr = idx[0] if idx[0] <= a.shape[0] // 2 else idx[0] - a.shape[0]
    dc = idx[1] if idx[1] <= a.shape[1] // 2 else idx[1] - a.shape[1]
    return int(dr), int(dc)


CANDIDATES = {
    'rows_x_cols_y':       np.array([[1, 0], [0, 1]]),
    'rows_x_cols_-y':      np.array([[1, 0], [0, -1]]),
    'rows_-x_cols_y':      np.array([[-1, 0], [0, 1]]),
    'rows_-x_cols_-y':     np.array([[-1, 0], [0, -1]]),
    'rows_y_cols_x':       np.array([[0, 1], [1, 0]]),
    'rows_y_cols_-x':      np.array([[0, 1], [-1, 0]]),
    'rows_-y_cols_x':      np.array([[0, -1], [1, 0]]),
    'rows_-y_cols_-x':     np.array([[0, -1], [-1, 0]]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--gt-root', default=None)
    ap.add_argument('--max-pairs', type=int, default=60)
    ap.add_argument('--min-shift', type=float, default=1.5,
                    help='skip pairs whose ego displacement is too small to '
                         'discriminate a mirror (metres)')
    args = ap.parse_args()
    gt_root = args.gt_root or os.path.join(args.data_root, 'gts')

    samples = {s['token']: s for s in _load(os.path.join(
        args.data_root, 'v1.0-mini', 'sample.json'))}
    sdata = _load(os.path.join(args.data_root, 'v1.0-mini', 'sample_data.json'))
    poses = {p['token']: p for p in _load(os.path.join(
        args.data_root, 'v1.0-mini', 'ego_pose.json'))}
    scenes = {s['token']: s['name'] for s in _load(os.path.join(
        args.data_root, 'v1.0-mini', 'scene.json'))}

    # one ego pose per sample (every camera of a sample shares it)
    pose_of = {}
    for d in sdata:
        tok = d['sample_token']
        if tok not in pose_of and d.get('is_key_frame'):
            pose_of[tok] = poses[d['ego_pose_token']]

    # group keyframes by scene, sorted by timestamp
    by_scene = {}
    for tok, smp in samples.items():
        if tok not in pose_of:
            continue
        by_scene.setdefault(smp['scene_token'], []).append(tok)
    for v in by_scene.values():
        v.sort(key=lambda t: samples[t]['timestamp'])

    rows = []
    for scene_tok, toks in by_scene.items():
        scene = scenes.get(scene_tok, '?')
        for a, b in zip(toks, toks[1:]):
            ga = os.path.join(gt_root, scene, a, 'labels.npz')
            gb = os.path.join(gt_root, scene, b, 'labels.npz')
            if not (os.path.exists(ga) and os.path.exists(gb)):
                continue
            pa, pb = pose_of[a], pose_of[b]
            R1 = quat_to_mat(pa['rotation'])
            d = R1.T @ (np.asarray(pb['translation']) - np.asarray(pa['translation']))
            if np.hypot(d[0], d[1]) < args.min_shift:
                continue
            obs = shift_of(occupancy_2d(ga), occupancy_2d(gb))
            rows.append((np.asarray(obs, np.float64), d[:2] / CELL))
            if len(rows) >= args.max_pairs:
                break
        if len(rows) >= args.max_pairs:
            break

    if len(rows) < 5:
        print('only %d usable pairs (need >=5 with |shift| >= %.1f m); '
              'INCONCLUSIVE' % (len(rows), args.min_shift))
        return 1

    print('pairs: %d  (ego displacement median %.2f m)'
          % (len(rows), float(np.median([np.hypot(*(p * CELL)) for _, p in rows]))))
    scores = {}
    for name, M in CANDIDATES.items():
        # content shifts by -d in the ego frame; the mapping then re-expresses it
        res = []
        for obs, d_cells in rows:
            pred = M @ d_cells
            res.append(float(np.hypot(*(obs - pred))))
        scores[name] = float(np.median(res))

    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    for name, r in ranked:
        print('  %-18s median residual %6.2f cells  %s'
              % (name, r, '<- best' if name == ranked[0][0] else ''))

    # Split the decision into the part this data can settle and the part it
    # cannot. A candidate's "class" is its first axis mapping, e.g.
    # rows_x_cols_y and rows_x_cols_-y are the same class: they differ only in
    # the sign of y, which lateral motion barely constrains.
    def cls(name):
        return name.split('_cols_')[0]

    best_per_class = {}
    for name, r in ranked:
        best_per_class.setdefault(cls(name), r)
    order = sorted(best_per_class.items(), key=lambda kv: kv[1])
    best_cls, best_r = order[0]
    runner_cls, runner_r = order[1]
    margin = runner_r / max(best_r, 1e-6)
    print('\nbest class: %s (%.2f cells) | margin over next class (%s, %.2f): %.1fx'
          % (best_cls, best_r, runner_cls, runner_r, margin))

    if margin < 3.0:
        print('==> INCONCLUSIVE even on the axis+sign; keep the layout as a '
              'documented assumption')
        return 1

    print('==> DECIDED: rows map to %s' % best_cls.split('_')[-1])
    within = [n for n in scores if cls(n) == best_cls]
    spread = max(scores[n] for n in within) / max(min(scores[n] for n in within), 1e-6)
    if spread < 1.05:
        print('    y sign NOT decided (within-class spread %.2fx): lateral motion '
              'is too small. Keep flip_w as a documented assumption.'
              % spread)
    else:
        print('    y sign decided inside the class (spread %.2fx): %s'
              % (spread, min(within, key=lambda n: scores[n])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
