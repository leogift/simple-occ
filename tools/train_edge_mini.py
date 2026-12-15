#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Minimal trainer for the GSDOCC edge model on a nuScenes-mini drop (CPU-friendly).     #
#---------------------------------------------------------------------------------------#
"""Train and validate the edge model on a raw nuScenes folder, without mmcv/mmdet3d.

Why this exists
---------------
The full mmdet3d stack (mmcv 1.x + mmdet + mmseg + mmdet3d ops) has no
cp310/aarch64 wheels and would need a source build including C++ ops. This
trainer reads the nuScenes JSON tables directly and drives the *real* edge
modules (backbone / neck / ConstantSimpleBEV / occupancy head) and the *real*
loss functions, so training finds model- and loss-level bugs without the stack.

What it does NOT cover: the mmdet3d dataset wrapper, ``BuildBEVGrid`` inside the
pipeline, and the config-driven builder. Geometry here uses the same
``build_lidar2img`` + ``build_constant_grid`` code, driven by raw calibration.

Resolution is configurable and defaults to a reduced setting so a CPU can run
enough iterations to exercise every code path. This is a pipeline/debug run,
not a quality result.

Usage::

    python tools/train_edge_mini.py \
        --data-root /Users/dora/Downloads/v1.0-mini \
        --gt-root /Users/dora/Downloads/v1.0-mini/gts \
        --iters 200 --val-every 100
"""
import argparse
import contextlib
import gc
import json
import math
import os
import queue
import sys
import threading
import time

# Apple MPS has no kernel for a few ops (3-D pooling, some pad/gather forms).
# Without this, the first missing kernel raises instead of falling back, so the
# variable is set before ``import torch`` where the backend reads it.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402

CAMS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
        'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
PC_RANGE = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
MEAN = np.array([123.675, 116.28, 103.53], np.float32) / 255.0
STD = np.array([58.395, 57.12, 57.375], np.float32) / 255.0


def _mps_available():
    """False on torch builds/OSes without the MPS backend."""
    backend = getattr(torch.backends, 'mps', None)
    return bool(backend is not None and backend.is_available())


def _release_device_cache(device):
    """Drop Python cycles and cached accelerator blocks after a large phase.

    The caching allocators keep freed blocks in the driver until empty_cache();
    Python's cyclic garbage can also keep temporary validation/checkpoint
    objects alive.  Neither changes the model state; this only releases memory.
    """
    gc.collect()
    if device.type == 'mps' and hasattr(torch, 'mps'):
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# nuScenes tables
# --------------------------------------------------------------------------- #
def _load_table(root, name):
    with open(os.path.join(root, 'v1.0-mini', name + '.json')) as f:
        return json.load(f)


def quat_to_mat(q):
    """nuScenes quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def build_index(data_root, gt_root):
    """Return a list of samples that have all 6 cameras and an occupancy GT."""
    samples = _load_table(data_root, 'sample')
    sample_data = _load_table(data_root, 'sample_data')
    scenes = {s['token']: s['name'] for s in _load_table(data_root, 'scene')}
    calib = {c['token']: c for c in _load_table(data_root, 'calibrated_sensor')}
    sensors = {s['token']: s['channel'] for s in _load_table(data_root, 'sensor')}
    # ``sample_data`` has no ``channel`` field; it lives on the sensor row that
    # the calibrated_sensor points at.
    calib_channel = {c['token']: sensors[c['sensor_token']]
                     for c in calib.values()}

    by_sample = {}
    for sd in sample_data:
        if not sd['is_key_frame']:
            continue
        channel = calib_channel.get(sd['calibrated_sensor_token'])
        if channel is None:
            continue
        by_sample.setdefault(sd['sample_token'], {})[channel] = sd

    index, skipped = [], 0
    for s in samples:
        token = s['token']
        scene = scenes[s['scene_token']]
        gt_path = os.path.join(gt_root, scene, token, 'labels.npz')
        if not os.path.exists(gt_path):
            skipped += 1
            continue
        cams = by_sample.get(token, {})
        if any(c not in cams for c in CAMS):
            skipped += 1
            continue
        lidar = cams.get('LIDAR_TOP')
        entry = dict(token=token, scene=scene, gt=gt_path,
                     cams={c: cams[c] for c in CAMS},
                     calib={c: calib[cams[c]['calibrated_sensor_token']]
                            for c in CAMS})
        if lidar is not None:
            entry['lidar'] = dict(
                path=lidar['filename'],
                calib=calib[lidar['calibrated_sensor_token']])
        index.append(entry)
    return index, skipped


def dataset_class_frequencies(index, num_cls=18):
    """Voxel counts per class over the training split, from the GT actually used.

    The head's ``counts_log`` weights were built from a hard-coded nuScenes
    table; on mini that table describes a different distribution and the
    weights only spanned 1.8x. Scanning the split costs one pass over the npz
    files and makes the balancing follow the data in front of us.
    """
    counts = np.zeros(num_cls, np.int64)
    for entry in index:
        with np.load(entry['gt'], allow_pickle=False) as data:
            sem = data['semantics']
            mask = data['mask_camera'].astype(bool) \
                if 'mask_camera' in data.files else np.ones_like(sem, bool)
        v = sem[mask].ravel()
        v = v[(v >= 0) & (v < num_cls)]
        counts += np.bincount(v, minlength=num_cls)[:num_cls]
    return counts.astype(np.float64)


# --------------------------------------------------------------------------- #
# Sample loading
# --------------------------------------------------------------------------- #
def post_from_aug(resize, crop, flip, rotate):
    """``(post_rot 3x3, post_tran 3)`` for one camera.

    Ported line by line from
    ``projects/gsdocc_edge/datasets/pipelines/loading.py::img_transform`` so the
    standalone trainer can apply the same geometric augmentation as the config
    path. ``tools/probe_aug_equivalence.py`` compares this against the torch
    implementation on random draws -- the port is not trusted on inspection.
    """
    post_rot = np.array([[resize, 0.0], [0.0, resize]], np.float32)
    post_tran = np.array([-crop[0], -crop[1]], np.float32)
    if flip:
        A = np.array([[-1.0, 0.0], [0.0, 1.0]])
        b = np.array([crop[2] - crop[0], 0.0])
        post_rot = A @ post_rot
        post_tran = A @ post_tran + b
    th = rotate / 180.0 * np.pi
    A = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    b = np.array([crop[2] - crop[0], crop[3] - crop[1]], np.float32) / 2.0
    b = A @ (-b) + b
    post_rot = A @ post_rot
    post_tran = A @ post_tran + b
    out_rot = np.eye(3, dtype=np.float32)
    out_rot[:2, :2] = post_rot
    out_tran = np.zeros(3, np.float32)
    out_tran[:2] = post_tran
    return out_rot, out_tran


def sample_aug(sizes, img_h, img_w, rng, jitter=(-0.06, 0.11),
               rot=(-5.4, 5.4), flip_p=0.5):
    """One ``(resize, resize_dims, crop, flip, rotate)`` per camera.

    Same distribution as ``PrepareImageInputs.sample_augmentation``: the scale
    targets the image width, the crop is placed at a random offset, flip and
    rotation are optional.
    """
    augs = []
    for (w, h) in sizes:
        resize = float(img_w) / float(w) + rng.uniform(*jitter)
        rw, rh = int(w * resize), int(h * resize)
        crop_h = rh - img_h
        crop_w = int(rng.uniform(0, max(0, rw - img_w)))
        crop = (crop_w, crop_h, crop_w + img_w, crop_h + img_h)
        augs.append((resize, (rw, rh), crop, bool(rng.uniform() < flip_p),
                     float(rng.uniform(*rot))))
    return augs


def apply_aug(img, aug):
    """PIL image -> (augmented PIL image, post_rot, post_tran)."""
    resize, resize_dims, crop, flip, ang = aug
    im = img.resize(resize_dims, Image.BILINEAR).crop(crop)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if abs(ang) > 1e-6:
        im = im.rotate(ang)
    rot, tran = post_from_aug(resize, crop, flip, ang)
    return im, rot, tran


AUG_CFG = {}


def load_images(data_root, entry, img_h, img_w, aug_rng=None):
    imgs, rots, trans, intrins, post_rots, post_trans = [], [], [], [], [], []
    sizes = None
    if aug_rng is not None:
        sizes = []
        for cam in CAMS:
            with Image.open(os.path.join(data_root, entry['cams'][cam]['filename'])) as im:
                sizes.append(im.size)
        augs = sample_aug(sizes, img_h, img_w, aug_rng,
                          jitter=AUG_CFG.get('jitter', (-0.06, 0.11)),
                          rot=AUG_CFG.get('rot', (-5.4, 5.4)),
                          flip_p=AUG_CFG.get('flip_p', 0.5))
    else:
        augs = [None] * len(CAMS)
    for cam, aug in zip(CAMS, augs):
        path = os.path.join(data_root, entry['cams'][cam]['filename'])
        im = Image.open(path).convert('RGB')
        ow, oh = im.size
        if aug is None:
            # Same base geometry as the config's test pipeline: scale to the
            # target width, then crop ``img_h`` rows. The old squash-to-(h,w)
            # distorted the aspect ratio, so a checkpoint trained here and one
            # trained through the config never saw the same projection.
            rs = float(img_w) / float(ow)
            rh = int(oh * rs)
            if rh < img_h:              # source shorter than the crop: scale up
                rs = float(img_h) / float(oh)
                rh = img_h
            rw = int(round(ow * rs))
            aug = (rs, (rw, rh), (0, rh - img_h, min(img_w, rw), rh), False, 0.0)
            im, post_rot, post_tran = apply_aug(im, aug)
        else:
            im, post_rot, post_tran = apply_aug(im, aug)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        imgs.append(arr.transpose(2, 0, 1))

        cs = entry['calib'][cam]
        rots.append(quat_to_mat(cs['rotation']))                 # cam -> ego
        trans.append(np.asarray(cs['translation'], np.float64))
        intrins.append(np.asarray(cs['camera_intrinsic'], np.float64))
        post_rots.append(post_rot)
        post_trans.append(post_tran)

    from projects.gsdocc_edge.datasets.pipelines.bev_grid import \
        build_lidar2img
    lidar2img = build_lidar2img(rots, trans, intrins, post_rots, post_trans,
                                None)
    return np.stack(imgs), lidar2img


# ``depth_ce_c_0`` is deliberately NOT here: with uncertainty weighting the
# balancer learns a large sigma for the noisy aux depth term and exp(-s) ate the
# configured 0.5 down to 0.25 within 500 steps. Depth keeps a fixed multiplier
# and is added to the total outside the balancer.
LOSS_TERMS = [
    'loss_voxel_ce_c_0', 'loss_voxel_sem_scal_c_0', 'loss_voxel_geo_scal_c_0',
    'loss_voxel_lovasz_c_0', 'loss_voxel_surface_c_0',
    'loss_voxel_geo_bce_c_0',
]


def build_depth_target(gt, lidar2img, feat_hw, img_hw=(256, 704),
                       layout=(True, False, False),
                       min_depth=2.0, max_depth=42.0, num_bins=80):
    """Pseudo-depth for each camera from GT occupancy, at feature resolution.

    ``gt`` is the evaluation-frame label volume; ``layout`` says how to read it
    as lidar coordinates: ``(transpose, flip_x, flip_y)``, applied as
    ``rows <-> x`` when transposed, then optional axis mirrors.

    The default (True, False, False) matches ``probe_depth_supervision.LAYOUT``.
    ``transpose`` is measured (front coverage 0.59 with it, 0.013 without, on real
    mini frames); ``flip_y`` is NOT decidable from coverage, but the trainer and
    the probe agreeing on one value matters more than which value: before this,
    the trainer mirrored y while the probe documented no mirror.
    """
    Hg, Wg, Dg = gt.shape
    pc = PC_RANGE
    valid = (gt >= 1) & (gt <= 16)              # objects + ground; not 0/17/255
    occ = np.argwhere(valid)
    # A frame can have >600k occupied voxels; expanding all of them per camera
    # in float64 is what got the trainer OOM-killed. 60k is far more than the
    # number of feature cells (32x88=2816) and keeps the step allocation flat.
    if len(occ) > 60000:
        sel = np.random.default_rng(0).choice(len(occ), 60000, replace=False)
        occ = occ[sel]
    fh, fw = feat_hw
    targets = np.full((len(lidar2img), fh, fw), -1, np.int64)
    if not len(occ):
        return targets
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
    P = np.stack([x, y, z, np.ones_like(x)], 1).astype(np.float32)
    step = (max_depth - min_depth) / num_bins
    for k in range(len(lidar2img)):
        p = P @ np.asarray(lidar2img[k], np.float32).T
        d = p[:, 2]
        u = p[:, 0] / np.maximum(d, 1e-6)
        v = p[:, 1] / np.maximum(d, 1e-6)
        # img_hw comes from the run, not from a constant: the reduced preset is
        # 128x352, and hardcoding 256x704 silently mis-mapped the targets by 2x.
        ih, iw = img_hw
        ok = (d > min_depth) & (d < max_depth) & (u >= 0) & (u < iw) \
            & (v >= 0) & (v < ih)
        if not ok.any():
            continue
        fi = np.clip((v[ok] / float(ih) * fh).astype(int), 0, fh - 1)
        fj = np.clip((u[ok] / float(iw) * fw).astype(int), 0, fw - 1)
        bins = np.clip(((d[ok] - min_depth) / step).astype(int), 0, num_bins - 1)
        # nearest surface wins: take the min depth per feature cell
        order = np.argsort(-d[ok])             # far -> near, later writes win
        tar = targets[k]
        tar[fi[order], fj[order]] = bins[order]
    return targets


def build_depth_target_lidar(entry, data_root, lidar2img, feat_hw,
                             img_hw=(256, 704), min_depth=2.0,
                             max_depth=42.0, num_bins=80):
    """Depth targets from LiDAR points projected into each camera.

    The GT-occupancy pseudo-depth never trained past CE 3.2 (uniform 4.38):
    it is a rendered surface, not a measurement, and most cells get a value
    from the nearest voxel including ground. LiDAR is the same sensor the
    public BEVDet/GSD-OCC depth supervision uses.
    """
    if 'lidar' not in entry:
        return None
    raw = np.fromfile(os.path.join(data_root, entry['lidar']['path']),
                      dtype=np.float32)
    if raw.size % 5:
        return None
    pts = raw.reshape(-1, 5)[:, :3].astype(np.float64)
    cs = entry['lidar']['calib']
    r = quat_to_mat(cs['rotation'])                 # lidar -> ego
    pts = pts @ r.T + np.asarray(cs['translation'], np.float64)
    P = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
    fh, fw = feat_hw
    ih, iw = img_hw
    targets = np.full((len(lidar2img), fh, fw), -1, np.int64)
    step = (max_depth - min_depth) / num_bins
    for k in range(len(lidar2img)):
        p = P @ np.asarray(lidar2img[k], np.float64).T
        d = p[:, 2]
        u = p[:, 0] / np.maximum(d, 1e-6)
        v = p[:, 1] / np.maximum(d, 1e-6)
        ok = (d > min_depth) & (d < max_depth) & (u >= 0) & (u < iw) \
            & (v >= 0) & (v < ih)
        if not ok.any():
            continue
        fi = np.clip((v[ok] / float(ih) * fh).astype(int), 0, fh - 1)
        fj = np.clip((u[ok] / float(iw) * fw).astype(int), 0, fw - 1)
        bins = np.clip(((d[ok] - min_depth) / step).astype(int),
                       0, num_bins - 1)
        order = np.argsort(-d[ok])              # far -> near, nearest wins
        tar = targets[k]
        tar[fi[order], fj[order]] = bins[order]
    return targets


_EGO = {}


def build_prev_map(index):
    """token -> previous sample entry in the same scene (None at sequence start)."""
    prev, last = {}, {}
    for e in index:
        prev[e['token']] = last.get(e['scene'])
        last[e['scene']] = e
    return prev


def ego_shift_metres(prev_entry, entry, data_root):
    """Ego displacement of ``entry`` relative to ``prev_entry`` (metres, ego frame)."""
    if not _EGO:
        for p in _load_table(data_root, 'ego_pose'):
            _EGO[p['token']] = p
    a = _EGO[prev_entry['cams']['CAM_FRONT']['ego_pose_token']]
    b = _EGO[entry['cams']['CAM_FRONT']['ego_pose_token']]
    R_prev = quat_to_mat(a['rotation'])
    R_cur = quat_to_mat(b['rotation'])
    d = R_prev.T @ (np.asarray(b['translation'], np.float64)
                    - np.asarray(a['translation'], np.float64))
    # yaw delta between the two ego frames (B2). R_d = R_prev^T R_cur is a pure
    # z-rotation for a ground vehicle; its (1,0) component gives the angle.
    R_d = R_prev.T @ R_cur
    dyaw = float(np.arctan2(R_d[1, 0], R_d[0, 0]))
    return float(d[0]), float(d[1]), dyaw


def warp_bev(prev_bev, dx_cells, dy_cells, dyaw=0.0):
    """Warp the previous BEV into the current ego frame (translation only).

    Convention: a static point at BEV cell ``x`` in the previous frame is at
    ``x - dx`` now, so the current value at ``x`` is read from the previous frame
    at ``x + dx``. Sub-pixel: bilinear. Rotation is ignored -- over one 0.5 s
    frame the yaw change is small, but this is a documented v1 limitation.
    """
    B, C, H, W = prev_bev.shape
    ys = torch.arange(H, device=prev_bev.device, dtype=torch.float32) \
        .view(1, H, 1).expand(1, H, W)
    xs = torch.arange(W, device=prev_bev.device, dtype=torch.float32) \
        .view(1, 1, W).expand(1, H, W)
    # Rotation is about the BEV centre (cell (W-1)/2, (H-1)/2), not the corner:
    # rotating about the corner throws the whole map out of frame.
    #   x_prev = R(dyaw) * x_cur + d   (cell units)
    c = float(np.cos(dyaw))
    sn = float(np.sin(dyaw))
    cxs = xs - (W - 1) * 0.5
    cys = ys - (H - 1) * 0.5
    sx = c * cxs - sn * cys + (W - 1) * 0.5 + float(dx_cells)
    sy = sn * cxs + c * cys + (H - 1) * 0.5 + float(dy_cells)
    gx = 2.0 * sx / (W - 1) - 1.0                 # cols <-> x
    gy = 2.0 * sy / (H - 1) - 1.0                 # rows <-> y
    grid = torch.stack([gx, gy], -1).repeat(B, 1, 1, 1)   # (B, H, W, 2)
    return torch.nn.functional.grid_sample(
        prev_bev, grid, mode='bilinear', align_corners=True, padding_mode='zeros')


def temporal_inputs(net, entry, prev_of, args, device):
    """Previous-frame BEV, warped into the current ego frame, or None."""
    if int(args.temporal_frames) <= 1 or not prev_of:
        return None
    prev = prev_of.get(entry['token'])
    if prev is None:
        return None
    pimg, pl2i = load_images(args.data_root, prev, args.img_h, args.img_w)
    pgrid, _ = build_grid(pl2i, args.bev, args.bev, args.num_z,
                          args.img_h, args.img_w,
                          include_depth=bool(getattr(args, 'depth_weighted', False)),
                          depth_scale=float(getattr(args, 'depth_max', 42.0)))
    with torch.no_grad():
        pbev = net.encode_bev(torch.from_numpy(pimg).to(device),
                              torch.from_numpy(pgrid).to(device), None)
    dx, dy, dyaw = ego_shift_metres(prev, entry, args.data_root)
    cell = (PC_RANGE[3] - PC_RANGE[0]) / float(args.bev)
    return warp_bev(pbev, dx / cell, dy / cell, dyaw)


def load_gt(entry, out_hw, dz):
    with np.load(entry['gt'], allow_pickle=False) as data:
        sem = data['semantics']
        mask = data['mask_camera'].astype(bool)
    fx = sem.shape[0] // out_hw
    fy = sem.shape[1] // out_hw
    fz = sem.shape[2] // dz
    sem = sem[::fx, ::fy, ::fz][:out_hw, :out_hw, :dz]
    mask = mask[::fx, ::fy, ::fz][:out_hw, :out_hw, :dz]
    sem = np.where(mask, sem, 255).astype(np.int64)
    return sem


def build_grid(lidar2img, bev_h, bev_w, num_z, img_h, img_w,
               include_depth=False, depth_scale=42.0):
    import edge_imports
    bev_grid = edge_imports.bev_grid()
    payload = bev_grid.build_constant_grid(
        pc_range=PC_RANGE, bev_h=bev_h, bev_w=bev_w, num_z=num_z,
        lidar2img=lidar2img, input_size=(img_h, img_w), stride=8,
        cam_names=list(CAMS), half_pixel='exact', include_valid=True,
        include_depth=include_depth, depth_scale=depth_scale)
    # Per-camera coverage: an aggregate hides one dead camera (a 100%-invalid
    # front cam still averages out over the rig). Same lesson as the LaneSegNet
    # LUT check -- log every camera, not just the mean.
    valid = payload['valid']
    per_cam = valid.reshape(valid.shape[0], -1).mean(axis=1)
    return (payload['grid'].astype(np.float32),
            {'per_cam': per_cam.astype(np.float32),
             'overall': float(per_cam.mean())})


class Prefetcher:
    """Decode the next micro-batches on a background thread.

    ``load_images`` is six JPEG decodes + resize + normalise per sample; it runs
    on the CPU while the model runs on the accelerator (MPS or CUDA), so
    overlapping the two removes the idle gap between steps. The queue is bounded, so memory stays at
    ``depth`` samples (~13 MB each at 256x704).
    """

    def __init__(self, train, args, start_step, stop_step, depth=2):
        self.q = queue.Queue(maxsize=max(1, int(depth)))
        self.args = args
        self.train = train
        accum = max(1, int(args.accum))
        start = start_step * accum
        stop = stop_step * accum
        self.thread = threading.Thread(target=self._run, args=(start, stop),
                                       daemon=True)
        self.thread.start()

    def _run(self, start, stop):
        accum = max(1, int(self.args.accum))
        for g in range(start, stop):
            it = g // accum + 1
            idx = g % len(self.train)
            entry = self.train[idx]
            aug_rng = None
            if self.args.aug:
                aug_rng = np.random.default_rng(self.args.seed * 100003 + it)
            try:
                img, l2i = load_images(self.args.data_root, entry,
                                       self.args.img_h, self.args.img_w,
                                       aug_rng=aug_rng)
                self.q.put((img, l2i, entry))
            except Exception as exc:                    # propagate to the caller
                self.q.put(exc)

    def get(self):
        item = self.q.get()
        if isinstance(item, Exception):
            raise item
        return item

    def close(self, timeout=5.0):
        """Wait for the producer and drain its bounded queue.

        Normal training consumes every item, so join() returns immediately.
        Draining after an exception prevents a daemon thread from holding the
        last prefetched images until the process exits.
        """
        self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            while True:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
            self.thread.join(timeout=timeout)


class ModelEMA:
    """Exponential moving average of the floating-point state."""

    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model):
        # Warm-up: early updates move fast, then settle at ``decay``.
        d = min(self.decay, (1.0 + self.num_updates) /
                (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
        self.num_updates += 1

    def state_dict(self):
        return {'shadow': self.shadow, 'num_updates': self.num_updates}

    def load_state_dict(self, state):
        self.shadow = {k: v.clone() for k, v in state['shadow'].items()}
        self.num_updates = int(state.get('num_updates', 0))

    @contextlib.contextmanager
    def apply_to(self, model):
        """Swap EMA weights into ``model`` for evaluation, then restore."""
        if self.num_updates < 50:
            yield
            return
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=False)
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=False)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def evaluate(net, index, args, device, prev_of=None):
    import edge_imports
    logits_to_label_map = edge_imports.occ_layout().logits_to_label_map
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'occ_metrics', os.path.join(ROOT, 'projects', 'gsdocc_edge', 'utils',
                                    'occ_metrics.py'))
    om = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(om)

    voxel = (PC_RANGE[3] - PC_RANGE[0]) / (args.bev * args.upsample)
    miou = om.Metric_mIoU(num_classes=18, pc_range=PC_RANGE, voxel_size=voxel)
    ray = om.Metric_RayIoU(pc_range=PC_RANGE, voxel_size=voxel,
                           num_classes=18, num_rays=args.val_rays)

    net.eval()
    covs, hist = [], np.zeros(18, np.int64)
    for entry in index:
        img, l2i = load_images(args.data_root, entry, args.img_h, args.img_w)
        grid, cov = build_grid(l2i, args.bev, args.bev, args.num_z,
                               args.img_h, args.img_w,
                               include_depth=bool(getattr(args, 'depth_weighted', False)),
                               depth_scale=float(getattr(args, 'depth_max', 42.0)))
        covs.append(cov['per_cam'])
        gt = load_gt(entry, args.bev * args.upsample, args.dz)
        prev_bev = temporal_inputs(net, entry, prev_of, args, device)
        with torch.no_grad():
            logits = net(torch.from_numpy(img).to(device),
                         torch.from_numpy(grid).to(device), prev_bev)
            pred = logits_to_label_map(logits, dz=args.dz)
        hist += np.bincount(pred.astype(np.int64).ravel(), minlength=18)
        miou.add_batch(pred, gt)
        ray.add_batch(pred, gt)
    m = miou.compute()
    r = ray.compute()
    net.train()
    cov = np.stack(covs).mean(0) if covs else np.zeros(len(CAMS))
    return {'mIoU': m['mIoU'], 'RayIoU': r['RayIoU'],
            'RayIoU@1': r['per_tau'][1.0]['RayIoU'],
            'rays': r['rays'], 'voxels': m['voxels'],
            'cov_overall': float(cov.mean()), 'cov_min': float(cov.min()),
            'pred_frac': (hist / max(1, hist.sum())).astype(float).tolist(),
            'per_class': {int(k): (None if v is None else float(v))
                          for k, v in m['per_class'].items()}}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', default='/Users/dora/Downloads/v1.0-mini')
    ap.add_argument('--gt-root', default='/Users/dora/Downloads/v1.0-mini/gts')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'work_dirs',
                                                      'gsdocc_edge_mini'))
    ap.add_argument('--from-config', default=None,
                    help='read geometry and model switches from a config file '
                         '(e.g. projects/configs/gsdocc_edge_regnet.py) so the '
                         'config is the single source of truth. Explicit flags '
                         'still win. The data path stays the JSON loader: the '
                         'config\'s bevdetv2-*.pkl files do not cover mini.')
    ap.add_argument('--preset', default='config',
                    choices=('reduced', 'full', 'config'),
                    help='config: 256x704 / BEV 100 / ch128 (matches the '
                         'regnet config); full: same but ch256; reduced: '
                         '128x352 / BEV 50 / dz8 (CPU debug)')
    # Geometry defaults come from --preset; pass a flag to override one field.
    ap.add_argument('--img-h', type=int, default=None)
    ap.add_argument('--img-w', type=int, default=None)
    ap.add_argument('--bev', type=int, default=None)
    ap.add_argument('--num-z', type=int, default=None)
    ap.add_argument('--dz', type=int, default=None)
    ap.add_argument('--upsample', type=int, default=None)
    ap.add_argument('--ch', type=int, default=None)
    ap.add_argument('--num-cls', type=int, default=None)
    ap.add_argument('--no-sppf', dest='use_sppf', action='store_false',
                    default=True)
    ap.add_argument('--iters', type=int, default=200,
                    help='optimizer steps for the whole LR schedule; ignored when '
                         '--epochs is given')
    ap.add_argument('--epochs', type=float, default=None,
                    help='train for this many epochs; steps_per_epoch is '
                         'ceil(len(train)/accum), so the step count follows the '
                         'dataset size instead of being hard-coded')
    ap.add_argument('--max-epochs', type=float, default=None,
                    help='chunked run: stop after this many epochs (the LR '
                         'schedule still spans --epochs)')
    ap.add_argument('--val-every-epochs', type=float, default=2.0,
                    help='validate every N epochs (2 halves the eval overhead; '
                         'pass 1 for a denser curve)')
    ap.add_argument('--ckpt-every-epochs', type=float, default=None)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lr-min', type=float, default=1e-6,
                    help='cosine floor for the network group (balancer keeps '
                         'its own base)')
    ap.add_argument('--ema-decay', type=float, default=0.999,
                    help='EMA of model weights used for validation/ckpt; '
                         '0 disables')
    ap.add_argument('--prefetch', type=int, default=2,
                    help='micro-batches decoded ahead on a background thread; '
                         '0 disables')
    ap.add_argument('--weight-decay', type=float, default=1e-2)
    ap.add_argument('--val-every', type=int, default=100)
    ap.add_argument('--log-every', type=int, default=10,
                    help='iterations between progress lines (one line each)')
    ap.add_argument('--overfit', type=int, default=0,
                    help='train and validate on the first N samples only; a '
                         'convergence smoke test, NOT a metric')
    ap.add_argument('--val-samples', type=int, default=8)
    ap.add_argument('--val-scenes', type=int, default=0,
                    help='number of held-out scenes; 0 (default) trains on all '
                         'frames and validates on an evenly spaced sample of '
                         'the same pool (fit indicator, not generalisation)')
    ap.add_argument('--cv-folds', type=int, default=0,
                    help='mini CV: 0 off; k>1 holds out scenes with '
                         '(scene_index % k == cv_fold). Use 10 for '
                         'leave-one-scene-out and 5 for 5-fold.')
    ap.add_argument('--cv-fold', type=int, default=0)
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='override one training/model switch after config '
                         '(for mini single-variable ablations), e.g. '
                         '--set height_fusion=learned --set gate_mode=logit')
    ap.add_argument('--val-rays', type=int, default=1024)
    ap.add_argument('--ckpt-every', type=int, default=100)
    ap.add_argument('--max-steps', type=int, default=None,
                    help='run at most this many OPTIMIZER steps in this '
                         'invocation while --iters keeps defining the total LR '
                         'schedule; lets a long run be split across sessions '
                         'without restarting the cosine anneal')
    ap.add_argument('--resume', default=None)
    ap.add_argument('--init-ckpt', default=None,
                    help='load WEIGHTS ONLY from a checkpoint (fresh optimizer, '
                         'scheduler and EMA); use for fine-tuning a best '
                         'checkpoint with new training settings')
    ap.add_argument('--fresh-balancer', action='store_true',
                    help='with --init-ckpt, also reset the loss balancer to the '
                         'configured weights instead of warm-starting its sigmas')
    ap.add_argument('--ce-sigma-cap', type=float, default=2.0,
                    help='upper bound on the CE log-variance sigma (lower bound '
                         'exp(-cap)=0.135 on its effective weight); <=0 disables')
    ap.add_argument('--ce-weight', type=float, default=100.0,
                    help='matches projects/configs/gsdocc_edge_regnet.py')
    ap.add_argument('--sem-weight', type=float, default=1.0)
    ap.add_argument('--geo-weight', type=float, default=1.0)
    ap.add_argument('--lovasz-weight', type=float, default=1.0)
    ap.add_argument('--surface-weight', type=float, default=0.2)
    ap.add_argument('--depth-weight', type=float, default=None,
                    help='weight of the training-only depth CE (P1-2). 0 disables '
                         'it; the branch never reaches the ONNX graph')
    ap.add_argument('--depth-bins', type=int, default=None)
    ap.add_argument('--depth-min', type=float, default=None)
    ap.add_argument('--depth-max', type=float, default=None)
    ap.add_argument('--depth-source', default='lidar',
                    choices=('lidar', 'gt'),
                    help='depth targets: LiDAR projection (default) or the '
                         'GT-occupancy pseudo-depth fallback')
    ap.add_argument('--depth-feat', action='store_true',
                    help='inject the depth summary into LUT sampling (P0-2)')
    ap.add_argument('--depth-weighted', action='store_true',
                    help='P0-2: K-super-bin depth weighting over z samples')
    ap.add_argument('--depth-super-bins', type=int, default=8)
    ap.add_argument('--depth-floor', type=float, default=0.1)
    ap.add_argument('--depth-gt-mix', action='store_true',
                    help='GSDL: train with GT depth probabilities mixed into '
                         'the lifting weights (training only)')
    ap.add_argument('--z-fold-channels', type=int, default=16)
    ap.add_argument('--focal-form', default='softmax',
                    choices=('softmax', 'sigmoid'))
    ap.add_argument('--focal-center-weight', action='store_true')
    ap.add_argument('--gate-mode', default='logit',
                    choices=('logit', 'feature'))
    ap.add_argument('--freeze-ce-balance', action='store_true',
                    help='keep the CE term weight fixed in the uncertainty '
                         'balancer (diagnostic / loss ablation)')
    ap.add_argument('--fusion-mode', default=None,
                    choices=('max', 'sum', 'masked_mean'),
                    help='multi-camera fusion in ConstantSimpleBEV')
    ap.add_argument('--loss-balance', default='uncertainty',
                    choices=('uncertainty', 'fixed'),
                    help='uncertainty: learn one log-variance per loss term '
                         '(Kendall 2018), neutral at start; fixed: use the '
                         'hand-set weights from the config')
    ap.add_argument('--geo-bce-weight', type=float, default=0.5,
                    help='direct BCE on the geometric branch (the branch has no '
                         'other gradient; see the architecture review P1-1)')
    ap.add_argument('--device', default='auto',
                    choices=('auto', 'mps', 'cuda', 'cpu'),
                    help='auto: mps > cuda > cpu')
    ap.add_argument('--pretrained', action='store_true',
                    help='initialise the backbone from ImageNet weights '
                         '(torchvision, downloaded once and cached)')
    ap.add_argument('--pretrained-path', default=None,
                    help='offline weights file for the backbone')
    ap.add_argument('--head-variant', default='lowres',
                    choices=('lowres', 'high'))
    ap.add_argument('--no-refine-3x3', dest='refine_3x3',
                    action='store_false', default=True)
    ap.add_argument('--no-z-mix', dest='use_z_mix', action='store_false',
                    default=True)
    ap.add_argument('--allow-legacy-geometry', action='store_true',
                    help='resume a checkpoint trained with the old squash '
                         'preprocessing (mixes two projections; avoid)')
    ap.add_argument('--aug', action='store_true',
                    help='geometric augmentation (resize jitter / crop / flip / '
                         'rotate), same distribution as the config train_pipeline')
    ap.add_argument('--aug-jitter', type=float, nargs=2, default=[-0.06, 0.11])
    ap.add_argument('--aug-rot', type=float, nargs=2, default=[-5.4, 5.4])
    ap.add_argument('--aug-flip', type=float, default=0.5)
    ap.add_argument('--no-focal', dest='use_focal_loss', action='store_false',
                    default=True,
                    help='use CE instead of focal (config: use_focal_loss=True)')
    ap.add_argument('--temporal-frames', type=int, default=1, choices=(1, 2),
                    help='2 frames: fuse the previous BEV (warped by ego motion) '
                         'into the current one; needs 2x the per-step forward')
    ap.add_argument('--z-mix-level', default='feature',
                    choices=('feature', 'logit', 'none'))
    ap.add_argument('--z-feat-per-layer', type=int, default=8)
    ap.add_argument('--height-fusion', default='learned',
                    choices=('learned', 'mean', 'zfold'),
                    help='F8 arm 2: mean the z slices instead of 1x1 over '
                         'mid*num_z (~1/num_z MACs, removes mid*num_z weights)')
    ap.add_argument('--class-weight-mode', default='counts_log',
                    choices=('counts_log', 'inverse_freq', 'none'),
                    help='counts_log: SSC formula (1.8x span); inverse_freq: '
                         'real balancing (61.9x span, clipped 0.1-10)')
    ap.add_argument('--bev-fpn', action='store_true',
                    help='insert SimpleBackbone + SingleScaleFPN before the head '
                         '(the current edge config enables it)')
    ap.add_argument('--accum', type=int, default=1,
                    help='gradient-accumulation steps: batch 1 per micro-step '
                         'makes the per-step loss swing 45..240; 4-8 smooths it')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()

    presets = {
        'reduced': dict(img_h=128, img_w=352, bev=50, num_z=8, dz=8,
                        upsample=2, ch=128),
        'full': dict(img_h=256, img_w=704, bev=100, num_z=8, dz=16,
                     upsample=2, ch=256),
        # matches occupancy_configs/gsd_occ/gsdocc_edge_regnet.py (_dim_ = 128)
        'config': dict(img_h=256, img_w=704, bev=100, num_z=8, dz=16,
                       upsample=2, ch=128),
    }
    args.bev_channels = (128, 256, 512)
    if args.from_config:
        import runpy
        cfg = runpy.run_path(args.from_config)
        model_cfg = cfg.get('model', {})
        head_cfg = model_cfg.get('occupancy_head', {})
        neck_cfg = model_cfg.get('img_neck', {})
        bev_cfg = model_cfg.get('bev_backbone', {})
        # The depth gate lives on the BEV constructor, not on the BEV backbone.
        # Reading it from bev_cfg left the gate silently OFF for a whole run.
        bev_ctor_cfg = model_cfg.get('bev_constructor', {})
        derived = dict(img_h=cfg.get('img_h_'), img_w=cfg.get('img_w_'),
                       bev=cfg.get('bev_h_'), num_z=cfg.get('num_z_'),
                       dz=cfg.get('Dz'), ch=cfg.get('_dim_'),
                       num_cls=cfg.get('num_cls'))
        for key, value in derived.items():
            if value is not None and getattr(args, key) is None:
                setattr(args, key, value)
        # SPPF is a SimpleBackbone (bev_backbone) switch now; head fallback kept
        # so older configs still resolve.
        args.use_sppf = bool(bev_cfg.get('use_sppf',
                                        head_cfg.get('use_sppf', args.use_sppf)))
        args.head_variant = head_cfg.get('head_variant', args.head_variant)
        args.refine_3x3 = bool(head_cfg.get('refine_3x3', args.refine_3x3))
        args.use_z_mix = bool(head_cfg.get('use_z_mix', args.use_z_mix))
        args.use_focal_loss = bool(head_cfg.get('use_focal_loss',
                                               args.use_focal_loss))
        args.class_weight_mode = head_cfg.get('class_weight_mode',
                                              args.class_weight_mode)
        args.height_fusion = bev_ctor_cfg.get('height_fusion',
                                               args.height_fusion)
        args.z_fold_channels = int(bev_ctor_cfg.get('z_fold_channels',
                                                    args.z_fold_channels))
        args.focal_form = head_cfg.get('focal_form', args.focal_form)
        args.focal_center_weight = bool(head_cfg.get('focal_center_weight',
                                                    args.focal_center_weight))
        args.gate_mode = head_cfg.get('gate_mode', args.gate_mode)
        args.z_mix_level = head_cfg.get('z_mix_level', args.z_mix_level)
        args.temporal_frames = int(cfg.get('temporal_frames',
                                           args.temporal_frames))
        args.z_feat_per_layer = int(head_cfg.get('z_feat_per_layer',
                                                 args.z_feat_per_layer))
        args.geo_bce_weight = float(head_cfg.get('geo_loss_weight',
                                                 args.geo_bce_weight))
        # Training-only depth supervision lives at the config top level (inside
        # ``model`` it would be treated as a component by build_model).
        dep = cfg.get('depth_supervision', {})
        if args.fusion_mode is None:
            args.fusion_mode = bev_ctor_cfg.get('fusion_mode', 'max')
        args.depth_feat = bool(bev_ctor_cfg.get('depth_feat',
                                                args.depth_feat))
        args.depth_weighted = bool(bev_ctor_cfg.get('depth_weighted',
                                                    args.depth_weighted))
        args.depth_super_bins = int(bev_ctor_cfg.get('depth_super_bins',
                                                     args.depth_super_bins))
        args.depth_floor = float(bev_ctor_cfg.get('depth_floor',
                                                  args.depth_floor))
        args.depth_gt_mix = bool(cfg.get('depth_gt_mix', args.depth_gt_mix))
        if bev_ctor_cfg.get('depth_bins') is not None:
            args.depth_bins = int(bev_ctor_cfg['depth_bins'])
        if bev_ctor_cfg.get('depth_min') is not None:
            args.depth_min = float(bev_ctor_cfg['depth_min'])
        if bev_ctor_cfg.get('depth_max') is not None:
            args.depth_max = float(bev_ctor_cfg['depth_max'])
        # Single source for depth geometry: bev_constructor.depth_*. Only the
        # loss weight lives in depth_supervision.
        args.depth_weight = float(dep.get('weight', 0.1)) \
            if args.depth_weight is None else args.depth_weight
        args.bev_fpn = bool(args.bev_fpn or ('bev_fpn' in model_cfg))
        if bev_cfg.get('out_channels'):
            args.bev_channels = tuple(bev_cfg['out_channels'])
        # The trainer loads with PIL (RGB). A config asking for to_rgb=True was
        # written for a cv2/BGR loader and would swap R and B relative to the
        # weights the backbone was pretrained with -- refuse rather than train
        # a model whose input convention nobody can reproduce at export time.
        if cfg.get('img_norm_cfg', {}).get('to_rgb'):
            raise SystemExit(
                'config sets img_norm_cfg.to_rgb=True but this trainer feeds '
                'RGB (PIL + (x-mean)/std); the two paths would swap R and B. '
                'Set to_rgb=False in the config.')
        print(
            f'from-config: {os.path.basename(args.from_config)} -> '
            f'img {args.img_h}x{args.img_w} bev {args.bev} dz {args.dz} '
            f'ch {args.ch} num_cls {args.num_cls} sppf={args.use_sppf} '
            f'bev_fpn={args.bev_fpn}')
    for key, value in presets[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    # depth args are not part of the presets; resolve their defaults here
    if args.depth_weight is None:
        args.depth_weight = 0.1
    if args.depth_bins is None:
        args.depth_bins = 80
    if args.depth_min is None:
        args.depth_min = 2.0
    if args.depth_max is None:
        args.depth_max = 42.0
    if args.fusion_mode is None:
        args.fusion_mode = 'max'

    # Generic post-config overrides for mini single-variable ablations.  Keep
    # the cast aligned with the attribute type; booleans accept 1/0/true/false.
    _bool_names = {'depth_feat', 'depth_weighted', 'depth_gt_mix',
                   'focal_center_weight', 'freeze_ce_balance',
                   'use_focal_loss', 'use_z_mix', 'refine_3x3', 'use_sppf',
                   'bev_fpn', 'aug'}
    for item in (args.set or []):
        if '=' not in item:
            raise SystemExit('--set expects KEY=VALUE, got %r' % (item,))
        key, val = item.split('=', 1)
        key = key.strip()
        if key not in _bool_names and not hasattr(args, key):
            raise SystemExit('--set unknown key %r' % (key,))
        if key in _bool_names:
            low = val.strip().lower()
            if low in ('1', 'true', 'yes', 'on'):
                parsed = True
            elif low in ('0', 'false', 'no', 'off'):
                parsed = False
            else:
                raise SystemExit('--set %s expects bool, got %r' % (key, val))
        else:
            cur = getattr(args, key)
            if isinstance(cur, bool):
                parsed = val.strip().lower() in ('1', 'true', 'yes', 'on')
            elif isinstance(cur, int):
                parsed = int(val)
            elif isinstance(cur, float):
                parsed = float(val)
            else:
                parsed = val
        setattr(args, key, parsed)
    if args.set:
        print('overrides: %s' % ', '.join('%s=%s' % (x.split('=', 1)[0],
                                                     getattr(args, x.split('=', 1)[0]))
                                          for x in args.set))

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == 'auto':
        if _mps_available():
            dev = 'mps'
        elif torch.cuda.is_available():
            dev = 'cuda'
        else:
            dev = 'cpu'
    else:
        dev = args.device
    if dev == 'mps' and not _mps_available():
        raise SystemExit('--device mps requested but torch reports no MPS '
                         'backend (needs macOS 12.3+ and a torch build with MPS)')
    if dev == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('--device cuda requested but CUDA is unavailable')
    device = torch.device(dev)
    print('device: %s (PYTORCH_ENABLE_MPS_FALLBACK=%s)'
          % (device, os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')))
    if device.type == 'cuda':
        print('cuda device: %s' % torch.cuda.get_device_name(device))

    index, skipped = build_index(args.data_root, args.gt_root)
    scenes = sorted({e['scene'] for e in index})
    print('samples with GT+cams: %d (skipped %d) | scenes %d' %
          (len(index), skipped, len(scenes)))
    cv_folds = int(getattr(args, 'cv_folds', 0) or 0)
    cv_fold = int(getattr(args, 'cv_fold', 0) or 0)
    if cv_folds == 1:
        raise SystemExit('--cv-folds must be 0 (off) or >1, got 1')
    if cv_folds > len(scenes):
        raise SystemExit('--cv-folds %d exceeds the %d available scenes; '
                         'each fold would be empty' % (cv_folds, len(scenes)))
    if cv_folds > 1:
        if not (0 <= cv_fold < cv_folds):
            raise SystemExit('--cv-fold must be in [0, %d), got %d'
                             % (cv_folds, cv_fold))
        val_scenes = {scene for i, scene in enumerate(scenes)
                      if i % cv_folds == cv_fold}
        train = [e for e in index if e['scene'] not in val_scenes]
        held = [e for e in index if e['scene'] in val_scenes]
        step = max(1, len(held) // max(1, args.val_samples))
        val = held[::step][:args.val_samples]
        print('CV fold %d/%d | train %d  val %d (held-out scenes %s)'
              % (cv_fold, cv_folds, len(train), len(val),
                 sorted(val_scenes)))
    elif int(args.val_scenes) <= 0:
        # No scene holdout: every frame trains, and validation is an evenly
        # spaced sample of the SAME pool. This makes val a fit indicator, not a
        # generalisation metric -- the mini split only has 10 scenes, and
        # holding out 6 of them left ~160 training frames.
        train = list(index)
        step = max(1, len(index) // max(1, args.val_samples))
        val = index[::step][:args.val_samples]
        print('train %d  val %d  (val = %d evenly spaced frames from the same '
              'pool; scenes NOT held out)' %
              (len(train), len(val), len(val)))
    else:
        n_val = max(1, min(int(args.val_scenes), len(scenes) - 1))
        val_scenes = set(scenes[-n_val:])
        train = [e for e in index if e['scene'] not in val_scenes]
        val = [e for e in index if e['scene'] in val_scenes][:args.val_samples]
        print('train %d  val %d  (val scenes %s)'
              % (len(train), len(val), sorted(val_scenes)))
    # Counts follow the TRAIN split only (val must not influence the weights),
    # not a hard-coded nuScenes table.
    class_freq = dataset_class_frequencies(train, args.num_cls or 18)
    print('class counts (train split, mask_camera): %s'
          % [int(v) for v in class_freq])
    if args.overfit > 0:
        train = train[:args.overfit]
        val = list(train)          # the SAME batch, not a 3-sample slice
        print('OVERFIT MODE: %d sample(s), identical for train and val -- mIoU '
              'is only a convergence indicator' % len(train))
    if not train or not val:
        raise SystemExit('empty split; check --data-root / --gt-root')

    # Epoch-based sizing. One optimizer step consumes ``accum`` samples, so the
    # number of steps in an epoch depends on the split -- which is only known
    # here. Converting after the split is what keeps "--epochs 60" honest when
    # the dataset changes.
    steps_per_epoch = max(1, int(math.ceil(len(train) / float(max(1, args.accum)))))
    if args.epochs is not None:
        steps = max(1, int(round(float(args.epochs) * steps_per_epoch)))
        print('epochs   : %.2f x %d steps/epoch = %d optimizer steps (replaces '
              '--iters %d)' % (args.epochs, steps_per_epoch, steps, args.iters))
        args.iters = steps
    if args.max_epochs is not None:
        args.max_steps = max(1, int(round(float(args.max_epochs) * steps_per_epoch)))
        print('chunk    : %.2f epoch(s) = at most %d steps this run'
              % (args.max_epochs, args.max_steps))
    if args.val_every_epochs is not None:
        args.val_every = max(1, int(round(float(args.val_every_epochs) * steps_per_epoch)))
    if args.ckpt_every_epochs is not None:
        args.ckpt_every = max(1, int(round(float(args.ckpt_every_epochs) * steps_per_epoch)))
    args.steps_per_epoch = steps_per_epoch

    E.install_stubs()
    net = E.build_edge_model(num_cams=6, img_h=args.img_h, img_w=args.img_w,
                             bev_h=args.bev, bev_w=args.bev, num_z=args.num_z,
                             ch=args.ch, dz=args.dz,
                             num_cls=args.num_cls or 18,
                             use_sppf=args.use_sppf,
                             use_bev_fpn=args.bev_fpn,
                             bev_channels=args.bev_channels,
                             head_variant=args.head_variant,
                             refine_3x3=args.refine_3x3,
                             use_z_mix=args.use_z_mix,
                             use_focal_loss=args.use_focal_loss,
                             class_weight_mode=args.class_weight_mode,
                             class_frequencies=class_freq,
                             height_fusion=args.height_fusion,
                             z_mix_level=args.z_mix_level,
                             z_feat_per_layer=args.z_feat_per_layer,
                             temporal_frames=args.temporal_frames,
                             fusion_mode=args.fusion_mode,
                             use_depth_feat=args.depth_feat,
                             use_depth_weighted=args.depth_weighted,
                             depth_super_bins=args.depth_super_bins,
                             depth_floor=args.depth_floor,
                             z_fold_channels=args.z_fold_channels,
                             focal_form=args.focal_form,
                             focal_center_weight=args.focal_center_weight,
                             gate_mode=args.gate_mode,
                             depth_bins=args.depth_bins,
                             depth_min=args.depth_min,
                             depth_max=args.depth_max,
                             pretrained=args.pretrained).to(device)
    # Mirror the config's loss weights: the head's defaults (CE=1) let the
    # scale-invariant terms dominate and are NOT the deployment recipe.
    net.head.loss_voxel_ce_weight = args.ce_weight
    net.head.loss_voxel_sem_scal_weight = args.sem_weight
    net.head.loss_voxel_geo_scal_weight = args.geo_weight
    net.head.loss_voxel_lovasz_weight = args.lovasz_weight
    net.head.surface_loss_weight = args.surface_weight
    net.head.geo_loss_weight = args.geo_bce_weight
    balance_init = None
    if args.loss_balance == 'uncertainty':
        # The head's weights are not discarded: they become the balancer's
        # *starting point* (s_i = log(1/w_i)), so a config weight of 0.1 for depth
        # really is 0.1 at step 0 and the learned sigma adapts from there. Without
        # this the config value was silently ignored in the default mode.
        cfg_w = {
            'loss_voxel_ce_c_0': float(net.head.loss_voxel_ce_weight),
            'loss_voxel_sem_scal_c_0': float(net.head.loss_voxel_sem_scal_weight),
            'loss_voxel_geo_scal_c_0': float(net.head.loss_voxel_geo_scal_weight),
            'loss_voxel_lovasz_c_0': float(net.head.loss_voxel_lovasz_weight),
            'loss_voxel_surface_c_0': float(net.head.surface_loss_weight),
            'loss_voxel_geo_bce_c_0': float(net.head.geo_loss_weight),
        }
        balance_init = [min(6.0, max(-6.0, math.log(1.0 / max(w, 1e-3))))
                        for w in (cfg_w[n] for n in LOSS_TERMS)]
        print('balance init weights: %s | depth fixed at %.2f (outside balancer)'
              % ({n: round(w, 4) for n, w in cfg_w.items()},
                 args.depth_weight))
        for attr in ('loss_voxel_ce_weight', 'loss_voxel_sem_scal_weight',
                     'loss_voxel_geo_scal_weight', 'loss_voxel_lovasz_weight'):
            setattr(net.head, attr, 1.0)
        net.head.surface_loss_weight = 1.0
        net.head.geo_loss_weight = 1.0
    depth_head = getattr(net, 'depth_head', None)
    if args.depth_weight > 0 and depth_head is None:
        # Legacy path (no depth gate): the head lives outside the graph. With
        # the gate on, build_edge_model already created it inside EdgeNet, and
        # replacing it would silently cut the gate off from its supervision.
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location(
            'gsdocc_edge_depth_head',
            os.path.join(ROOT, 'projects', 'gsdocc_edge', 'models', 'modules',
                         'depth_head.py'))
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        depth_head = _mod.DepthHead(
            args.ch, num_bins=args.depth_bins,
            min_depth=args.depth_min, max_depth=args.depth_max,
            num_cams=6, cam_aware=bool(args.depth_weighted)).to(device)
        net.depth_head = depth_head          # lives in the checkpoint, not the graph

    if args.loss_balance == 'uncertainty':
        import importlib.util as _u
        _s = _u.spec_from_file_location(
            'gsdocc_edge_uncertainty',
            os.path.join(ROOT, 'projects', 'gsdocc_edge', 'models', 'modules',
                         'uncertainty.py'))
        _m = _u.module_from_spec(_s)
        _s.loader.exec_module(_m)
        caps = ({'loss_voxel_ce_c_0': float(args.ce_sigma_cap)}
                if args.ce_sigma_cap and args.ce_sigma_cap > 0 else None)
        freeze = ({'loss_voxel_ce_c_0'} if args.freeze_ce_balance else None)
        net.loss_balancer = _m.UncertaintyWeighting(
            LOSS_TERMS, init=balance_init, sigma_caps=caps,
            freeze_terms=freeze).to(device)
        print('loss balance: uncertainty (head weights -> balancer start via '
              's_i=log(1/w_i); sigmas then learn)%s%s'
              % (' | CE sigma capped at %.2f' % args.ce_sigma_cap
                 if caps else '',
                 ' | CE sigma frozen' if freeze else ''))
    net.train()
    n_param = sum(p.numel() for p in net.parameters())
    print('model: %d params | preset=%s ch=%d bev=%d bev_fpn=%s sppf=%s '
          'head=%s refine=%s z_mix=%s focal=%s balance=%s | '
          'depth w=%.2f bins=%d max=%.0f'
          % (n_param, args.preset, args.ch, args.bev, args.bev_fpn,
             args.use_sppf, args.head_variant, args.refine_3x3,
             args.use_z_mix, args.use_focal_loss, args.loss_balance,
             args.depth_weight, args.depth_bins, args.depth_max))
    print('lift: height=%s z_fold_ch=%d depth_weighted=%s(k=%d,floor=%.2f) '
          'focal=%s(center=%s) gate=%s depth_gt_mix=%s'
          % (args.height_fusion, args.z_fold_channels,
             args.depth_weighted, args.depth_super_bins, args.depth_floor,
             args.focal_form, args.focal_center_weight, args.gate_mode,
             args.depth_gt_mix))

    # net.depth_head / net.loss_balancer are child modules, so net.parameters()
    # already covers them; adding them again would duplicate entries.
    balancer = getattr(net, 'loss_balancer', None)
    bal_params = list(balancer.parameters()) if balancer is not None else []
    net_params = [p for p in net.parameters()
                  if p.requires_grad and not any(p is b for b in bal_params)]
    groups = [dict(params=net_params, lr=args.lr, base_lr=args.lr)]
    if bal_params:
        # The sigmas live on a log scale and need to move fast enough to matter
        # within a normal run; at the network LR they barely left 1.0 in 20 steps.
        groups.append(dict(params=bal_params, lr=max(args.lr, 0.05),
                           base_lr=max(args.lr, 0.05), weight_decay=0.0))
    def _mem():
        try:
            if device.type == 'mps' and hasattr(torch, 'mps'):
                return '%.2f/%.2fGB' % (
                    torch.mps.current_allocated_memory() / 2**30,
                    torch.mps.driver_allocated_memory() / 2**30)
            if device.type == 'cuda':
                return '%.2fGB' % (torch.cuda.max_memory_allocated() / 2**30)
        except Exception:                          # noqa: BLE001
            pass
        return '-'

    print('=== run ======================================================')
    print('config   : %s' % (args.from_config or '(flags only)'))
    print('geometry : ch=%d bev=%d dz=%d num_z=%d img=%dx%d temporal=%d'
          % (args.ch, args.bev, args.dz, args.num_z, args.img_h, args.img_w,
             args.temporal_frames))
    print('heads    : height=%s z_mix=%s(k=%d) sppf=%s bev_fpn=%s focal=%s '
          'weights=%s balance=%s'
          % (args.height_fusion, args.z_mix_level, args.z_feat_per_layer,
             args.use_sppf, args.bev_fpn, args.use_focal_loss,
             args.class_weight_mode, args.loss_balance))
    print('data     : %d samples | train %d | val %d | GT %dx%dx%d'
          % (len(index), len(train), len(val), args.bev * args.upsample,
             args.bev * args.upsample, args.dz))
    print('optim    : AdamW lr=%.1e iters=%d (%.2f epoch(s) x %d steps) accum=%d '
          '| device %s | depth_w=%.2f'
          % (args.lr, args.iters, args.iters / float(steps_per_epoch),
             steps_per_epoch, args.accum, device, args.depth_weight))
    print('out      : %s' % (args.out_dir,))
    print('==============================================================')

    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    print('optimizer groups: %d | base lrs %s | params %s'
          % (len(opt.param_groups),
             [g.get('base_lr', g['lr']) for g in opt.param_groups],
             [len(g['params']) for g in opt.param_groups]))
    if args.pretrained_path:
        # Offline ImageNet weights: load straight into the backbone so the rest
        # of the model keeps its own init.
        w = torch.load(args.pretrained_path, map_location='cpu')
        w = w.get('state_dict', w.get('model', w))
        missing, unexpected = net.backbone.load_state_dict(w, strict=False)
        print('backbone weights from %s: missing=%d unexpected=%d'
              % (args.pretrained_path, len(missing), len(unexpected)))

    def _signature():
        # Everything that changes a tensor's shape (or the meaning of a
        # connection). A checkpoint trained under a different signature cannot
        # be resumed, and ``strict=False`` does NOT forgive a size mismatch --
        # it only forgives missing/unexpected keys, so torch would dump a 30-line
        # shape list. Compare explicitly and say what differs.
        return dict(img_h=int(args.img_h), img_w=int(args.img_w),
                    bev=int(args.bev), num_z=int(args.num_z), dz=int(args.dz),
                    ch=int(args.ch),
                    # SPPF now lives in SimpleBackbone's stride-4 stage; it still
                    # changes the parameter set, so it stays in the signature.
                    use_sppf=bool(args.use_sppf),
                    use_bev_fpn=bool(args.bev_fpn),
                    # these change the parameter set, so a checkpoint from a
                    # different head layout must not resume silently
                    loss_balance=args.loss_balance,
                    ce_sigma_cap=float(args.ce_sigma_cap),
                    head_variant=args.head_variant,
                    refine_3x3=bool(args.refine_3x3),
                    use_z_mix=bool(args.use_z_mix),
                    use_focal_loss=bool(args.use_focal_loss),
                    # training-only depth branch: bins/range change the head's
                    # shape and the loss semantics, so they belong in the signature
                    depth_bins=int(args.depth_bins),
                    depth_min=float(args.depth_min),
                    depth_max=float(args.depth_max),
                    depth_feat=bool(args.depth_feat),
                    depth_weighted=bool(args.depth_weighted),
                    depth_super_bins=int(args.depth_super_bins),
                    depth_floor=float(args.depth_floor),
                    z_fold_channels=int(args.z_fold_channels),
                    focal_form=str(args.focal_form),
                    focal_center_weight=bool(args.focal_center_weight),
                    gate_mode=str(args.gate_mode),
                    fusion_mode=str(args.fusion_mode),
                    # N6: loss *weights* are not a shape/semantic contract, so
                    # depth_weight is deliberately NOT here. depth_bins/max stay
                    # because they change ``proj``'s output channels.
                    #
                    # N4: the preprocessing geometry changes the projection
                    # without changing any tensor shape, so it needs its own
                    # marker. Bump the version whenever load_images changes how
                    # pixels map to BEV.
                    geometry='letterbox_crop_v1',
                    height_fusion=args.height_fusion,
                    z_mix_level=args.z_mix_level,
                    z_feat_per_layer=int(args.z_feat_per_layer),
                    temporal_frames=int(args.temporal_frames))

    if args.init_ckpt and args.resume:
        print('ERROR: --init-ckpt and --resume are different modes (weights only '
              'vs full state); pass one.', file=sys.stderr)
        return 2
    if args.init_ckpt:
        if not os.path.exists(args.init_ckpt):
            print('ERROR: --init-ckpt %s does not exist' % args.init_ckpt,
                  file=sys.stderr)
            return 2
        sd_i = torch.load(args.init_ckpt, map_location='cpu')
        state = sd_i.get('state_dict', sd_i)
        if args.fresh_balancer:
            state = {k: v for k, v in state.items()
                     if not k.startswith('loss_balancer.')}
        missing, unexpected = net.load_state_dict(state, strict=False)
        print('init from %s (weights only): missing=%d unexpected=%d | '
              'optimizer/scheduler/EMA are FRESH'
              % (args.init_ckpt, len(missing), len(unexpected)))
        if not args.fresh_balancer and getattr(net, 'loss_balancer', None):
            print('  balancer warm-start weights: %s'
                  % {k: round(v, 2) for k, v in
                     net.loss_balancer.sigmas().items()})

    if args.resume:
        if not os.path.exists(args.resume):
            print('ERROR: --resume %s does not exist' % args.resume,
                  file=sys.stderr)
            return 2
        sd = torch.load(args.resume, map_location='cpu')
        saved_sig = sd.get('signature')
        current = _signature()
        if saved_sig is not None:
            # Only compare keys the old checkpoint actually recorded: signatures
            # grow over time (depth_bins/depth_max/depth_weight were added), and
            # a missing key must not look like a mismatch or every pre-existing
            # checkpoint becomes unresumable.
            missing_keys = [k for k in current if k not in saved_sig]
            if 'geometry' in missing_keys and not args.allow_legacy_geometry:
                print('ERROR: the checkpoint predates the geometry signature; its '
                      'images were preprocessed differently (squash vs '
                      'letterbox+crop), so resuming would mix two projections.',
                      file=sys.stderr)
                print('  Pass --allow-legacy-geometry to override, or train from '
                      'scratch.', file=sys.stderr)
                return 2
            missing_keys = [k for k in missing_keys if k != 'geometry']
            if missing_keys:
                print('NOTE: checkpoint predates the signature field(s) %s; '
                      'those are assumed unchanged.' % (missing_keys,))
            diff = {k: (saved_sig[k], v) for k, v in current.items()
                    if k in saved_sig and saved_sig[k] != v}
            if diff:
                print('ERROR: checkpoint was trained with a different model '
                      'geometry; refusing to resume.', file=sys.stderr)
                for k, (old, new) in diff.items():
                    print('  %-14s checkpoint=%-6s current=%s'
                          % (k, old, new), file=sys.stderr)
                print('  Fix: point --out-dir at a new directory, or move the '
                      'old one aside (e.g. `mv %s %s.old`).'
                      % (args.out_dir, args.out_dir), file=sys.stderr)
                return 2
        else:
            print('NOTE: checkpoint has no signature (older format); a shape '
                  'mismatch would surface as a torch RuntimeError.')
        try:
            net.load_state_dict(sd.get('state_dict', sd), strict=False)
        except RuntimeError as exc:
            lines = [l for l in str(exc).splitlines() if 'size mismatch' in l]
            print('ERROR: the checkpoint does not fit this model '
                  '(%d mismatched tensor(s)).' % len(lines), file=sys.stderr)
            for l in lines[:5]:
                print('  ' + l.strip(), file=sys.stderr)
            print('  Most likely the checkpoint was trained with a different '
                  '--ch / --bev / --dz. Use a fresh --out-dir.', file=sys.stderr)
            return 2
        # Restoring weights alone silently resets Adam moments and the LR
        # schedule, which shows up as a loss spike after every resume.
        if 'optimizer' in sd:
            opt.load_state_dict(sd['optimizer'])
        else:
            print('WARNING: checkpoint has no optimizer state; Adam moments '
                  'restart (expect a short loss spike)')
        print('resumed from %s (iter %s)' % (args.resume, sd.get('iter')))

    # Build the schedule AFTER the optimizer state is restored. AdamW's
    # state_dict carries ``param_groups[0]['lr']``; loading it overwrites the
    # LR with whatever the checkpoint ended at (often ~0 after a cosine
    # anneal), and a scheduler built before the load keeps that as its base --
    # which silently trains at LR=0. Reset the LR, then build the schedule.
    # Keep each group's own base: the balancer runs at a higher LR than the
    # network, and a blanket reset would overwrite it (it did -- the sigmas
    # moved at the network LR and stayed at 1.0 for the whole run). Group 0 is
    # the network: it MUST take the current --lr, otherwise resuming with a
    # halved LR silently keeps the checkpoint's old base (observed: requested
    # 1e-4, ran at 2e-4).
    for i, group in enumerate(opt.param_groups):
        base = args.lr if i == 0 else group.get('base_lr', args.lr)
        group['lr'] = base
        group['base_lr'] = base
    # eta_min is applied as a per-group floor after each step: torch's list
    # form of eta_min is not supported by every version, and the balancer must
    # keep its own base instead of decaying with the network.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    start_step = 0
    if args.resume:
        sd_s = torch.load(args.resume, map_location='cpu')
        start_step = int(sd_s.get('iter', 0))
        saved_iters = (sd_s.get('args') or {}).get('iters')
        if 'scheduler' in sd_s and saved_iters == args.iters:
            # Same total budget => the saved position is valid; continue the
            # anneal instead of restarting it (which would jump the LR back up).
            sched.load_state_dict(sd_s['scheduler'])
            # The scheduler state carries the old base_lrs too; rebuild them
            # from the current groups so a changed --lr actually takes effect.
            sched.base_lrs = [g['base_lr'] for g in opt.param_groups]
        elif 'scheduler' in sd_s:
            print('WARNING: checkpoint used iters=%s, now %d; restarting the LR '
                  'schedule' % (saved_iters, args.iters))

    ema = ModelEMA(net, args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        if args.resume and 'ema' in sd_s:
            ema.load_state_dict(sd_s['ema'])
        print('ema: decay %.3f (updates so far %d)'
              % (ema.decay, ema.num_updates))
    prev_of = build_prev_map(index) if int(args.temporal_frames) > 1 else {}
    if int(args.temporal_frames) > 1:
        print('temporal: 2 frames (%d samples have a predecessor)'
              % sum(1 for v in prev_of.values() if v is not None))
    log = {'args': vars(args), 'train': [], 'val': []}
    t_start = time.time()
    running = {}
    running_bal = {}
    cov_win = []
    t_win = time.time()
    AUG_CFG.update(jitter=tuple(args.aug_jitter), rot=tuple(args.aug_rot),
                   flip_p=float(args.aug_flip))
    accum = max(1, int(args.accum))
    stop_step = args.iters if args.max_steps is None else min(
        start_step + int(args.max_steps), args.iters)
    prefetch = (Prefetcher(train, args, start_step, stop_step,
                           depth=max(1, args.prefetch))
                if args.prefetch > 0 else None)
    for it in range(start_step + 1, stop_step + 1):
        lr = opt.param_groups[0]['lr']
        opt.zero_grad(set_to_none=True)
        # Micro-batches per optimizer step. The loss is divided by `accum` so
        # the gradient is the mean over the group, matching a real batch size.
        agg, agg_bal, total = {}, {}, 0.0
        for micro in range(accum):
            if prefetch is not None:
                img, l2i, entry = prefetch.get()
            else:
                idx = ((it - 1) * accum + micro) % len(train)
                entry = train[idx]
                aug_rng = None
                if args.aug:
                    # seeded per iteration: reproducible, and each sample gets
                    # a fresh draw without carrying global RNG state
                    aug_rng = np.random.default_rng(args.seed * 100003 + it)
                img, l2i = load_images(args.data_root, entry, args.img_h,
                                       args.img_w, aug_rng=aug_rng)
            grid, cov = build_grid(
                l2i, args.bev, args.bev, args.num_z, args.img_h, args.img_w,
                include_depth=bool(args.depth_weighted),
                depth_scale=float(args.depth_max))
            cov_win.append(cov['per_cam'])
            gt = load_gt(entry, args.bev * args.upsample, args.dz)
            # Depth target is needed BEFORE the forward when depth-weighted
            # lifting uses GSDL (GT->pred depth mixing); it is reused by the
            # depth loss below.
            tgt_depth = None
            depth_gt_probs = None
            depth_mix = 1.0
            if depth_head is not None:
                feat_hw = (args.img_h // 8, args.img_w // 8)
                if args.depth_source == 'lidar':
                    tgt_depth = build_depth_target_lidar(
                        entry, args.data_root, l2i, feat_hw,
                        img_hw=(args.img_h, args.img_w),
                        min_depth=depth_head.min_depth,
                        max_depth=depth_head.max_depth,
                        num_bins=depth_head.num_bins)
                if tgt_depth is None:
                    tgt_depth = build_depth_target(
                        gt, l2i, feat_hw,
                        img_hw=(args.img_h, args.img_w),
                        min_depth=depth_head.min_depth,
                        max_depth=depth_head.max_depth,
                        num_bins=depth_head.num_bins)
                if (args.depth_weighted and args.depth_gt_mix
                        and tgt_depth is not None):
                    k_super = int(args.depth_super_bins)
                    fh, fw = tgt_depth.shape[1], tgt_depth.shape[2]
                    gp = np.zeros((tgt_depth.shape[0], k_super, fh, fw),
                                  np.float32)
                    for kk in range(k_super):
                        lo = kk * args.depth_bins // k_super
                        hi = (kk + 1) * args.depth_bins // k_super
                        gp[:, kk] = ((tgt_depth >= lo) & (tgt_depth < hi))
                    depth_gt_probs = torch.from_numpy(gp).to(device)
                    prog = (it - 1) / float(max(1, args.iters - 1))
                    xprog = prog * 10.0 - 5.0
                    depth_mix = 1.0 / (1.0 + math.exp(
                        min(60.0, max(-60.0, -5.0 * xprog))))
            prev_bev = temporal_inputs(net, entry, prev_of, args, device)
            res, img_feats = net(torch.from_numpy(img).to(device),
                                 torch.from_numpy(grid).to(device),
                                 prev_bev,
                                 return_aux=True, return_feats=True,
                                 depth_gt_probs=depth_gt_probs,
                                 depth_mix=depth_mix)
            out, geo_logits = res
            # out is 4-D logits; the head's loss expects the 5-D view.
            # gt is (H, W, D); the loss expects the batch axis (1, H, W, D).
            losses = net.head.loss(net.head._to_5d(out),
                                   torch.from_numpy(gt).unsqueeze(0).to(device),
                                   geo_logits=geo_logits)
            if depth_head is not None:
                import torch.nn.functional as _F
                tgt = tgt_depth
                tgt_t = torch.from_numpy(tgt).to(device)
                mask = tgt_t >= 0
                if bool(mask.any()):
                    dlog = depth_head(img_feats)
                    # Store the RAW CE; the fixed weight is applied where the
                    # loss is summed (fixed) or after the balancer (uncertainty).
                    losses['depth_ce_c_0'] = _F.cross_entropy(
                        dlog.permute(0, 2, 3, 1)[mask], tgt_t[mask])
                else:
                    losses['depth_ce_c_0'] = sum(losses.values()) * 0.0
            bal_terms = None
            depth_raw = None
            if args.loss_balance == 'fixed':
                if 'depth_ce_c_0' in losses:
                    losses['depth_ce_c_0'] = (args.depth_weight
                                               * losses['depth_ce_c_0'])
                step_loss = sum(losses.values())
            else:
                # Depth is outside the balancer: its noisy sigma would shrink
                # exp(-s) and silently override the configured weight.
                depth_raw = losses.pop('depth_ce_c_0', None)
                step_loss, bal_terms = net.loss_balancer(losses)
                if depth_raw is not None:
                    depth_fixed = args.depth_weight * depth_raw
                    step_loss = step_loss + depth_fixed
                    bal_terms['depth_ce_c_0'] = depth_fixed
                    losses['depth_ce_c_0'] = depth_raw      # raw logging
            if not torch.isfinite(step_loss):
                raise SystemExit('non-finite loss at iter %d: %s'
                                 % (it, {k: float(v.detach())
                                         for k, v in losses.items()}))
            (step_loss / accum).backward()
            # detach() before float(): these tensors still require grad, and
            # float() on such a tensor warns (and is a no-op autograd-wise).
            total += float(step_loss.detach()) / accum
            for k, v in losses.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach()) / accum
            if bal_terms is not None:
                for k, v in bal_terms.items():
                    agg_bal[k] = agg_bal.get(k, 0.0) + float(v.detach()) / accum
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        for gi, group in enumerate(opt.param_groups):
            floor = args.lr_min if gi == 0 else group.get('base_lr', 0.05)
            if group['lr'] < floor:
                group['lr'] = floor
        if ema is not None:
            ema.update(net)


        for k, v in agg.items():
            running[k] = running.get(k, 0.0) + v / 10.0
            if agg_bal:
                running_bal[k] = running_bal.get(k, 0.0) + \
                    agg_bal.get(k, 0.0) / 10.0
        losses = agg
        if it % max(1, args.log_every) == 0:
            # One line, meant to be pasted back for diagnosis:
            #   it / lr / s per iter / ETA / balanced total
            #   raw per-term losses (the values that must go DOWN)
            #   learned uncertainty weights (what the balancer is doing)
            #   device memory
            shown = running_bal if running_bal else running
            total_show = float(sum(shown.values()))
            win = max(1, args.log_every)
            spd = (time.time() - t_win) / win
            t_win = time.time()
            eta = (stop_step - it) * spd
            raw_s = ' '.join(
                '%s=%.3f' % (k.replace('loss_voxel_', '').replace('_c_0', ''),
                             v) for k, v in sorted(running.items()))
            w_s = ''
            if getattr(net, 'loss_balancer', None) is not None:
                w_s = ' | w ' + ' '.join(
                    '%s=%.2f' % (k.replace('loss_voxel_', '').replace('_c_0', ''),
                                 v) for k, v in
                    sorted(net.loss_balancer.sigmas().items()))
                if args.depth_weight > 0:
                    w_s += ' depth_ce=%.2f(fixed)' % args.depth_weight
            cov_s = ''
            if cov_win:
                cvm = np.stack(cov_win).mean(0)
                cov_s = ' | cov %.0f%% (min-cam %.0f%%)' % (
                    100.0 * cvm.mean(), 100.0 * cvm.min())
            print('ep=%5.2f it=%5d/%-5d lr=%.2e %4.2fs/it eta=%3.0fm | '
                  'total_bal=%8.3f | raw %s%s%s | mem %s'
                  % (it / float(steps_per_epoch), it, stop_step, lr, spd,
                     eta / 60.0, total_show, raw_s, cov_s, w_s, _mem()))
            comp = ' '.join('%s=%.4f' % (k.replace('loss_voxel_', ''), v)
                            for k, v in sorted(shown.items()))
            print('iter %4d  lr %.2e  total=%.4f  %s  (%.1fs)'
                  % (it, lr, total_show, comp, time.time() - t_start))
            entry = {'iter': it, 'total': total_show, 'lr': lr,
                     'total_accum_window': float(total),
                     'terms_raw': {k: float(v) for k, v in losses.items()},
                     'terms_balanced': ({k: float(v)
                                         for k, v in running_bal.items()}
                                        if running_bal else None)}
            if getattr(net, 'loss_balancer', None) is not None:
                entry['loss_weights'] = net.loss_balancer.sigmas()
            if cov_win:
                entry['coverage'] = np.stack(cov_win).mean(0).astype(float).tolist()
            log['train'].append(entry)
            running = {}
            running_bal = {}
            cov_win = []

        if args.val_every and it % args.val_every == 0:
            with (ema.apply_to(net) if ema is not None
                  else contextlib.nullcontext()):
                res = evaluate(net, val, args, device, prev_of=prev_of)
            from projects.gsdocc_edge.models.losses.nusc_param import \
                nusc_class_names
            names = list(nusc_class_names) + ['free']
            pf = res['pred_frac']
            top_pred = sorted(range(18), key=lambda c: -pf[c])[:4]
            ious = [(c, v) for c, v in res['per_class'].items() if v]
            top_iou = sorted(ious, key=lambda t: -t[1])[:5]
            hit = sum(1 for _, v in ious if v > 1.0)
            print('  [val @%d] mIoU=%.2f RayIoU=%.2f RayIoU@1=%.2f | '
                  'cov %.0f%% (min-cam %.0f%%) | classes IoU>1: %d/17 '
                  '(rays=%d voxels=%d)'
                  % (it, res['mIoU'], res['RayIoU'], res['RayIoU@1'],
                     100.0 * res['cov_overall'], 100.0 * res['cov_min'], hit,
                     res['rays'], res['voxels']))
            print('  [val @%d] pred %s | IoU %s'
                  % (it,
                     ' '.join('%s %.1f%%' % (names[c], 100.0 * pf[c])
                              for c in top_pred),
                     ' '.join('%s %.1f' % (names[c], v)
                              for c, v in top_iou) or '(all zero)'))
            log['val'].append({'iter': it, **res})
            _release_device_cache(device)

        if args.ckpt_every and it % args.ckpt_every == 0:
            path = os.path.join(args.out_dir, 'iter_%05d.pth' % it)
            torch.save({'state_dict': {k: v.detach().cpu()
                                       for k, v in net.state_dict().items()},
                        'optimizer': opt.state_dict(),
                        'scheduler': sched.state_dict(),
                        'ema': ema.state_dict() if ema is not None else None,
                        'signature': _signature(),
                        'iter': it, 'args': vars(args)}, path)
            print('  saved', path)

        # Epoch boundary: drop cached blocks so the allocator does not grow
        # across 60 epochs (MPS and CUDA pools are not returned eagerly).
        if it % steps_per_epoch == 0:
            _release_device_cache(device)

    if prefetch is not None:
        prefetch.close()
    final = os.path.join(args.out_dir, 'latest.pth')
    torch.save({'state_dict': {k: v.detach().cpu()
                               for k, v in net.state_dict().items()},
                'optimizer': opt.state_dict(),
                'scheduler': sched.state_dict(),
                'ema': ema.state_dict() if ema is not None else None,
                'signature': _signature(),
                'iter': stop_step, 'args': vars(args)}, final)
    with open(os.path.join(args.out_dir, 'train_log.json'), 'w') as f:
        json.dump(log, f, indent=2)
    print('done in %.1fs; checkpoint %s' % (time.time() - t_start, final))

    with (ema.apply_to(net) if ema is not None else contextlib.nullcontext()):
        res = evaluate(net, val, args, device, prev_of=prev_of)
    print('final: mIoU=%.2f RayIoU=%.2f (rays=%d)%s'
          % (res['mIoU'], res['RayIoU'], res['rays'],
             ' | EMA' if ema is not None and ema.num_updates >= 50 else ''))
    print('=== summary ==================================================')
    print('progress : %d/%d steps = %.2f/%.2f epoch(s)'
          % (stop_step, args.iters, stop_step / float(steps_per_epoch),
             args.iters / float(steps_per_epoch)))
    if log['val']:
        best = max(log['val'], key=lambda v: v['mIoU'])
        print('best val : mIoU %.2f / RayIoU %.2f @iter %d'
              % (best['mIoU'], best['RayIoU'], best['iter']))
    if getattr(net, 'loss_balancer', None) is not None:
        print('weights  : %s' % {k: round(v, 3) for k, v in
                                 net.loss_balancer.sigmas().items()})
    print('files    : %s/{latest.pth,train_log.json}' % (args.out_dir,))
    print('==============================================================')
    return 0


if __name__ == '__main__':
    sys.exit(main())
