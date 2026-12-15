#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Runtime probe for the image chain shared with projects/lanesegnet.                    #
#---------------------------------------------------------------------------------------#
"""Run ``PrepareImageInputs`` on a real nuScenes-mini sample.

The config-level checks are static: they prove the class exists and the keys are
spelled right. They cannot prove the chain runs. This probe does, on one real
sample, and covers exactly the pieces adopted from LaneSegNet:

* ``normalize_cfg`` / ``to_float32`` — output tensor shape and value range;
* ``cam_names`` — the camera-order guard fires on a mismatch;
* ``photo_metric`` — pixels change, **geometry does not** (post_rots/post_trans
  must be bit-identical, or the BEV LUT would silently disagree with the image);
* ``size_divisor`` — a non-aligned resolution is rejected instead of padded.

Usage::

    python tools/probe_image_pipeline.py --data-root /path/to/v1.0-mini
"""
import argparse
import importlib.util
import os
import random
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def install_pipeline_stub():
    """Minimal ``mmdet3d.datasets.PIPELINES`` so loading.py imports without mmcv."""
    class _Registry(object):
        def __init__(self, name):
            self.name = name

        def register_module(self, *a, **k):
            def deco(cls):
                return cls
            return deco

    mmdet3d = types.ModuleType('mmdet3d')
    mmdet3d.__path__ = []
    datasets = types.ModuleType('mmdet3d.datasets')
    datasets.PIPELINES = _Registry('pipelines')
    datasets.__path__ = []
    sys.modules['mmdet3d'] = mmdet3d
    sys.modules['mmdet3d.datasets'] = datasets
    mmdet3d.datasets = datasets


def load_loading_module():
    path = os.path.join(ROOT, 'projects', 'gsdocc_edge', 'datasets',
                        'pipelines', 'loading.py')
    spec = importlib.util.spec_from_file_location('gsdocc_edge_loading', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _table(data_root, name):
    import json
    with open(os.path.join(data_root, 'v1.0-mini', name + '.json')) as f:
        return json.load(f)


def build_curr(data_root, entry):
    """Assemble the ``curr`` record that PrepareImageInputs reads."""
    calib = {c['token']: c for c in _table(data_root, 'calibrated_sensor')}
    poses = {p['token']: p for p in _table(data_root, 'ego_pose')}
    cams = {}
    for name, cam in entry['cams'].items():
        c = calib[cam['calibrated_sensor_token']]
        p = poses[cam['ego_pose_token']]
        cams[name] = dict(
            data_path=os.path.join(data_root, cam['filename']),
            cam_intrinsic=c['camera_intrinsic'],
            sensor2ego_rotation=c['rotation'],
            sensor2ego_translation=c['translation'],
            ego2global_rotation=p['rotation'],
            ego2global_translation=p['translation'],
        )
    return dict(token=entry['token'], scene_name=entry['scene'], cams=cams)


def run(mod, curr, cams, img_h, img_w, is_train, photo_metric,
        input_size=None, cam_names=None, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    pipe = mod.PrepareImageInputs(
        data_config=dict(cams=list(cams), Ncams=len(cams),
                         input_size=(img_h, img_w),
                         # deterministic geometry: is_train must not randomise it
                         resize=(0.0, 0.0), rot=(0.0, 0.0), flip=False,
                         crop_h=(0.0, 0.0), resize_test=0.00),
        is_train=is_train,
        normalize_cfg=dict(mean=[123.675, 116.28, 103.53],
                           std=[58.395, 57.12, 57.375], to_rgb=True),
        input_size=input_size or (img_h, img_w),
        size_divisor=32, to_float32=True, cam_names=cam_names,
        photo_metric=photo_metric)
    return pipe(dict(curr=curr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default=os.path.join(
        os.path.expanduser('~'), 'Downloads', 'v1.0-mini'))
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import train_edge_mini as T            # reuse the JSON index builder
    samples, _ = T.build_index(args.data_root, os.path.join(args.data_root, 'gts'))
    img_h, img_w = 256, 704
    cams = list(T.CAMS)
    curr = build_curr(args.data_root, samples[0])

    install_pipeline_stub()
    mod = load_loading_module()
    ok = True

    # 1) plain path (what test_pipeline does)
    out = run(mod, curr, cams, img_h, img_w, is_train=False, photo_metric=None)
    imgs = out['img_inputs'][0]
    print('plain      : img %r dtype %s range [%.1f, %.1f]'
          % (tuple(imgs.shape), imgs.dtype, float(imgs.min()), float(imgs.max())))
    ok = ok and tuple(imgs.shape) == (len(cams), 3, img_h, img_w)
    ok = ok and torch.isfinite(imgs).all()
    # mmlabNormalize output is roughly mean/std-scaled, not [0, 255]
    ok = ok and abs(float(imgs.mean())) < 50.0

    # 2) photometric augmentation: pixels change, geometry must not
    out_pm = run(mod, curr, cams, img_h, img_w, is_train=True, seed=0,
                 photo_metric=dict(type='PhotoMetricDistortionMultiViewImage',
                                   brightness_delta=32, contrast_range=(0.5, 1.5),
                                   saturation_range=(0.5, 1.5), hue_delta=18,
                                   swap_channels=False))
    imgs_pm = out_pm['img_inputs'][0]
    d_pix = float((imgs - imgs_pm).abs().max())
    geo_same = all(
        torch.equal(a, b) for a, b in zip(out['img_inputs'][4:6],
                                          out_pm['img_inputs'][4:6]))
    print('photo_metric: max|pixel diff| %.3f | post_rot/post_trans identical: %s'
          % (d_pix, geo_same))
    ok = ok and d_pix > 1e-3 and geo_same and torch.isfinite(imgs_pm).all()

    # 3) camera-order guard
    try:
        run(mod, curr, cams, img_h, img_w, is_train=False, photo_metric=None,
            cam_names=list(reversed(cams)))
        print('cam_names  : NO ERROR (expected one)')
        ok = False
    except ValueError as exc:
        print('cam_names  : rejected as expected (%s)' % str(exc)[:48])

    # 4) size_divisor guard
    try:
        run(mod, curr, cams, img_h, img_w, is_train=False, photo_metric=None,
            input_size=(250, 700))
        print('size_divisor: NO ERROR (expected one)')
        ok = False
    except ValueError as exc:
        print('size_divisor: rejected as expected (%s)' % str(exc)[:48])

    # 5) channel order: the config must agree with the trainer's RGB convention.
    # Pure red through the normaliser: with ImageNet means the R channel has the
    # largest mean, so (255 - mean_R) is the *largest* value and R must be the
    # argmax at index 0 (RGB). A to_rgb=True pipeline on a PIL image would put it
    # at index 2 instead.
    from PIL import Image as _Image
    import runpy
    cfg = runpy.run_path(os.path.join(ROOT, 'projects', 'configs',
                                      'gsdocc_edge_regnet.py'))
    norm = cfg['img_norm_cfg']
    red = np.zeros((2, 2, 3), np.uint8)
    red[..., 0] = 255                              # PIL/Numpy = RGB
    t = mod.mmlabNormalize(_Image.fromarray(red), **norm)
    argmax = int(t.mean(dim=(1, 2)).argmax())
    print('channel    : to_rgb=%s -> red lands on channel %d (%s)'
          % (norm.get('to_rgb'), argmax,
             'RGB, matches trainer' if argmax == 0 else 'BGR, MISMATCH'))
    ok = ok and argmax == 0

    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
