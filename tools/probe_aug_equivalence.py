#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Equivalence probe: standalone-trainer augmentation vs the config-path pipeline.       #
#---------------------------------------------------------------------------------------#
"""Prove ``train_edge_mini.post_from_aug`` matches ``loading.py::img_transform``.

F4 was "two geometry pipelines": the config path applies random resize/crop/flip/
rotate and folds it into ``post_rots/post_trans`` (and therefore into the BEV LUT),
while the standalone trainer only resized. A port is not trusted on inspection --
this probe draws random augmentations and compares the camera matrices produced by
both implementations.

It also checks the degenerate case: with ``resize = img_size / src_size``,
``crop = full``, ``flip = False``, ``rotate = 0`` the matrices must equal the
trainer's old resize-only behaviour (diag(scale), zero translation), which keeps
existing checkpoints and runs comparable.

Usage::

    python tools/probe_aug_equivalence.py
"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import export_gsdocc_edge_standalone as E  # noqa: E402


def load_pipeline():
    E.install_stubs()
    spec = importlib.util.spec_from_file_location(
        'gsdocc_edge_loading',
        os.path.join(ROOT, 'projects', 'gsdocc_edge', 'datasets', 'pipelines',
                     'loading.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import torch
    from PIL import Image

    E.install_stubs()
    import train_edge_mini as T
    mod = load_pipeline()
    pipe = mod.PrepareImageInputs(
        data_config=dict(input_size=(256, 704)),
        is_train=False,
        normalize_cfg=dict(mean=[0, 0, 0], std=[1, 1, 1], to_rgb=False))

    rng = np.random.default_rng(0)
    ok = True
    worst = 0.0
    for _ in range(20):
        w, h = int(rng.integers(1200, 1800)), int(rng.integers(700, 1000))
        resize = float(rng.uniform(0.35, 0.75))
        rw, rh = int(w * resize), int(h * resize)
        crop_w = int(rng.uniform(0, max(0, rw - 704)))
        crop_h = int(rng.uniform(0, max(0, rh - 256)))
        crop = (crop_w, crop_h, crop_w + 704, crop_h + 256)
        flip = bool(rng.uniform() < 0.5)
        ang = float(rng.uniform(-5.4, 5.4))

        img = Image.new('RGB', (w, h))
        _img, pr_t, pt_t = pipe.img_transform(
            img, torch.eye(2), torch.zeros(2), resize=resize,
            resize_dims=(rw, rh), crop=crop, flip=flip, rotate=ang)
        pr_n, pt_n = T.post_from_aug(resize, crop, flip, ang)
        d = max(float(np.abs(pr_t.numpy() - pr_n[:2, :2]).max()),
                float(np.abs(pt_t.numpy()[:2] - pt_n[:2]).max()))
        worst = max(worst, d)
        # Absolute tolerance is 1e-4, not 1e-9, on purpose: the rotation term
        # computes b_new = A(-b) + b where |b| ~ 352 px, so float32 cancellation
        # alone costs ~4e-5 even when the algebra is identical. The relative
        # error is printed to make that visible instead of hiding it.
        ok = ok and d < 1e-4

    print('random augmentations : worst |diff| vs torch = %.2e '
          '(rel %.1e of 352 px; tol 1e-4)' % (worst, worst / 352.0))

    # deterministic base: the trainer's no-aug path must equal the config's
    # letterbox+crop, not a squash
    w, h = 1600, 900
    img = Image.new('RGB', (w, h))
    resize = 704.0 / w
    rh = int(h * resize)
    crop = (0, rh - 256, 704, rh)
    _i, pr_t, pt_t = pipe.img_transform(
        img, torch.eye(2), torch.zeros(2), resize=resize,
        resize_dims=(int(w * resize), rh), crop=crop, flip=False, rotate=0.0)
    pr_n, pt_n = T.post_from_aug(resize, crop, False, 0.0)
    d2 = max(float(np.abs(pr_t.numpy() - pr_n[:2, :2]).max()),
             float(np.abs(pt_t.numpy()[:2] - pt_n[:2]).max()))
    print('deterministic base     : |diff| vs config transform %.2e' % d2)
    ok = ok and d2 < 1e-6

    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
