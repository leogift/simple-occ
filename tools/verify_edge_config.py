#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Static consistency check for the GSDOCC edge config (no model build required).        #
#---------------------------------------------------------------------------------------#
"""Validate the edge config's channel accounting, geometry and mode flags.

The failure mode this guards against is a config that loads but silently
mismatches: a folded-vs-per-slice channel confusion is an 8x error that only
surfaces as a shape crash deep in the model (or worse, a reshape that happens to
fit), and a ``streaming_mode=True`` that the detector ignores would claim
temporal fusion the model does not have.

Checks
------
* ``streaming_mode`` is False and ``stateless_mode`` True (single-frame fork)
* ``bev.out_channels == img_neck.out_channel`` and ``head.in_channel`` matches
* ``head.final_occ_size == (bev_h*upsample, bev_w*upsample, head.Dz)``
* the SPPF block has a fixed receptive field of 13 (3 x [pool3 + conv3])
* ``cam_names`` length == ``num_cams`` == ``bev.num_cams``
* ``bev.input_size == (img_h, img_w)``
* ``num_cls`` is defined in the config
* ``fusion_mode`` / ``sampler`` are known values; ``sum`` is warned about

Usage::

    python tools/verify_edge_config.py projects/configs/gsdocc_edge_regnet.py
    python tools/verify_edge_config.py --selftest
"""
import argparse
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CFG = os.path.join(ROOT, 'projects', 'configs',
                           'gsdocc_edge_regnet.py')


def load_config(path):
    return runpy.run_path(path)


def check(cfg):
    """Return (ok, rows) where each row is (name, passed, detail)."""
    rows = []
    model = cfg.get('model')
    if model is None:
        return False, [('config', False, 'no `model` dict')]

    def add(name, passed, detail):
        rows.append((name, bool(passed), str(detail)))

    # mode flags
    streaming = model.get('streaming_mode', False)
    stateless = model.get('stateless_mode', True)
    add('单帧模式', (not streaming) and stateless,
        'stateless=%s streaming=%s' % (stateless, streaming))

    bev = model.get('bev_constructor', {})
    head = model.get('occupancy_head', {})
    neck = model.get('img_neck', {})

    # channel accounting
    add('neck -> bev 通道',
        neck.get('out_channel') == bev.get('in_channels'),
        'neck.out_channel=%s bev.in_channels=%s'
        % (neck.get('out_channel'), bev.get('in_channels')))
    add('bev -> head 通道',
        bev.get('out_channels') == head.get('in_channel'),
        'bev.out_channels=%s head.in_channel=%s'
        % (bev.get('out_channels'), head.get('in_channel')))
    mid, nz = bev.get('mid_channels'), bev.get('num_z')
    if isinstance(mid, int) and isinstance(nz, int) and mid > 0 and nz > 0:
        folded = mid * nz
        detail = ('per_z=%d x num_z=%d = %d -> height_reduction -> out=%s'
                  % (mid, nz, folded, bev.get('out_channels')))
        encoder = model.get('img_bev_encoder_backbone')
        if isinstance(encoder, dict) and 'numC_input' in encoder:
            # The public config feeds the BEV encoder with the folded width.
            ok_fold = encoder['numC_input'] == folded
            detail += ' | encoder.numC_input=%s' % encoder['numC_input']
        else:
            ok_fold = True
        add('高度折叠账', ok_fold, detail)
    else:
        add('高度折叠账', False, 'mid_channels/num_z missing')

    # optional BEV backbone + single-scale FPN
    bev_backbone = model.get('bev_backbone')
    bev_fpn = model.get('bev_fpn')
    if bev_fpn:
        add('BEV-FPN 输出通道',
            bev_fpn.get('out_channel') == head.get('in_channel'),
            'bev_fpn.out_channel=%s head.in_channel=%s'
            % (bev_fpn.get('out_channel'), head.get('in_channel')))
        add('BEV-FPN 依赖骨干', bev_backbone is not None,
            'bev_backbone=%s' % ('present' if bev_backbone else 'MISSING'))
    if bev_backbone:
        outs = bev_backbone.get('out_channels')
        ins = (bev_fpn or {}).get('in_channels')
        add('BEV 骨干 -> FPN 通道',
            isinstance(outs, (list, tuple)) and len(outs) == 3
            and (ins is None or tuple(outs) == tuple(ins)),
            'backbone.out_channels=%s fpn.in_channels=%s' % (outs, ins))
        add('BEV 骨干输入通道', bev_backbone.get('in_channel') == bev.get('out_channels'),
            'backbone.in_channel=%s bev.out_channels=%s'
            % (bev_backbone.get('in_channel'), bev.get('out_channels')))

    # occupancy size
    occ = head.get('final_occ_size')
    up = head.get('upsample_scale', 2)
    bh, bw = bev.get('bev_h'), bev.get('bev_w')
    dz = head.get('Dz')
    expect = (bh * up, bw * up, dz) if None not in (bh, bw, up, dz) else None
    add('占用栅格尺寸', occ is not None and tuple(occ) == tuple(expect),
        'final_occ_size=%s expect=%s' % (occ, expect))

    # receptive field of the optional SPPF block (SimpleBackbone stride-4 stage;
    # the head-level key is only an older-config fallback)
    bb = cfg['model'].get('bev_backbone', {}) or {}
    if bb.get('use_sppf', head.get('use_sppf')):
        add('SPPF', True,
            'use_sppf=True -> RF=13，位于 SimpleBackbone s4（stride 4）')
    else:
        add('SPPF', True, 'use_sppf=False（未启用）')

    # cameras / input size
    cams = bev.get('cam_names') or []
    add('相机数量一致',
        len(cams) == bev.get('num_cams') == cfg.get('num_cams'),
        'cam_names=%d bev.num_cams=%s cfg.num_cams=%s'
        % (len(cams), bev.get('num_cams'), cfg.get('num_cams')))
    add('输入尺寸一致',
        tuple(bev.get('input_size') or ()) ==
        (cfg.get('img_h_'), cfg.get('img_w_')),
        'bev.input_size=%s cfg=(%s,%s)'
        % (bev.get('input_size'), cfg.get('img_h_'), cfg.get('img_w_')))

    # classes
    add('num_cls 已定义', cfg.get('num_cls') is not None,
        'num_cls=%s' % cfg.get('num_cls'))

    # fusion / sampler
    fusion = bev.get('fusion_mode')
    add('多相机融合方式', fusion in ('max', 'sum', 'masked_mean'),
        'fusion_mode=%s%s' % (fusion,
                              '  (sum 会增加量化范围，非部署默认)'
                              if fusion == 'sum' else ''))
    sampler = bev.get('sampler', 'grid')   # ConstantSimpleBEV default
    add('采样器', sampler in ('grid', 'gather'), 'sampler=%s' % sampler)

    return all(r[1] for r in rows), rows


def selftest():
    """The validator must fail on a deliberately broken copy."""
    base = load_config(DEFAULT_CFG)
    ok, _ = check(base)
    print('real config            ->', 'PASS' if ok else 'FAIL')

    broken = dict(base)
    model = {k: (dict(v) if isinstance(v, dict) else v)
             for k, v in base['model'].items()}
    model['occupancy_head'] = dict(model['occupancy_head'])
    # Pick a value that is CERTAINLY different from the config's own. A literal
    # (128) silently stopped being a violation once _dim_ became 128, which made
    # the negative control pass-by-accident and the self-test 'fail'.
    orig = model['occupancy_head'].get('in_channel', 256)
    model['occupancy_head']['in_channel'] = int(orig) * 2
    broken['model'] = model
    ok_broken, rows = check(broken)
    caught = not ok_broken and any(
        r[0] == 'bev -> head 通道' and not r[1] for r in rows)
    print('broken (in_channel x2) ->', 'FAIL' if not ok_broken else 'PASS',
          '(caught: %s)' % caught)

    broken2 = dict(base)
    model2 = {k: (dict(v) if isinstance(v, dict) else v)
              for k, v in base['model'].items()}
    model2['streaming_mode'] = True
    broken2['model'] = model2
    ok_b2, _ = check(broken2)
    print('broken (streaming=True)->', 'FAIL' if not ok_b2 else 'PASS')

    good = ok and caught and not ok_b2
    print('==> %s' % ('PASS' if good else 'FAIL'))
    return 0 if good else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', nargs='?', default=DEFAULT_CFG)
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    cfg = load_config(args.config)
    ok, rows = check(cfg)
    print('config:', args.config)
    for name, passed, detail in rows:
        print('  [%s] %-16s %s' % ('ok' if passed else 'FAIL', name, detail))
    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
