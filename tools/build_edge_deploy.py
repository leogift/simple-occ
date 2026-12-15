#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# One-command deploy pipeline: export -> fuse -> slim -> shapes -> audit -> manifest.   #
#---------------------------------------------------------------------------------------#
"""Build a deployable ONNX for the GSDOCC edge model and emit a manifest.

Pipeline (all steps are the same ones the individual tools run, so nothing can
drift between the CLI and this entry point):

1. export ``img + bev_grid -> occ_logits`` with ``deploy_fuse`` applied
2. strip Identity / orphan Constant nodes
3. embed static shapes on every intermediate
4. gate on the four delivery laws:
     zero custom ops / fully static / rank <= 4 / operator hygiene
5. ORT vs torch parity per output
6. write ``deploy_manifest.json`` (numbers, laws, sha256)

Usage::

    python tools/build_edge_deploy.py --out-dir work_dirs/gsdocc_edge/deploy \
        --sppf --target m57

    # with trained weights
    python tools/build_edge_deploy.py --out-dir work_dirs/gsdocc_edge/deploy \
        --checkpoint work_dirs/gsdocc_edge_regnet/latest.pth
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, 'tools')


def _load(name, filename):
    path = os.path.join(TOOLS, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _retry(fn, tries=20, delay=0.3):
    """Retry a file operation: a large file just written to this volume can be
    briefly invisible to a fresh open (filesystem metadata lag)."""
    import time
    last = None
    for _ in range(tries):
        try:
            return fn()
        except Exception as exc:                  # noqa: BLE001
            last = exc
            time.sleep(delay)
    raise last


def _eval_layout():
    """The label-volume orientation the metrics will use.

    Recorded next to the ONNX so a deployable artifact states how its
    predictions are interpreted. A baked LUT whose ``frame`` differs from this
    is the failure mode that no numerical check can catch: the graph is correct,
    the numbers are finite, and the scene is mirrored.
    """
    try:
        import importlib.util as _u
        _s = _u.spec_from_file_location(
            'ol', os.path.join(ROOT, 'projects', 'gsdocc_edge', 'utils',
                               'occ_layout.py'))
        _m = _u.module_from_spec(_s)
        _s.loader.exec_module(_m)
        return dict(_m.DEFAULT_LAYOUT)
    except Exception:                             # noqa: BLE001
        return None


def _sha256(path):
    def _hash():
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()
    return _retry(_hash)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'work_dirs',
                                                     'gsdocc_edge', 'deploy'))
    ap.add_argument('--name', default='gsdocc_edge.onnx')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--use-ema', action='store_true',
                    help='export the checkpoint EMA weights (what val reported)')
    ap.add_argument('--allow-random-weights', action='store_true')
    ap.add_argument('--ch', type=int, default=256,
                    help='must match _dim_ in the config')
    ap.add_argument('--sppf', action='store_true')
    ap.add_argument('--head-variant', default='lowres',
                    choices=('lowres', 'high'))
    ap.add_argument('--no-refine-3x3', dest='refine_3x3',
                    action='store_false', default=True)
    ap.add_argument('--no-z-mix', dest='use_z_mix', action='store_false',
                    default=True)
    ap.add_argument('--no-focal', dest='use_focal_loss', action='store_false',
                    default=True)
    ap.add_argument('--class-weight-mode', default='counts_log',
                    choices=('counts_log', 'inverse_freq', 'none'))
    ap.add_argument('--height-fusion', default='learned',
                    choices=('learned', 'mean', 'zfold'))
    ap.add_argument('--depth-feat', action='store_true',
                    help='depth-conditioned lifting (depth summary in the LUT)')
    ap.add_argument('--depth-weighted', action='store_true',
                    help='P0-2 K-super-bin depth weighting')
    ap.add_argument('--depth-super-bins', type=int, default=8)
    ap.add_argument('--depth-floor', type=float, default=0.1)
    ap.add_argument('--z-fold-channels', type=int, default=16)
    ap.add_argument('--focal-form', default='softmax',
                    choices=('softmax', 'sigmoid'))
    ap.add_argument('--focal-center-weight', action='store_true')
    ap.add_argument('--gate-mode', default='logit',
                    choices=('logit', 'feature'))
    ap.add_argument('--depth-bins', type=int, default=80)
    ap.add_argument('--depth-min', type=float, default=2.0)
    ap.add_argument('--depth-max', type=float, default=42.0)
    ap.add_argument('--from-config', default=None,
                    help='derive ch/sppf/bev_fpn/height_fusion/z_mix_level/'
                         'z_feat_per_layer/temporal_frames from the config; '
                         'avoids the script silently exporting a different model')
    ap.add_argument('--temporal-frames', type=int, default=1, choices=(1, 2))
    ap.add_argument('--z-mix-level', default='feature',
                    choices=('feature', 'logit', 'none'))
    ap.add_argument('--z-feat-per-layer', type=int, default=8)
    ap.add_argument('--bev-fpn', action='store_true',
                    help='insert the 3-level CSP BEV pyramid')
    ap.add_argument('--neck-shortcut', action='store_true',
                    help='residual in the FPN CSP bottlenecks; the config uses '
                         'False, so this defaults to off')
    ap.add_argument('--sampler', default='grid', choices=('grid', 'gather'))
    ap.add_argument('--fusion-mode', default='max',
                    choices=('max', 'sum', 'masked_mean'))
    ap.add_argument('--target', default='m57',
                    choices=('j6', 'sa8775p', 'm57', 'rk3588'))
    ap.add_argument('--opset', type=int, default=16)
    ap.add_argument('--no-audit', action='store_true')
    args = ap.parse_args()

    if args.from_config:
        import runpy
        cfg = runpy.run_path(args.from_config)
        head = cfg['model']['occupancy_head']
        bev = cfg['model']['bev_constructor']
        bev_bb = cfg['model'].get('bev_backbone', {}) or {}
        args.ch = cfg['_dim_']
        args.sppf = bool(bev_bb.get('use_sppf',
                                    head.get('use_sppf', True)))
        args.bev_fpn = 'bev_fpn' in cfg['model']
        args.height_fusion = bev.get('height_fusion', 'learned')
        args.head_variant = head.get('head_variant', args.head_variant)
        args.refine_3x3 = bool(head.get('refine_3x3', args.refine_3x3))
        args.use_z_mix = bool(head.get('use_z_mix', args.use_z_mix))
        args.use_focal_loss = bool(head.get('use_focal_loss',
                                               args.use_focal_loss))
        args.class_weight_mode = head.get('class_weight_mode',
                                          args.class_weight_mode)
        args.gate_mode = head.get('gate_mode', args.gate_mode)
        args.focal_form = head.get('focal_form', args.focal_form)
        args.focal_center_weight = bool(head.get('focal_center_weight',
                                                   args.focal_center_weight))
        args.z_mix_level = head.get('z_mix_level', 'feature')
        args.z_feat_per_layer = int(head.get('z_feat_per_layer', 8))
        args.temporal_frames = int(cfg.get('temporal_frames', 1))
        args.fusion_mode = bev.get('fusion_mode', args.fusion_mode)
        args.depth_feat = bool(bev.get('depth_feat', False))
        args.depth_weighted = bool(bev.get('depth_weighted', False))
        args.depth_super_bins = int(bev.get('depth_super_bins',
                                           args.depth_super_bins))
        args.depth_floor = float(bev.get('depth_floor', args.depth_floor))
        args.z_fold_channels = int(bev.get('z_fold_channels',
                                           args.z_fold_channels))
        args.depth_bins = int(bev.get('depth_bins', args.depth_bins))
        args.depth_min = float(bev.get('depth_min', args.depth_min))
        args.depth_max = float(bev.get('depth_max', args.depth_max))
        print('from-config: ch=%d sppf=%s bev_fpn=%s height=%s z_mix=%s(k=%d) '
              'temporal=%d fusion=%s depth_feat=%s(%d bins %.1f-%.1f m)'
              % (args.ch, args.sppf, args.bev_fpn,
                 args.height_fusion, args.z_mix_level,
                 args.z_feat_per_layer, args.temporal_frames,
                 args.fusion_mode, args.depth_feat, args.depth_bins,
                 args.depth_min, args.depth_max))

    os.makedirs(args.out_dir, exist_ok=True)
    out_onnx = os.path.join(args.out_dir, args.name)

    exporter = _load('export_gsdocc_edge_standalone',
                     'export_gsdocc_edge_standalone.py')
    argv = ['--out', out_onnx, '--ch', str(args.ch), '--sampler', args.sampler,
            '--fusion-mode', args.fusion_mode,
            '--target', args.target, '--opset', str(args.opset),
]
    if args.sppf:
        argv.append('--sppf')
    if args.bev_fpn:
        argv.append('--bev-fpn')
    argv += ['--head-variant', args.head_variant]
    if not args.refine_3x3:
        argv.append('--no-refine-3x3')
    if not args.use_z_mix:
        argv.append('--no-z-mix')
    if not args.use_focal_loss:
        argv.append('--no-focal')
    argv += ['--class-weight-mode', args.class_weight_mode]
    argv += ['--height-fusion', args.height_fusion]
    argv += ['--z-mix-level', args.z_mix_level]
    argv += ['--temporal-frames', str(args.temporal_frames)]
    argv += ['--z-feat-per-layer', str(args.z_feat_per_layer)]
    if args.depth_feat:
        argv += ['--depth-feat',
                 '--depth-bins', str(args.depth_bins),
                 '--depth-min', str(args.depth_min),
                 '--depth-max', str(args.depth_max)]
    if args.depth_weighted:
        argv += ['--depth-weighted',
                 '--depth-super-bins', str(args.depth_super_bins),
                 '--depth-floor', str(args.depth_floor),
                 '--depth-bins', str(args.depth_bins),
                 '--depth-min', str(args.depth_min),
                 '--depth-max', str(args.depth_max)]
    argv += ['--z-fold-channels', str(args.z_fold_channels),
             '--focal-form', args.focal_form,
             '--gate-mode', args.gate_mode]
    if args.focal_center_weight:
        argv.append('--focal-center-weight')
    if args.checkpoint:
        argv += ['--checkpoint', args.checkpoint]
        if args.use_ema:
            argv.append('--use-ema')
    elif args.allow_random_weights:
        argv.append('--allow-random-weights')
    if args.no_audit:
        argv.append('--no-audit')

    result = exporter.run_export(argv)

    # ---- manifest ----
    import onnx
    import torch
    from verify_npu_conformance import check_iron_laws, op_histogram

    model = _retry(lambda: onnx.load(out_onnx))
    hist = op_histogram(model)
    _, laws = check_iron_laws(model)
    elements = 0
    for init in model.graph.initializer:
        n = 1
        for d in init.dims:
            n *= int(d)
        elements += n

    manifest = {
        'tool': 'build_edge_deploy',
        'generated_at': datetime.datetime.now(datetime.timezone.utc)
                        .isoformat(timespec='seconds'),
        'torch': torch.__version__,
        'onnx': os.path.basename(out_onnx),
        'sha256': _sha256(out_onnx),
        'size_bytes': _retry(lambda: os.path.getsize(out_onnx)),
        'target': args.target,
        'sampler': args.sampler,
        'fusion_mode': args.fusion_mode,
        'opset': args.opset,
        'channels': int(args.ch),
        'head_variant': args.head_variant,
        'refine_3x3': bool(args.refine_3x3),
        'use_z_mix': bool(args.use_z_mix),
        'use_focal_loss': bool(args.use_focal_loss),
        'class_weight_mode': args.class_weight_mode,
        'height_fusion': args.height_fusion,
        'z_mix_level': args.z_mix_level,
        'temporal_frames': int(args.temporal_frames),
        'depth_feat': bool(args.depth_feat),
        'depth_weighted': bool(args.depth_weighted),
        'depth_super_bins': int(args.depth_super_bins),
        'depth_floor': float(args.depth_floor),
        'z_fold_channels': int(args.z_fold_channels),
        'focal_form': args.focal_form,
        'focal_center_weight': bool(args.focal_center_weight),
        'gate_mode': args.gate_mode,
        'depth_bins': int(args.depth_bins),
        'bev_output': bool(result.get('bev_output', False)),
        'grid_frame': 'rows_y_cols_x',
        'eval_layout': _eval_layout(),
        'sppf': bool(args.sppf),
        'folded_pairs': result.get('folded_pairs', 0),
        'training_only_keys': result.get('training_only_keys', 0),
        'fold_drift': result.get('fold_drift', 0.0),
        'fold_drift_rel': result.get('fold_drift_rel', 0.0),
        'random_weights': result.get('random_weights', True),
        'weights_status': result.get('weights_status', 'random'),
        'checkpoint': args.checkpoint,
        'weights': 'ema' if args.use_ema else 'raw',
        'missing_keys': result.get('missing_keys', 0),
        'unexpected_keys': result.get('unexpected_keys', 0),
        'contract': {'inputs': result.get('inputs'),
                     'outputs': result.get('output'),
                     'names_in': [i.name for i in model.graph.input],
                     'names_out': [o.name for o in model.graph.output]},
        'graph': {'nodes': len(model.graph.node),
                  'distinct_ops': len(hist),
                  'ops': dict(sorted(hist.items(), key=lambda kv: -kv[1])),
                  'initializers': len(model.graph.initializer),
                  'initializer_elements': elements},
        'laws': [{'law': name, 'pass': bool(ok), 'detail': str(detail)}
                 for name, ok, detail in laws],
        'gate': {'audit_ok': bool(result.get('ok'))},
    }
    drift_rel = float(manifest.get('fold_drift_rel', 0.0))
    manifest['fold_drift_status'] = ('ok' if drift_rel < 1e-4 else
                                     'warn' if drift_rel < 1e-2 else 'fail')
    manifest['verdict'] = ('PASS'
                           if manifest['gate']['audit_ok']
                           and manifest['fold_drift_status'] != 'fail'
                           and all(l['pass'] for l in manifest['laws'])
                           else 'FAIL')

    path = os.path.join(args.out_dir, 'deploy_manifest.json')
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print('\n================ deploy manifest ================')
    print('onnx        : %s (%.1f MiB)'
          % (manifest['onnx'], manifest['size_bytes'] / 2.0 ** 20))
    print('sha256      : %s' % manifest['sha256'][:24])
    print('nodes       : %d  (%d distinct ops)'
          % (manifest['graph']['nodes'], manifest['graph']['distinct_ops']))
    print('params elem : %d' % elements)
    print('folded pairs: %d   random weights: %s'
          % (manifest['folded_pairs'], manifest['random_weights']))
    print('fold drift  : %.3e (rel %.3e, %s) -- Conv+BN folding changes the '
          'output by this much'
          % (manifest['fold_drift'], manifest['fold_drift_rel'],
             manifest['fold_drift_status']))
    for law in manifest['laws']:
        print('  [%s] %-14s %s' % ('ok' if law['pass'] else 'FAIL',
                                   law['law'], law['detail']))
    print('verdict     : %s' % manifest['verdict'])
    print('manifest    : %s' % path)

    return 0 if manifest['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
