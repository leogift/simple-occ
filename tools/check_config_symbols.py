#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Every `type=` in the config must resolve to something that actually exists.          #
#---------------------------------------------------------------------------------------#
"""Static guard for the "vendored fork -> installed dependency" boundary.

The config names registry entries as strings, so nothing fails until the mmdet3d path
runs -- and that path needs mmcv, which most checks here cannot install. This tool
resolves the names the only way that is possible without mmcv: it scans ``projects/``
for class/function definitions and compares the config's ``type=`` values against them
plus an explicit allowlist of names that come from the installed libraries.

It is a static check, not a runtime one. It catches the failure we actually hit: a
class moved out of the vendored tree while the config kept pointing at it.

Usage::

    python tools/check_config_symbols.py [config]
"""
import ast
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CFG = os.path.join(ROOT, 'projects', 'configs', 'gsdocc_edge_regnet.py')

# Names that come from the installed stack (mmcv / mmdet / upstream mmdet3d).
# Keep this list short and explicit: it is the contract with the environment.
UPSTREAM = {
    # mmcv
    'AdamW', 'EpochBasedRunner', 'TextLoggerHook', 'TensorboardLoggerHook',
    # upstream mmdet3d pipelines / datasets
    'Collect3D', 'DefaultFormatBundle3D', 'NuScenesDataset', 'Custom3DDataset',
    'LoadAnnotations3D', 'LoadMultiViewImageFromFiles', 'NormalizeMultiviewImage',
    'RandomScaleImageMultiViewImage', 'PadMultiViewImage', 'MultiScaleFlipAug3D',
    # opt-in via dataset_type
    'build_dataset', 'build_dataloader',
}


def collect_project_symbols():
    """Every class / function defined anywhere under projects/."""
    names = set()
    for dirpath, _, files in os.walk(os.path.join(ROOT, 'projects')):
        for f in files:
            if not f.endswith('.py') or f.startswith('._'):
                continue
            path = os.path.join(dirpath, f)
            try:
                tree = ast.parse(open(path, encoding='utf-8').read())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    names.add(node.name)
    return names


def collect_config_types(path):
    src = open(path, encoding='utf-8').read()
    # type='X'  and  type=dataset_type with  dataset_type = 'X'
    # (?<![A-Za-z_]) matters: `img_info_prototype='bevdet'` must not be read as a
    # registry `type=` (the string "prototype" ends with "type").
    names = set(re.findall(
        r"(?<![A-Za-z_])type\s*=\s*'([A-Za-z_][A-Za-z0-9_]*)'", src))
    for var, val in re.findall(
            r"^([A-Za-z_]\w*)\s*=\s*'([A-Za-z_][A-Za-z0-9_]*)'\s*$",
            src, flags=re.M):
        if re.search(r'(?<![A-Za-z_])type\s*=\s*%s\b' % re.escape(var), src):
            names.add(val)
    return names


def main(argv):
    cfg = argv[1] if len(argv) > 1 else DEFAULT_CFG
    if not os.path.exists(cfg):
        print('ERROR: no such config: %s' % cfg)
        return 2

    defined = collect_project_symbols()
    wanted = collect_config_types(cfg)
    print('config : %s' % os.path.relpath(cfg, ROOT))
    print('types  : %d unique' % len(wanted))
    print('project: %d symbols defined under projects/' % len(defined))

    from_project, from_upstream, unknown = [], [], []
    for name in sorted(wanted):
        if name in defined:
            from_project.append(name)
        elif name in UPSTREAM:
            from_upstream.append(name)
        else:
            unknown.append(name)

    print('\nresolved in projects/ (%d): %s' % (len(from_project),
                                                ', '.join(from_project)))
    print('resolved in installed stack (%d): %s' % (len(from_upstream),
                                                    ', '.join(from_upstream)))
    if unknown:
        print('\nUNRESOLVED (%d): %s' % (len(unknown), ', '.join(unknown)))
        print('  -> either define it under projects/, or add it to UPSTREAM in this '
              'file if it really ships with mmcv/mmdet/mmdet3d.')
        print('==> FAIL')
        return 1

    print('\n==> PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
