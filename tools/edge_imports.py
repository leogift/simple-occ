#---------------------------------------------------------------------------------------#
# Load project leaf modules without executing projects/gsdocc_edge/__init__.py.         #
#---------------------------------------------------------------------------------------#
"""Why this exists.

``projects/gsdocc_edge/__init__.py`` imports the model package, which imports
``mmdet3d.models`` for the registries -- and that needs mmcv. The standalone tools
(exporter, trainer, probes) must run with torch only, so they load the leaf files
by path instead of importing the package. Keep that boundary: never import
``projects.gsdocc_edge`` from a tool that is supposed to run without mmcv.
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'projects', 'gsdocc_edge')


def _ensure_pkg(dir_parts, pkg_name):
    """Register a synthetic package so ``from .common import ...`` resolves.

    ``sppf.py`` imports its helper from ``.common``; loading it as a bare module
    by path would fail with "attempted relative import with no known parent".
    """
    import types
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    m = types.ModuleType(pkg_name)
    m.__path__ = [os.path.join(PKG, *dir_parts)]
    m.__package__ = pkg_name
    sys.modules[pkg_name] = m
    return m


def load(name, *parts):
    """Load ``projects/gsdocc_edge/<parts>.py`` as module ``name`` and register it."""
    path = os.path.join(PKG, *parts) + '.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bev_grid():
    return load('gsdocc_edge_bev_grid', 'utils', 'bev_grid')


def occ_layout():
    return load('gsdocc_edge_occ_layout', 'utils', 'occ_layout')


def occ_metrics():
    return load('gsdocc_edge_occ_metrics', 'utils', 'occ_metrics')


def samplers():
    return load('gsdocc_edge_samplers', 'models', 'modules', 'samplers')


def sppf():
    _ensure_pkg(('models', 'modules'), 'gsdocc_edge_modules')
    return load('gsdocc_edge_modules.sppf', 'models', 'modules', 'sppf')
