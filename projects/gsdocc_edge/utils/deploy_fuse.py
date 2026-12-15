#---------------------------------------------------------------------------------------#
# NPU-friendly GSDOCC: recursive Conv+BN folding for the deploy graph.                  #
#---------------------------------------------------------------------------------------#
"""Recursive deployment folding for the edge config.

The edge modules use only ``Conv2d + BatchNorm2d + ReLU`` stacks (no GN/LN/IN,
no 3D conv). ``deploy_fuse`` folds every Conv2d+BN pair into a single Conv2d so
the exported graph carries zero BatchNormalization nodes, and calls the
``deploy_fuse``/``reparameterize`` hooks of blocks that own their own folding
(the stacked-depthwise occupancy block).

``fuse_conv_bn_eval`` is numerically exact in FP32. Folding is only meaningful
in eval mode: call it after the model is trained / calibrated, and do not switch
back to train afterwards.

History: the first revision counted folded pairs but never wrote the rebuilt
``Sequential`` back to its parent, so the count looked right while the graph kept
its BN nodes. ``_fold_recursive`` now assigns the replacement through
``setattr``, and the probe asserts that no ``BatchNorm2d`` survives.
"""

import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval


# NOTE: a ``_fuse_conv_transpose_bn`` helper used to live here. It is gone
# because nothing in the edge model constructs a ConvTranspose2d any more (the
# head restores resolution with nearest-upsample + 3x3). The lesson it encoded --
# ``fuse_conv_bn_eval`` scales dim 0, while a transposed conv stores BN channels
# on dim 1, so it is silently wrong when in == out -- is recorded in
# project notes. Do not reintroduce
# a transposed conv on the export path without reintroducing this rule.


def _fold_sequence(module):
    """Fold Conv + BN pairs inside one ``nn.Sequential``."""
    if not isinstance(module, nn.Sequential):
        return module, 0
    new, changed, i = [], 0, 0
    children = list(module)
    while i < len(children):
        cur = children[i]
        nxt = children[i + 1] if i + 1 < len(children) else None
        if isinstance(cur, nn.Conv2d) and isinstance(nxt, nn.BatchNorm2d):
            new.append(fuse_conv_bn_eval(cur, nxt))
            changed += 1
            i += 2
        else:
            new.append(cur)
            i += 1
    if not changed:
        return module, 0
    return nn.Sequential(*new), changed


def _fold_recursive(module):
    """Walk children, replacing every Sequential whose Conv+BN pairs folded.

    Note: the *root* module is not folded -- a bare ``Sequential`` passed as the
    top-level argument keeps its BN. Every call site in this project passes the
    detector (whose stacks are children), and ``tools/probe_deploy_fuse.py``
    wraps a test Sequential to match that contract.
    """
    total = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Sequential):
            new_child, folded = _fold_sequence(child)
            if folded:
                setattr(module, name, new_child)
                child = new_child
                total += folded
        total += _fold_recursive(child)
    return total


def deploy_fuse(model, inplace=True):
    """Recursively fold Conv+BN and run block-level folding hooks.

    Args:
        model (nn.Module): The detector or any submodule.
        inplace (bool): If True (default), mutate ``model`` in place and switch
            it to eval.

    Returns:
        int: Number of Conv+BN pairs folded.
    """
    # 1) Block hooks first; they own the ordering of their internal norm layers.
    for module in list(model.modules()):
        if module is model:
            continue
        hook = getattr(module, 'deploy_fuse', None)
        if callable(hook):
            hook()

    # 2) Re-parameterise any Rep block that exposes it.
    for module in list(model.modules()):
        hook = getattr(module, 'reparameterize', None)
        if callable(hook):
            hook()

    # 3) Fold remaining Conv2d+BatchNorm2d pairs anywhere in the tree.
    folded = _fold_recursive(model)

    if inplace:
        model.eval()
    return folded
