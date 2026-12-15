#---------------------------------------------------------------------------------------#
# Occupancy logits -> evaluation layout (X, Y, Z).                                     #
#---------------------------------------------------------------------------------------#
"""Convert rank-4 head logits to the ``(X, Y, Z)`` label map the metric expects.

The head returns ``(B, num_cls * Dz, H, W)`` with channel ``k = cls*Dz + d``.
The spatial axes of that map depend on how the BEV lattice was laid out, so the
mapping to the nuScenes ``(X, Y, Z)`` GT is **three independent switches**:

``transpose``  swap the two spatial axes
``flip_h``     flip the first spatial axis
``flip_w``     flip the second spatial axis

Every axis permutation of the plane is one combination of these, so the
``(transpose, flip_h, flip_w)`` triple covers all eight cases. The public
detector's ``permute -> flip([2]) -> rot90(-1)`` chain turns out to be the pure
transpose ``(True, False, False)`` -- identified by search, not by hand
(``python -m ...occ_layout`` prints the match).

Which triple is correct is a property of the BEV lattice, not of the maths, so it
is **measured, not assumed**: ``tools/probe_occ_layout.py --sweep`` scores all
eight against real GT and prints the ranking. The shipped default is
``DEFAULT_LAYOUT`` below, selected by the 2026-12-12 training-frame check; the
ranking is model-dependent, so re-run the sweep after a full training run before
quoting numbers -- a lightly trained model can rank poorly-separated cases
ambiguously.
"""

import torch

# Orientation of the evaluation label volume. Two different questions live here
# and must not be conflated:
#
# 1. Which metric axis does a GT array row mean?  tools/probe_depth_supervision
#    projects GT voxels into the cameras and answers rows -> x (front coverage
#    0.59 with that mapping vs 0.013 without). That is a property of the label
#    volume, used to build depth targets.
# 2. Which axis order does the HEAD emit?  That is what this switch fixes.
#
# (2) was assumed to equal (1). It does not: on the same weights,
#
#     layout                 overfit-8 mIoU   iter_2592 mIoU / RayIoU
#     (False, False, False)       26.48          5.38 / 1.77
#     (True,  False, False)        6.85          3.61 / 0.85
#
# and a direct check on three training samples puts argmax agreement at 0.77-0.82
# against the GT as loaded, versus 0.06-0.10 against the transposed GT. The loss
# trains the head against the loaded GT, so the evaluator must use the same frame.
# RayIoU (index 0 = x) agreeing with mIoU rules out "better numbers from a rotated
# metric". Everything above was measured on 2026-12-12 checkpoints; re-run
# tools/probe_occ_layout.py --sweep after any change to the BEV lattice.
#
# Still open: flip_h/flip_w cannot be separated from coverage, and the sweep on a
# weak model is not decisive between flips, so both stay False until a scene with
# asymmetric occupancy is tested.
DEFAULT_LAYOUT = dict(transpose=False, flip_h=False, flip_w=False)


def logits_to_label_map(logits, dz, transpose=None, flip_h=None, flip_w=None,
                        layout=None):
    """``(B, num_cls*Dz, H, W)`` logits -> ``(H', W', D)`` uint8 labels.

    Args:
        logits (torch.Tensor): rank-4 occupancy logits, ``k = cls * Dz + d``.
        dz (int): Height layers (``head.Dz``).
        transpose, flip_h, flip_w (bool | None): Spatial-axis switches. Any
            ``None`` falls back to ``layout`` (or ``DEFAULT_LAYOUT``).
        layout (dict | None): Overrides for unspecified switches.

    Returns:
        numpy.ndarray: ``(H', W', D)`` class labels in the evaluation frame.
    """
    if logits.dim() != 4:
        raise ValueError('logits must be rank 4, got %r'
                         % (tuple(logits.shape),))
    batch, channels, height, width = [int(v) for v in logits.shape]
    if batch != 1:
        raise ValueError('evaluation expects batch 1, got %d' % batch)
    if dz is None:
        raise ValueError('dz is required (pass head.Dz)')
    dz = int(dz)
    if channels % dz:
        raise ValueError('channels %d is not divisible by Dz %d'
                         % (channels, dz))
    num_cls = channels // dz

    base = dict(DEFAULT_LAYOUT)
    if layout:
        base.update(layout)
    if transpose is not None:
        base['transpose'] = bool(transpose)
    if flip_h is not None:
        base['flip_h'] = bool(flip_h)
    if flip_w is not None:
        base['flip_w'] = bool(flip_w)

    # (B, cls, d, H, W) -> (H, W, d, cls) -> softmax over classes
    x = logits.view(batch, num_cls, dz, height, width).permute(0, 3, 4, 2, 1)
    x = x.softmax(dim=-1)[0]
    if base['transpose']:
        x = x.transpose(0, 1)
    if base['flip_h']:
        x = torch.flip(x, [0])
    if base['flip_w']:
        x = torch.flip(x, [1])
    return x.argmax(dim=-1).cpu().numpy().astype('uint8')


if __name__ == '__main__':
    # Self-check: identify which (transpose, flip_h, flip_w) triple reproduces
    # the public ``flip([2]) -> rot90(-1)`` chain. Deriving it on paper is easy
    # to get wrong, so it is searched, not assumed.
    C, D, H, W = 18, 4, 6, 5
    torch.manual_seed(0)
    logits = torch.randn(1, C * D, H, W)

    x = logits.view(1, C, D, H, W).permute(0, 3, 4, 2, 1).softmax(-1)[0]
    x = x.permute(3, 2, 0, 1)
    x = torch.flip(x, [2])
    x = torch.rot90(x, -1, [2, 3])
    x = x.permute(2, 3, 1, 0)
    ref = x.argmax(-1).numpy()

    matches = []
    for tr in (False, True):
        for fh in (False, True):
            for fw in (False, True):
                out = logits_to_label_map(logits, dz=D, transpose=tr,
                                          flip_h=fh, flip_w=fw)
                if out.shape == ref.shape and bool((out == ref).all()):
                    matches.append((tr, fh, fw))
    print('public chain ==', matches or 'no triple (unexpected)')
    print('default layout :', DEFAULT_LAYOUT)
