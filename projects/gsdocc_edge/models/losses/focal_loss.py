#---------------------------------------------------------------------------------------#
# Multi-class focal loss for the occupancy head.                                        #
#---------------------------------------------------------------------------------------#
"""Occupancy focal loss: softmax (default) and public-style sigmoid forms.

The implementation is device-agnostic and accepts any spatial shape.  It keeps
two auditable options:

* ``form='softmax'`` -- the standard channel-wise focal loss with gather on the
  target class.  It is the default for local training.
* ``form='sigmoid'`` with ``center_weight=True`` -- the public GSD-OCC style:
  one-hot targets, alpha-balanced sigmoid focal, and a radial centre prior
  computed from the actual H/W.  This is the form used by the edge config for
  comparison with the public training recipe.

The old implementation's CUDA-only ``self.c`` buffer and hard-coded 200x200
spatial prior are gone; the centre prior is built from the tensor shape.  No
device assumptions, no fixed grid size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomFocalLoss(nn.Module):
    """Focal loss over the channel axis (``dim=1``), any tensor rank."""

    def __init__(self, gamma=2.0, loss_weight=1.0, ignore_index=255,
                 form='softmax', alpha=0.25, center_weight=False):
        super().__init__()
        if form not in ('softmax', 'sigmoid'):
            raise ValueError("focal form must be 'softmax' or 'sigmoid'")
        self.gamma = float(gamma)
        self.loss_weight = float(loss_weight)
        self.ignore_index = int(ignore_index)
        self.form = str(form)
        self.alpha = float(alpha)
        self.center_weight = bool(center_weight)

    def forward(self, pred, target, weight=None, ignore_index=None,
                reduction_override=None, avg_factor=None):
        """``pred``: ``(B, C, ...)`` logits; ``target``: ``(B, ...)`` labels."""
        ig = self.ignore_index if ignore_index is None else int(ignore_index)
        target = target.long()
        valid = target != ig
        if not bool(valid.any()):
            # Keep the graph connected so DDP/amp never see a None grad.
            return pred.sum() * 0.0

        # gather needs a legal index everywhere; ignored voxels are masked out
        # after the fact (clamp alone would keep 255 and go out of bounds).
        safe = torch.where(valid, target, torch.zeros_like(target))
        if self.form == 'softmax':
            logp = F.log_softmax(pred, dim=1)
            logp_t = logp.gather(1, safe.unsqueeze(1)).squeeze(1)   # (B, ...)
            pt = logp_t.exp()
            loss = -(1.0 - pt).pow(self.gamma) * logp_t
            if weight is not None:
                loss = loss * weight[safe]
            loss = loss[valid]
            return self.loss_weight * loss.mean()

        # Public-style multi-label sigmoid focal.  One-hot targets, alpha
        # balance and an optional radial centre prior (computed from the actual
        # spatial shape, never hard-coded 200x200).  Training-only: no NPU
        # constraint applies.
        c = int(pred.shape[1])
        tgt_oh = F.one_hot(safe, num_classes=c + 1)[..., :c]
        tgt_oh = tgt_oh.permute(0, -1, *range(1, tgt_oh.dim() - 1)).float()
        logits = pred
        p = torch.sigmoid(logits)
        pt = (1.0 - p) * tgt_oh + p * (1.0 - tgt_oh)
        focal_w = ((self.alpha * tgt_oh
                    + (1.0 - self.alpha) * (1.0 - tgt_oh))
                   * pt.pow(self.gamma))
        ce = F.binary_cross_entropy_with_logits(
            logits, tgt_oh, reduction='none')
        loss = ce * focal_w
        if weight is not None:
            wv = weight.view(1, c, *([1] * (loss.dim() - 2)))
            loss = loss * wv
        if self.center_weight and loss.dim() >= 4:
            # radial prior on the BEV H,W axes (dims 2,3), broadcast over D
            h, w = int(loss.shape[2]), int(loss.shape[3])
            ys = torch.arange(h, device=loss.device, dtype=loss.dtype) - h / 2.0
            xs = torch.arange(w, device=loss.device, dtype=loss.dtype) - w / 2.0
            yy, xx = torch.meshgrid(ys, xs, indexing='ij')
            cmap = torch.sqrt(yy * yy + xx * xx)
            cmap = cmap / cmap.max().clamp(min=1e-6) + 1.0
            shape = [1, 1, h, w] + [1] * (loss.dim() - 4)
            loss = loss * cmap.view(*shape)
        if not bool(valid.any()):
            return pred.sum() * 0.0
        loss_per_voxel = loss.sum(dim=1)
        return self.loss_weight * loss_per_voxel[valid].mean()
