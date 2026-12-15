"""Torchvision RegNet backbone adapter for the edge config.

The detector consumes three feature levels at strides 8/16/32. Torchvision's
RegNet exposes those as ``trunk_output[1:4]`` for a 256x704 input; the stem and
``trunk_output[0]`` are kept because they are part of the downsampling path.

This is deliberately a thin adapter, not a second RegNet implementation:
weights, blocks and BN behavior stay exactly torchvision's.
"""

import torch.nn as nn

from mmdet3d.models import BACKBONES


def torchvision_version():
    try:
        import torchvision
        return torchvision.__version__
    except Exception:                             # noqa: BLE001
        return 'unknown'


def _make_torchvision_model(arch, pretrained):
    import torchvision

    weights = 'DEFAULT' if pretrained else None
    try:
        return torchvision.models.get_model(arch, weights=weights)
    except (TypeError, AttributeError):
        # Older torchvision releases use ``pretrained=``.
        return getattr(torchvision.models, arch)(pretrained=pretrained)


@BACKBONES.register_module()
class TorchvisionRegNet(nn.Module):
    """RegNet_X_800MF / RegNet_X_1_6GF feature extractor.

    Args:
        arch (str): torchvision architecture name.
        out_indices (sequence[int]): Stage indices to return. For the edge
            config ``(1, 2, 3)`` gives stride 8/16/32 and channels
            ``(128, 288, 672)`` for ``regnet_x_800mf`` at 256x704.
        pretrained (bool): Load torchvision ImageNet weights if available.
        frozen_stages (int): Freeze stem plus this many trunk stages; -1 keeps
            all parameters trainable.
        norm_eval (bool): Keep BatchNorm in eval mode while the module trains.
    """

    def __init__(self, arch='regnet_x_800mf', out_indices=(1, 2, 3),
                 pretrained=False, frozen_stages=-1, norm_eval=True,
                 **kwargs):
        super().__init__()
        model = _make_torchvision_model(arch, pretrained)
        # Keep only the feature path; the classifier would add unused params.
        # torchvision has kept ``stem`` / ``trunk_output`` for RegNet so far, but
        # attribute names are not API: fail with the available names instead of
        # an opaque AttributeError if a future release renames them.
        for attr in ('stem', 'trunk_output'):
            if not hasattr(model, attr):
                raise AttributeError(
                    'torchvision %s has no "%s" on RegNet (available: %s); '
                    'the backbone adapter needs updating'
                    % (torchvision_version(), attr,
                       ', '.join(n for n, _ in model.named_children())))
        self.stem = model.stem
        self.trunk_output = model.trunk_output
        self.arch = str(arch)
        self.out_indices = tuple(int(i) for i in out_indices)
        if not self.out_indices:
            raise ValueError('out_indices must not be empty')
        if max(self.out_indices) >= len(self.trunk_output):
            raise ValueError('out_indices %r exceed %d trunk stages'
                             % (self.out_indices, len(self.trunk_output)))
        self.frozen_stages = int(frozen_stages)
        self.norm_eval = bool(norm_eval)
        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages < 0:
            return
        if self.frozen_stages >= 0:
            for p in self.stem.parameters():
                p.requires_grad = False
        for i in range(min(self.frozen_stages, len(self.trunk_output))):
            for p in self.trunk_output[i].parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.norm_eval:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def init_weights(self):
        # torchvision already initialized the architecture; only re-apply the
        # freeze mask if a caller changed it after construction.
        self._freeze_stages()

    def forward(self, x):
        x = self.stem(x)
        outs = []
        wanted = set(self.out_indices)
        for i, stage in enumerate(self.trunk_output):
            x = stage(x)
            if i in wanted:
                outs.append(x)
        return tuple(outs)
