#---------------------------------------------------------------------------------------#
# NPU-friendly GSDOCC detector: RegNet + single-scale PAFPN + SimpleBEV + 2D occ head.  #
#---------------------------------------------------------------------------------------#
"""Image -> BEV -> occupancy, with no CUDA, no 3D conv, no temporal state.

Pipeline::

    img (B,N,3,H,W) -> img_backbone (RegNet) -> img_neck (single-scale PAFPN)
                    -> bev_constructor (ConstantSimpleBEV, native grid_sample)
                    -> occupancy_head (HardwareFriendlyDecoupleOccHead, 2D)

Compared with the public ``GSDOCC`` detector (``gsdocc/detectors/gsdocc.py``),
this fork drops the LSS depth net + CUDA ``bev_pool_v2`` scatter, the stateful
16-frame ``fuse_history``, and the 3D-conv occupancy head. Those removals are
semantic changes and require retraining from scratch.

Data contract (from the Collect3D keys):
    ``img``       -- ``(B, N, 3, H, W)`` float image tensor.
    ``bev_grid``  -- ``(N, num_z*bev_h, bev_w, 2)`` (B=1) or
                     ``(B, N, num_z*bev_h, bev_w, 2)`` per-sample LUT.
    ``gt_occupancy`` -- ``(B, X, Y, Z)`` long occupancy labels (nuScenes format).
"""

import torch
import torch.nn as nn
from mmcv.runner import auto_fp16
from mmdet.models import DETECTORS
from mmdet3d.models import builder
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector


@DETECTORS.register_module()
class GSDOCCEdge(MVXTwoStageDetector):
    """Occupancy-only, NPU-friendly GSDOCC (2-frame when prev_bev is supplied)."""

    def __init__(self,
                 img_backbone=None,
                 img_neck=None,
                 bev_constructor=None,
                 bev_backbone=None,
                 bev_fpn=None,
                 occupancy_head=None,
                 stateless_mode=True,
                 streaming_mode=False,
                 temporal_frames=1,
                 **kwargs):
        super().__init__(img_backbone=img_backbone, img_neck=img_neck,
                         **kwargs)
        # This fork is single frame by design. Accepting the flag and silently
        # ignoring it would ship a config that claims temporal fusion it does
        # not have, so an unsupported request fails loudly instead.
        if streaming_mode:
            raise NotImplementedError(
                'GSDOCCEdge is single-frame (stateless_mode=True); '
                'streaming_mode=True is not implemented. Remove the flag, or '
                'extend the detector with an explicit prev_feature / '
                'prev_anchor / valid_mask I/O contract before enabling it.')
        self.stateless_mode = bool(stateless_mode)
        self.streaming_mode = False
        self.bev_constructor = builder.build_neck(bev_constructor) \
            if bev_constructor is not None else None
        # P0-2: depth-conditioned lifting needs the depth logits at inference.
        self.depth_head = None
        if getattr(self.bev_constructor, 'depth_feat', False) or \
                getattr(self.bev_constructor, 'depth_weighted', False):
            from ..modules.depth_head import DepthHead
            self.depth_head = DepthHead(
                self.bev_constructor.in_channels,
                num_bins=self.bev_constructor.depth_bins,
                min_depth=self.bev_constructor.depth_min,
                max_depth=self.bev_constructor.depth_max,
                num_cams=self.bev_constructor.num_cams,
                cam_aware=getattr(self.bev_constructor, 'depth_weighted',
                                  False))
        # 2-frame temporal contract (same as the exported EdgeNet): prev_bev is
        # supplied by the runtime after an ego-motion warp; zero-init 1x1
        # residual.  The detector path previously had no temporal branch, so
        # config training and export described two different graphs.
        self.temporal = int(temporal_frames) > 1
        self.bev_fuse = None
        if self.temporal:
            c = int(self.bev_constructor.out_channels)
            self.bev_fuse = nn.Conv2d(2 * c, c, 1, bias=True)
            nn.init.zeros_(self.bev_fuse.weight)
            nn.init.zeros_(self.bev_fuse.bias)
        # Optional multi-scale BEV path: SimpleBackbone yields stride 1/2/4,
        # SingleScaleFPN fuses them back to one stride-1 map. The head keeps
        # its single-input interface.
        # Built through build_backbone: SimpleBackbone registers under
        # BACKBONES. (In this mmdet3d tree BACKBONES/NECKS/HEADS are all aliases
        # of one MODELS registry, so lookup is identical either way; the call
        # name is what tells the next reader which kind of module this is.)
        self.bev_backbone = builder.build_backbone(bev_backbone) \
            if bev_backbone is not None else None
        self.bev_fpn = builder.build_neck(bev_fpn) \
            if bev_fpn is not None else None
        if self.bev_fpn is not None and self.bev_backbone is None:
            raise ValueError('bev_fpn requires bev_backbone: SingleScaleFPN '
                             'consumes the backbone\'s three levels')
        self.occupancy_head = builder.build_head(occupancy_head) \
            if occupancy_head is not None else None
        self.fp16_enabled = False

    # ------------------------------------------------------------------ features
    def extract_img_feat(self, img, **kwargs):
        """Backbone + neck, returning a single-level feature list."""
        B, N, C, H, W = [int(v) for v in img.shape]
        x = self.img_backbone(img.reshape(B * N, C, H, W))
        if isinstance(x, dict):
            x = list(x.values())
        if self.with_img_neck:
            x = self.img_neck(x)
        return x

    def bev_from_img(self, img, bev_grid=None, img_metas=None,
                     prev_bev=None, depth_gt_probs=None, depth_mix=1.0):
        feats = self.extract_img_feat(img)
        feat = feats[0] if isinstance(feats, (list, tuple)) else feats
        depth_logits = self.depth_head(feat) if self.depth_head is not None \
            else None
        bev = self.bev_constructor(feat, img_metas=img_metas,
                                   bev_grid=bev_grid,
                                   depth_logits=depth_logits,
                                   depth_gt_probs=depth_gt_probs,
                                   depth_mix=depth_mix)
        if self.temporal:
            if prev_bev is None:
                raise RuntimeError(
                    'GSDOCCEdge temporal_frames>1 requires prev_bev. The '
                    'mmdet3d Collect3D pipeline does not carry it; use '
                    'tools/train_edge_mini.py (or pass a warped prev_bev '
                    'explicitly) instead of silently training on zeros.')
            bev = bev + self.bev_fuse(torch.cat([bev, prev_bev], dim=1))
        if self.bev_backbone is not None:
            levels = self.bev_backbone(bev)
            bev = self.bev_fpn(list(levels))[0] \
                if self.bev_fpn is not None else levels[0]
        return bev

    # ------------------------------------------------------------------ forward
    @auto_fp16(apply_to=('img',))
    def forward_train(self,
                      img=None,
                      img_metas=None,
                      gt_occupancy=None,
                      bev_grid=None,
                      prev_bev=None,
                      depth_gt_probs=None,
                      depth_mix=1.0,
                      **kwargs):
        bev = self.bev_from_img(img, bev_grid=bev_grid, img_metas=img_metas,
                                prev_bev=prev_bev,
                                depth_gt_probs=depth_gt_probs,
                                depth_mix=depth_mix)
        return self.occupancy_head.forward_train(bev,
                                                 gt_occupancy=gt_occupancy)

    @torch.no_grad()
    def simple_test(self, img=None, img_metas=None, bev_grid=None,
                    prev_bev=None, **kwargs):
        from ...utils.occ_layout import logits_to_label_map

        bev = self.bev_from_img(img, bev_grid=bev_grid, img_metas=img_metas,
                                prev_bev=prev_bev)
        occ = self.occupancy_head(bev)          # (B, num_cls*Dz, H, W)
        # Convert to the CVPR2023 (X, Y, Z) label frame the metric expects.
        # Omitting the flip/rot90 leaves training self-consistent but makes
        # every evaluation number wrong; see utils/occ_layout.py.
        pred = logits_to_label_map(occ, dz=self.occupancy_head.Dz)
        return [dict(pred_occupancy=pred)]

    def forward_test(self, img=None, img_metas=None, bev_grid=None,
                     prev_bev=None, **kwargs):
        return self.simple_test(img=img, img_metas=img_metas,
                                bev_grid=bev_grid, prev_bev=prev_bev, **kwargs)

    @torch.no_grad()
    def deploy_fuse(self):
        """One-shot BN folding for the export graph."""
        self.eval()
        if self.bev_constructor is not None and hasattr(
                self.bev_constructor, 'deploy_fuse'):
            self.bev_constructor.deploy_fuse()
        # Fold plain Conv2d+BN stacks anywhere they remain (e.g. neck convs).
        from ...utils.deploy_fuse import deploy_fuse
        deploy_fuse(self, inplace=True)
        return self
