# Next-run candidate: base geometry + inverse-frequency class weights and
# stronger depth supervision. Do not use it to resume the 2026-12-15 run;
# that run was trained with counts_log and depth weight 0.3.
custom_imports = dict(
    imports=['projects.gsdocc_edge'])

# --------------------------------------------------------------------------- #
# Shared constants (match the public config's occupancy geometry)             #
# --------------------------------------------------------------------------- #
point_cloud_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
num_cls = 18                       # 0 others, 1-16 obj, 17 free
# Must be the same 18 slots the losses use (models/losses/nusc_param.py
# nusc_class_names, index 17 = free). A shorter list here does not affect the
# forward pass but silently mislabels logs and visualisations.
class_names = [
    'empty', 'barrier', 'bicycle', 'bus', 'car', 'construction', 'motorcycle',
    'pedestrian', 'trafficcone', 'trailer', 'truck', 'driveable_surface',
    'other', 'sidewalk', 'terrain', 'mannade', 'vegetation', 'free']

input_modality = dict(use_lidar=False, use_camera=True, use_radar=False,
                      use_map=False, use_external=False)

cam_names = (
    'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
num_cams = 6

# Upstream mmdet3d has no occupancy GT and no `img_info_prototype='bevdet'`;
# the fork's dataset moved to projects/gsdocc_edge/datasets/nuscenes_occ.py.
dataset_type = 'NuScenesOccDataset'
data_root = 'data/nuscenes/'

# BEV lattice for the view transform.
bev_h_, bev_w_, num_z_ = 100, 100, 8
_dim_ = 128

# 固定图像输入；nuScenes 常用 256x704。
img_h_, img_w_ = 256, 704

_occ_hw = 200                     # occupancy head up-samples 100 -> 200
Dz = 16                            # occupancy height layers

# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #
model = dict(
    type='GSDOCCEdge',
    stateless_mode=True,
    streaming_mode=False,
    # Detector path: temporal_frames>1 requires an explicit prev_bev (see
    # GSDOCCEdge.bev_from_img). The standalone trainer/export produce it;
    # the mmdet3d Collect3D pipeline does not.
    temporal_frames=2,
    img_backbone=dict(
        type='TorchvisionRegNet',
        arch='regnet_x_800mf',
        out_indices=(1, 2, 3),          # stride 8/16/32, channels 128/288/672
        # The standalone trainer/exporter build TorchvisionRegNet with its
        # defaults: all stages trainable, BN in eval.  Do not add a freeze key
        # here; no builder reads it, and a different value would be a dead
        # claim.  If a freeze arm is needed, wire it through build_edge_model
        # first.
        pretrained=True),
    # 三级 -> 单个 stride-8 输出，后续只有一条采样路径。
    img_neck=dict(
        type='SingleScaleFPN',
        in_channels=[128, 288, 672],
        out_channel=_dim_),
    # 逐样本 LUT + 原生双线性采样；LUT 由 loader/导出器输入。
    bev_constructor=dict(
        type='ConstantSimpleBEV',
        num_cams=num_cams,
        num_z=num_z_,
        in_channels=_dim_,
        out_channels=_dim_,             # folded BEV width (= head in_channel)
        mid_channels=128,               # per-z-slice width
        bev_h=bev_h_,
        bev_w=bev_w_,
        input_size=(img_h_, img_w_),
        stride=8,
        cam_names=cam_names,
        # masked_mean: average only over cameras whose pixel lands inside the
        # feature map (per-camera validity mask). MAX relies on ReLU + zero
        # padding and can drop a camera that sees a cell with negative features;
        # masked_mean is a semantic change and needs retraining. The validity
        # flag rides in the LUT's third channel, so the graph has no
        # comparison/boolean ops (Slice/Mul/ReduceSum/Div only).
        fusion_mode='masked_mean',
        sampler='grid',
        # P0-1 fix: mix heights BEFORE collapsing them. 'mean' averaged the 8
        # z slices first, so the head's z-mix could not recover height (the
        # information was already gone). The learned 1x1 sees mid*num_z
        # channels, matching the public 3D-conv intent; +~2.3 GMAC.
        # P1-2: preserve z groups and mix neighbouring heights with a
        # channel-folded kz=3 depthwise block (rank-4, no Conv3d).
        height_fusion='zfold',
        z_fold_channels=16,
        # P0-2: K-super-bin depth weighting over the existing 8 z samples;
        # the LUT carries d_z as its 4th channel.  The old additive 2-ch
        # summary is kept as an ablation switch (depth_feat), not stacked.
        depth_feat=False,
        depth_weighted=True,
        depth_super_bins=8,
        depth_floor=0.1,
        depth_bins=80,
        depth_min=2.0,
        depth_max=42.0),
    # Optional BEV-space backbone/neck (ported from GSDOCC).  The input is
    # the 64x128 SimpleBEV lattice, not the image feature map.
    bev_backbone=dict(
        type='SimpleBackbone',
        in_channel=_dim_,
        out_channels=(128, 256, 512),
        # YOLOv5 SPPF (RF=13) at the stride-4 stage: same receptive field as the
        # old head-side placement, 16x less area. MaxPool/Conv/Concat only.
        use_sppf=True),
    bev_fpn=dict(
        type='SingleScaleFPN',
        in_channels=(128, 256, 512),
        out_channel=_dim_),
    occupancy_head=dict(
        type='HardwareFriendlyDecoupleOccHead',
        in_channel=_dim_,
        out_channel=num_cls,
        Dz=Dz,
        mid_channel=_dim_ // 2,
        final_occ_size=(_occ_hw, _occ_hw, Dz),
        upsample_scale=2,
        # Large receptive field without large kernels: (K-1)/2 stacked 3x3
        # depthwise convs (RF=K) + 1x1 pointwise + residual. Replaces the public
        # head's large-kernel UniRepLKNet stage; folds to zero BN on export.
        # --- head layout decision (lowres 2D folded) ---
        # P0-1: 3x3 mixing at feature resolution, 1x1 at output resolution.
        # refine_3x3 keeps one 3x3 at 200x200 (改法 B, ~+2.95 GMAC); set False
        # for 改法 A.
        head_variant='lowres',
        refine_3x3=True,
        # z mixing now lives in the BEV constructor (learned height_fusion above):
        # mixing after the mean could not recover height, so the head-side arm is
        # off. 'none' also removes the 1x1 expansion to Dz*k, so the classifier
        # reads the already height-mixed 128 channels directly.
        use_z_mix=False,
        z_mix_level='none',
        z_feat_per_layer=4,
        # P1-1: direct BCE on the geometric branch. Without it the branch is
        # only trained through the multiplicative gate and saturates.
        geo_loss_weight=0.5,
        balance_cls_weight=True,
        # Next-run candidate: counts_log only spans ~1.8x on mini; use the
        # real balancing option so rare object classes can affect mIoU.
        # inverse_freq is clipped to 0.1-10 in the head.
        class_weight_mode='inverse_freq',
        use_focal_loss=True,
        focal_form='sigmoid',
        focal_center_weight=True,
        gate_mode='feature',
        free_index=17,
        # RayIoU only looks at the first hit, i.e. at surface voxels. This adds
        # CE on the GT surface shell to align training with that metric. 0 = off.
        surface_loss_weight=0.2,
        # NOTE: focal is ~19.5x smaller than CE at initialisation (measured:
        # 0.171 vs 3.346 on identical random logits), so the same weight means a
        # much weaker classification term than before. 100 is kept for
        # comparability with the CE runs; re-calibrate (~2000) before treating
        # the loss balance as final.
        loss_weight_cfg=dict(
            loss_voxel_ce_weight=100.0,
            loss_voxel_sem_scal_weight=1.0,
            loss_voxel_geo_scal_weight=1.0,
            loss_voxel_lovasz_weight=1.0,
        ),
    ))

# --------------------------------------------------------------------------- #
# Training-only auxiliary supervision (not a model component: build_model only
# walks ``model``, so this stays at the top level). The depth head never reaches
# the export graph; the exporter drops its ``depth_head.*`` keys by name.
# --------------------------------------------------------------------------- #
# B: 2-frame temporal. The graph takes a third input (prev_bev) and the runtime
# is responsible for warping it into the current ego frame; the standalone
# trainer does that warp itself (translation only).
temporal_frames = 2

# Next-run candidate: depth_ce stayed ~2.9-3.1 at 45 epochs with weight 0.3,
# so give the depth branch more of the loss budget. Bins/range still live on
# ``bev_constructor``.
depth_supervision = dict(weight=0.5)

# GSDL: mix GT LiDAR depth probabilities into the lifting weights early in
# training, then move to predicted depth (training-only; graph unchanged).
depth_gt_mix = True

# --------------------------------------------------------------------------- #
# Data pipeline (skeleton: reconcile with your working GSDOCC loader)         #
# --------------------------------------------------------------------------- #
# NOTE: the edge detector expects a plain ``img`` tensor ``(B, N, 3, H, W)``
# plus ``bev_grid`` ``(N, num_z*bev_h, bev_w, 2)``. The public GSDOCC pipeline
# packs ``img_inputs`` as a list; add an unpack step or adapt the collect keys.
# BuildBEVGrid reads lidar2img from img_metas and writes bev_grid.
# Same mean/std as projects/lanesegnet, but to_rgb=False: LaneSegNet loads with
# cv2 (BGR) and therefore swaps, while this pipeline loads with PIL (already RGB).
# Leaving to_rgb=True here would swap R and B relative to
# tools/train_edge_mini.py, which is the verified training path and matches the
# ImageNet-pretrained backbone's expected channel order.
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=False)

# Photometric augmentation, adopted from LaneSegNet's train-only stage. Applied
# inside PrepareImageInputs right before normalization; it is pointwise, so the
# result is identical to running it before the geometry.
photo_metric_cfg = dict(
    type='PhotoMetricDistortionMultiViewImage',
    brightness_delta=32, contrast_range=(0.5, 1.5),
    saturation_range=(0.5, 1.5), hue_delta=18,
    # LaneSegNet/mmcv also randomise the channel order by default; off here
    # because the backbone is ImageNet-pretrained on RGB.
    swap_channels=False)

_train_image_cfg = dict(
    type='PrepareImageInputs', 
    is_train=True, 
    data_config=dict(
        cams=list(cam_names), 
        Ncams=num_cams, 
        input_size=(img_h_, img_w_),
        src_size=(900, 1600), resize=(-0.06, 0.11), rot=(-5.4, 5.4),
        flip=True, crop_h=(0.0, 0.0), resize_test=0.00),
    # Shared with projects/lanesegnet (same class name, same knobs):
    input_size=(img_h_, img_w_),
    normalize_cfg=img_norm_cfg, 
    size_divisor=32, 
    front_crop=None,
    cam_names=list(cam_names),
    to_float32=True, 
    photo_metric=photo_metric_cfg)

_test_image_cfg = dict(
    type='PrepareImageInputs',
    is_train=False,
    data_config=dict(
        cams=list(cam_names), 
        Ncams=num_cams,
        input_size=(img_h_, img_w_),
        src_size=(900, 1600), resize=(0.0, 0.0), rot=(0.0, 0.0),
        flip=False, crop_h=(0.0, 0.0), resize_test=0.00),
    input_size=(img_h_, img_w_),
    normalize_cfg=img_norm_cfg,
    size_divisor=32,
    front_crop=None,
    cam_names=list(cam_names),
    to_float32=True)

train_pipeline = [
    dict(**_train_image_cfg),
    dict(type='BuildBEVGrid', pc_range=point_cloud_range,
         bev_h=bev_h_, bev_w=bev_w_, num_z=num_z_, stride=8,
         cam_names=list(cam_names), half_pixel='exact',
         input_size=(img_h_, img_w_), apply_bda=True, strict=True,
         include_valid=True, include_depth=True, depth_scale=42.0),
    dict(type='LoadOccupancy', ignore_nonvisible=True,
         occupancy_path='data/nuscenes/gts'),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img', 'bev_grid', 'gt_occupancy',
                                 'visible_mask']),
]

test_pipeline = [
    dict(**_test_image_cfg),
    dict(type='BuildBEVGrid', pc_range=point_cloud_range,
         bev_h=bev_h_, bev_w=bev_w_, num_z=num_z_, stride=8,
         cam_names=list(cam_names), half_pixel='exact',
         input_size=(img_h_, img_w_), apply_bda=True, strict=True,
         include_valid=True, include_depth=True, depth_scale=42.0),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img', 'bev_grid', 'img_metas',
                                 'visible_mask']),
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=8,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
        classes=class_names,
        test_mode=False,
        modality=input_modality,
        img_info_prototype='bevdet',
        use_sequence_group_flag=True,
        box_type_3d='LiDAR'),
    val=dict(
        type=dataset_type,
        data_root='data/nuscenes/',
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        test_mode=True,
        modality=input_modality,
        img_info_prototype='bevdet',
        box_type_3d='LiDAR'),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        test_mode=True,
        modality=input_modality,
        img_info_prototype='bevdet',
        box_type_3d='LiDAR'))

# --------------------------------------------------------------------------- #
# Schedule (occupancy only; start from scratch, no load_from)                 #
# --------------------------------------------------------------------------- #
total_epochs = 60

optimizer = dict(type='AdamW', lr=1e-4,
    paramwise_cfg=dict(custom_keys={'img_backbone': dict(lr_mult=0.1)}),
    weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=20, norm_type=2))
lr_config = dict(policy='CosineAnnealing', 
    warmup='linear',
    warmup_iters=500, 
    warmup_ratio=0.01,
    min_lr_ratio=1e-3)
evaluation = dict(interval=10, pipeline=test_pipeline)
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook'),
                                      dict(type='TensorboardLoggerHook')])
checkpoint_config = dict(interval=1, max_keep_ckpts=5)
dist_params = dict(backend='nccl')
auto_scale_lr = dict(base_batch_size=8)

work_dir = 'work_dirs/gsdocc_regnet'
