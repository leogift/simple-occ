"""Bake the 3D->2D sampling lookup table with the exact pixel-centre mapping.

A SimpleBEV-style back-projection has no depth head and no scatter: it samples
the image features at the projection of a *fixed* BEV voxel grid through the
hardware bilinear interpolator (``grid_sample``). On nuScenes the intrinsics
and camera-to-ego extrinsics are constant for the whole dataset, and the
pipeline applies a fixed crop / scale / pad, so ``lidar2img`` -- and hence the
entire sampling grid -- is a constant. This module computes that constant once,
offline, so the deployed graph carries it as an ONNX initializer.

Pixel-centre convention (the one thing that silently biases everything)
----------------------------------------------------------------------
``grid_sample(align_corners=False)`` maps a normalised coordinate ``n`` to the
continuous pixel coordinate ``p = (n + 1) / 2 * W - 0.5``, whose integer values
sit at pixel *centres*. Inverting it gives ``n = (2p + 1) / W - 1``.

A projection produces ``u`` in input-image pixel units, where integer values
are pixel centres (OpenCV convention, which is what ``lidar2img`` follows).
A stride-``s`` feature cell ``i`` averages input pixels
``[i*s, i*s + s - 1]``, so its centre is at input pixel ``i*s + (s-1)/2``::

    p_feat = (u - (s - 1) / 2) / s
    n      = (2 * p_feat + 1) / W_feat - 1 = (2u + 1) / (s * W_feat) - 1

which is independent of ``s`` and equals ``n = (2u + 1) / W_in - 1``.

The naive ``n = 2 * (u / s) / W_feat - 1`` (i.e. ``p_feat = u / s - 0.5``) is
half a pixel off at ``s = 1`` and ``0.5 - (s - 1) / (2s)`` pixels off in
general. A constant half-pixel offset along the ray becomes a metric offset
that grows with range, which is exactly the "半格漂移" defect the GSDOCC
refactor targets. Pass ``half_pixel='simpleocc'`` to reproduce the naive form.

The same half-pixel defect also exists in the current LSS frustum
``create_frustum`` (``torch.linspace(0, W_in - 1, W_feat)``), which places the
first sample at pixel 0 instead of the stride-16 cell centre ``7.5``. This
module is the exact-mapping reference for both the future back-projection and
for verifying any frustum fix.
"""

import numpy as np

# nuScenes 6-camera order used by the GSDOCC config ``data_config['cams']``.
# Only used for diagnostics: the baked grid is stored keyed by camera name so a
# re-ordered dataset cannot silently mismatch it.
DEFAULT_CAM_ORDER = (
    'CAM_FRONT_LEFT',
    'CAM_FRONT',
    'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT',
    'CAM_BACK',
    'CAM_BACK_RIGHT',
)


def bev_sample_points(pc_range, bev_h, bev_w, num_z, z_range=None):
    """Voxel centres of the BEV sampling lattice, in ego/lidar metres.

    The lattice uses cell centres (not cell corners) so a back-projection
    samples the same physical locations the public view transformer would.

    Args:
        pc_range (sequence[float]): ``[x0, y0, z0, x1, y1, z1]``.
        bev_h (int): BEV cells along y (rows).
        bev_w (int): BEV cells along x (columns).
        num_z (int): Number of height layers folded into channels.
        z_range (sequence[float] | None): ``(z0, z1)`` to override the
            ``pc_range`` height span, e.g. to keep the layers near the ground.

    Returns:
        np.ndarray: ``(num_z, bev_h, bev_w, 3)`` float32, ordered
        ``[k, y, x]`` so ``reshape(num_z * bev_h, bev_w)`` is the sample grid
        layout used by the view transformer.
    """
    # BEV 的 6 个边界，可按需覆盖 z 范围。
    x0, y0, z0, x1, y1, z1 = [float(v) for v in pc_range]
    if z_range is not None:
        z0, z1 = float(z_range[0]), float(z_range[1])

    # 每个体素格的物理尺寸。
    dx = (x1 - x0) / float(bev_w)
    dy = (y1 - y0) / float(bev_h)
    dz = (z1 - z0) / float(num_z)

    # +0.5 -> 取格中心，而不是格子边界；与 BEVFormer reference points 对齐。
    xs = x0 + dx * (np.arange(bev_w, dtype=np.float64) + 0.5)
    ys = y0 + dy * (np.arange(bev_h, dtype=np.float64) + 0.5)
    zs = z0 + dz * (np.arange(num_z, dtype=np.float64) + 0.5)

    # 生成 [k,y,x] 顺序的 3D 格点，最后 stack 成 (Nz,Bh,Bw,3)。
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing='ij')
    return np.stack([gx, gy, gz], axis=-1).astype(np.float32)


def project_ego_to_pixels(points, lidar2img, eps=1e-5):
    """Project ego-frame points into every camera.

    Mirrors the LSS/BEVFormer ``lidar2img @ [x, y, z, 1]`` projection with a
    mandatory camera-depth gate, so the baked grid never samples points behind
    a camera (which project to mirrored, perfectly-valid-looking pixels).

    Args:
        points (np.ndarray): ``(P, 3)`` ego/lidar metres.
        lidar2img (np.ndarray): ``(N, 4, 4)`` ego -> input-image pixels.
        eps (float): Minimum camera-frame depth for a point to count as in
            front of the camera.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            ``uv`` ``(N, P, 2)`` float32 pixel coordinates,
            ``depth`` ``(N, P)`` float32 camera-frame z.
    """
    # 校验每个相机都是 4x4 ego->pixel 矩阵。
    lidar2img = np.asarray(lidar2img, dtype=np.float64)
    if lidar2img.ndim != 3 or lidar2img.shape[-2:] != (4, 4):
        raise ValueError(
            'lidar2img must be (N, 4, 4), got %r' % (lidar2img.shape,))
    # 齐次坐标 [x,y,z,1]。
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    hom = np.concatenate(
        [pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)

    # (N,4,4) @ (P,4) -> (N,P,4)
    cam = np.einsum('nij,pj->npi', lidar2img, hom)
    # 第三维是相机深度；用 eps 避免 0 除，后面再用 depth>eps 判无效。
    depth = cam[..., 2]
    safe = np.maximum(depth, eps)
    uv = cam[..., :2] / safe[..., None]
    return uv.astype(np.float32), depth.astype(np.float32)


def normalise_pixels(uv, input_hw, stride, half_pixel='exact'):
    """Pixel coordinates -> ``grid_sample`` normalised coordinates.

    Args:
        uv (np.ndarray): ``(N, P, 2)`` pixel coordinates in the (padded) input
            image the backbone actually consumed.
        input_hw (tuple[int]): ``(H, W)`` of that input image.
        stride (int): Feature stride of the level being sampled.
        half_pixel (str): ``'exact'`` for the ``(2u + 1) / W - 1`` form,
            ``'simpleocc'`` for the ``2u / W - 1`` form (naive, half-pixel off).

    Returns:
        tuple[np.ndarray, np.ndarray]:
            ``grid`` ``(N, P, 2)`` float32 normalised (x, y),
            ``feat_uv`` ``(N, P, 2)`` float32 continuous feature-map pixels.
    """
    if half_pixel not in ('exact', 'simpleocc'):
        raise ValueError(
            "half_pixel must be 'exact' or 'simpleocc', got %r" % (half_pixel,))
    # 输入图像尺寸与 FPN stride 决定特征图大小。
    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    stride = int(stride)
    feat_h, feat_w = in_h // stride, in_w // stride
    if feat_h <= 0 or feat_w <= 0:
        raise ValueError(
            'input_hw %r is smaller than stride %d' % (input_hw, stride))

    uv = np.asarray(uv, dtype=np.float64)
    if half_pixel == 'exact':
        # 像素中心到特征中心的精确映射：
        # p = (u - (s-1)/2)/s ; n = (2p+1)/W_feat - 1
        px = (uv[..., 0] - (stride - 1) * 0.5) / stride
        py = (uv[..., 1] - (stride - 1) * 0.5) / stride
        gx = (2.0 * px + 1.0) / feat_w - 1.0
        gy = (2.0 * py + 1.0) / feat_h - 1.0
    else:
        # 历史 SimpleOCC 约定，仅用于对照。
        px = uv[..., 0] / stride
        py = uv[..., 1] / stride
        gx = 2.0 * px / feat_w - 1.0
        gy = 2.0 * py / feat_h - 1.0

    # grid_sample 需要的 (x,y) 归一化坐标；feat_uv 用于 valid mask。
    grid = np.stack([gx, gy], axis=-1).astype(np.float32)
    feat_uv = np.stack([px, py], axis=-1).astype(np.float32)
    return grid, feat_uv


def build_constant_grid(pc_range,
                        bev_h,
                        bev_w,
                        num_z,
                        lidar2img,
                        input_size,
                        stride,
                        cam_names=None,
                        camera_hw=None,
                        z_range=None,
                        half_pixel='exact',
                        min_depth=1e-3,
                        max_depth=None,
                        include_valid=False,
                        include_depth=False,
                        depth_scale=42.0):
    """Build the constant per-camera sampling grid and validity mask.

    Args:
        pc_range (sequence[float]): BEV metric range.
        bev_h, bev_w (int): BEV lattice size (rows = y, cols = x).
        num_z (int): Height layers folded into the channel axis.
        lidar2img (np.ndarray): ``(N, 4, 4)`` ego -> input-image pixels.
        input_size (tuple[int]): ``(H, W)`` of the network input, i.e. the
            image size *after* crop / scale / pad (the padded size).
        stride (int): FPN stride of the sampled level.
        cam_names (sequence[str] | None): Camera order for diagnostics.
        camera_hw (np.ndarray | None): ``(N, 2)`` *unpadded* per-camera image
            size. Samples landing in the black pad region are rejected when
            given; without it they only contribute zeros.
        z_range (sequence[float] | None): Override the height span.
        half_pixel (str): See :func:`normalise_pixels`.
        min_depth (float): Depth gate on the camera axis.
        max_depth (float | None): Far range gate, metres.

    Returns:
        dict: ``grid`` ``(N, num_z*bev_h, bev_w, 2)`` float32,
        ``valid`` ``(N, num_z*bev_h, bev_w)`` uint8, plus the metadata needed to
        re-derive it.
    """
    lidar2img = np.asarray(lidar2img, dtype=np.float64)
    num_cams = lidar2img.shape[0]
    if cam_names is None:
        cam_names = list(DEFAULT_CAM_ORDER[:num_cams])
    cam_names = list(cam_names)
    if len(cam_names) != num_cams:
        raise ValueError(
            'cam_names has %d entries but lidar2img has %d cameras'
            % (len(cam_names), num_cams))

    # 1) BEV 体素中心 -> 2) 7 相机像素 -> 3) 归一化 grid。
    pts = bev_sample_points(pc_range, bev_h, bev_w, num_z, z_range=z_range)
    pts_flat = pts.reshape(-1, 3)                      # (P, 3)
    uv, depth = project_ego_to_pixels(pts_flat, lidar2img)
    grid, feat_uv = normalise_pixels(uv, input_size, stride, half_pixel)

    # 特征图尺寸用于有效点判断。
    in_h, in_w = int(input_size[0]), int(input_size[1])
    feat_h, feat_w = in_h // stride, in_w // stride

    # A sample is usable only if its *pixel* lands inside the feature map. The
    # upper bound is exclusive: pixel index ``feat_w`` does not exist, and
    # testing the normalised value instead would accept it for a 1-cell map.
    # 有效点：在相机前方，且特征像素落在 [0,W)x[0,H) 内（上界不含）。
    valid = (depth > float(min_depth)) & (feat_uv[..., 0] >= 0) \
        & (feat_uv[..., 0] < feat_w) & (feat_uv[..., 1] >= 0) \
        & (feat_uv[..., 1] < feat_h)

    if camera_hw is not None:
        # 排除 pipeline 在右/下补的黑色 pad：pad 区域不应算有效采样。
        camera_hw = np.asarray(camera_hw, dtype=np.float64).reshape(-1, 2)
        if camera_hw.shape[0] != num_cams:
            raise ValueError(
                'camera_hw must be (N, 2) with N=%d, got %r'
                % (num_cams, camera_hw.shape))
        # Reject the black padding the pipeline adds on the right/bottom.
        # (N, 1) against (N, P): a (N, 1, 1) here would broadcast into (N, N, P).
        # (N,1) 与 (N,P) 广播；不要写成 (N,1,1) 否则会变成 (N,N,P)。
        pad_w = (camera_hw[:, 1] / float(stride))[:, None]
        pad_h = (camera_hw[:, 0] / float(stride))[:, None]
        valid = valid & (feat_uv[..., 0] < pad_w) & (feat_uv[..., 1] < pad_h)

    if max_depth is not None:
        valid = valid & (depth <= float(max_depth))

    # Points behind the camera have depth ~0, so the projection blows up to
    # millions of pixels. They are already excluded by `valid`, but the raw
    # values must not reach the graph: an int16 grid (J6) would overflow and a
    # float grid wastes dynamic range. Park invalid taps at -2.0 (outside
    # [-1, 1], so zeros padding applies) and clamp the rest to [-2, 2].
    grid = np.clip(grid, -2.0, 2.0)
    grid[~valid] = -2.0

    grid = grid.reshape(num_cams, num_z * bev_h, bev_w, 2)
    valid = valid.reshape(num_cams, num_z * bev_h, bev_w)
    if include_depth and not include_valid:
        raise ValueError('include_depth requires include_valid=True')
    if include_valid:
        # Third channel = 0/1 valid flag. The model then needs no comparisons
        # (Greater/Less/And are not usable on the target NPU); the runtime ships
        # the flag with the LUT it already ships.
        grid = np.concatenate(
            [grid, valid[..., None].astype(np.float32)], axis=-1)
    if include_depth:
        # Fourth channel = projected depth normalised by depth_scale (0 for
        # invalid taps). Depth-weighted lifting compares it with the depth
        # head distribution; the value is a pure geometry quantity, available
        # before any network prediction and therefore safe to bake into the LUT.
        dn = np.clip(depth / float(max(float(depth_scale), 1e-3)),
                     0.0, 1.0).reshape(num_cams, num_z * bev_h, bev_w)
        dn = np.where(valid, dn, 0.0).astype(np.float32)
        grid = np.concatenate([grid, dn[..., None]], axis=-1)

    return dict(
        # The BEV frame this LUT was built in. Fixed by ``bev_sample_points``
        # (rows -> y, cols -> x); recorded so a baked LUT can be checked against
        # the model that will consume it instead of being trusted by filename.
        frame='rows_y_cols_x',
        layout_version=1,
        grid=grid.astype(np.float32),
        valid=valid.astype(np.uint8),
        pc_range=np.asarray(pc_range, dtype=np.float32),
        bev_h=int(bev_h),
        bev_w=int(bev_w),
        num_z=int(num_z),
        input_size=np.asarray(input_size, dtype=np.int32),
        stride=np.int32(stride),
        cam_names=np.asarray(cam_names, dtype=object),
        half_pixel=np.asarray(half_pixel, dtype=object),
    )


def grid_coverage(payload):
    """Per-camera coverage of the BEV lattice, for the bake log.

    Returns:
        dict: ``per_cam`` list of ``(name, valid_fraction)``, ``total``
        fraction of BEV cells (lowest height layer) covered by at least one
        camera, ``layers`` list of per-height-layer coverage.
    """
    valid = np.asarray(payload['valid']).astype(bool)
    num_cams, num_pts, _ = valid.shape
    num_z, bev_h, bev_w = (int(payload['num_z']), int(payload['bev_h']),
                           int(payload['bev_w']))
    # 每个相机覆盖多少有效采样。
    per_cam = [(str(n), float(valid[i].mean()))
               for i, n in enumerate(payload['cam_names'])]

    # 任意相机看到即算覆盖；按高度层统计。
    layers = []
    any_cam = valid.any(axis=0).reshape(num_z, bev_h, bev_w)
    for k in range(num_z):
        layers.append(float(any_cam[k].mean()))
    return dict(per_cam=per_cam, layers=layers, total=float(any_cam.mean()))


def save_grid(path, payload):
    """把 LUT 写成压缩 npz；只用 numpy，不依赖 pickle 加载可执行对象。

    Python 字符串/列表若直接交给 ``np.savez_compressed`` 会变成 object 数组，
    读回来时必须 ``allow_pickle=True``，而且 numpy 2.x 写出的 object pickle 在
    numpy 1.x 下会报 ``No module named 'numpy._core'``。这里统一转成普通数组。
    """
    clean = {}
    for key, value in payload.items():
        if key == 'cam_names':
            clean[key] = np.asarray([str(v) for v in value])
        elif isinstance(value, (str, bytes)):
            clean[key] = np.asarray(value)
        else:
            clean[key] = value
    np.savez_compressed(path, **clean)


def load_grid(path):
    """读取 LUT，并把 dtype/容器恢复成模型期望的 Python 类型。"""
    # allow_pickle 只为旧版 object-array 网格保留；save_grid 现在写的是普通数组。
    with np.load(path, allow_pickle=True) as data:
        payload = {k: data[k] for k in data.files}
    # 固定 dtype，避免不同保存工具产生 float64/int64 导致导出差异。
    payload['grid'] = payload['grid'].astype(np.float32)
    payload['valid'] = payload['valid'].astype(np.uint8)
    payload['cam_names'] = [str(n) for n in payload['cam_names']]
    payload['half_pixel'] = str(payload['half_pixel'])
    if 'frame' in payload:
        payload['frame'] = str(payload['frame'])
    if 'layout_version' in payload:
        payload['layout_version'] = int(payload['layout_version'])
    payload['bev_h'] = int(payload['bev_h'])
    payload['bev_w'] = int(payload['bev_w'])
    payload['num_z'] = int(payload['num_z'])
    payload['stride'] = int(payload['stride'])
    payload['input_size'] = tuple(int(v) for v in payload['input_size'])
    payload['pc_range'] = [float(v) for v in payload['pc_range']]
    return payload
