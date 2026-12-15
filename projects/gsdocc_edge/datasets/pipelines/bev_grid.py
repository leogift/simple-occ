#---------------------------------------------------------------------------------------#
# NPU-friendly GSDOCC: per-sample BEV LUT building inside the data loader.               #
#---------------------------------------------------------------------------------------#
"""Build the per-sample 3D->2D sampling LUT used by ``ConstantSimpleBEV``.

Why this file was rewritten
---------------------------
The previous version read ``img_metas['lidar2img']``. With this project's
``img_info_prototype='bevdet'`` the nuScenes dataset never writes that key --
the geometry lives in ``results['img_inputs']`` as
``(imgs, rots, trans, intrins, post_rots, post_trans, bda)``. Reading a missing
key silently fell back to a wrong assumption, and even when present the matrix
was the *pre-augmentation* one, so the LUT sampled a different image than the
backbone saw.

This version builds the exact ego->augmented-pixel matrix from ``img_inputs``,
the same quantities the LSS view transformer consumes, so there is a single
source of geometry::

    p_aug = post_rots * (K * (R^T (x - t))) + post_trans      (per camera)
    x_ego = inv(bda) * v_lattice                              (BEV aug)

Composing them gives ``lidar2img_aug = P2d @ K4 @ Rt @ inv(bda4)``.

Conventions verified against the source
---------------------------------------
* ``img_transform`` builds ``p_aug = R p + t`` in pixel units
  (``loading.py:1017-1036``); ``get_lidar_coor`` inverts it as
  ``p = R^-1 (p_aug - t)`` (``view_transformer.py``).
* ``rots``/``trans`` are camera->ego; ``intrins`` is the 3x3 camera matrix.
* ``bda_rot`` is the 3x3 BEV augmentation already applied to ego points before
  voxelisation in LSS, so it must be inverted when projecting lattice points.
"""

import numpy as np

from mmdet3d.datasets import PIPELINES
from ...utils import bev_grid


def build_lidar2img(rots, trans, intrins, post_rots, post_trans, bda=None):
    """Compose the exact ego/lidar -> augmented-pixel matrix per camera.

    Args:
        rots (np.ndarray): ``(N, 3, 3)`` camera -> ego rotation.
        trans (np.ndarray): ``(N, 3)`` camera -> ego translation.
        intrins (np.ndarray): ``(N, 3, 3)`` camera intrinsic.
        post_rots (np.ndarray): ``(N, 3, 3)`` image augmentation rotation.
        post_trans (np.ndarray): ``(N, 3)`` image augmentation translation.
        bda (np.ndarray | None): ``(3, 3)`` BEV augmentation applied to ego
            points; ``None`` keeps identity.

    Returns:
        np.ndarray: ``(N, 4, 4)`` lidar -> augmented pixel (depth in row 2).
    """
    rots = np.asarray(rots, dtype=np.float64)
    trans = np.asarray(trans, dtype=np.float64).reshape(-1, 3)
    intrins = np.asarray(intrins, dtype=np.float64)
    post_rots = np.asarray(post_rots, dtype=np.float64)
    post_trans = np.asarray(post_trans, dtype=np.float64).reshape(-1, 3)

    n = rots.shape[0]
    for name, arr in (('trans', trans), ('intrins', intrins),
                      ('post_rots', post_rots), ('post_trans', post_trans)):
        if arr.shape[0] != n:
            raise ValueError('%s has %d cameras, rots has %d'
                             % (name, arr.shape[0], n))

    bda4 = np.eye(4, dtype=np.float64)
    if bda is not None:
        bda = np.asarray(bda, dtype=np.float64)
        if bda.shape != (3, 3):
            raise ValueError('bda must be (3,3), got %r' % (bda.shape,))
        bda4[:3, :3] = bda
    bda_inv = np.linalg.inv(bda4)

    out = np.zeros((n, 4, 4), dtype=np.float64)
    for i in range(n):
        # ego -> camera: x_cam = R^T (x_ego - t)
        rt = np.eye(4, dtype=np.float64)
        rt[:3, :3] = rots[i].T
        rt[:3, 3] = -rots[i].T @ trans[i]
        # camera -> pixel
        k4 = np.eye(4, dtype=np.float64)
        k4[:3, :3] = intrins[i]
        # original pixel -> augmented pixel: p_aug = R p + t, applied to the
        # dehomogenised pixel. The projector divides by the third component,
        # which carries the camera depth d, so the translation must sit on that
        # depth column (index 2), scaled by 1 and then divided by d. Putting it
        # in the affine column (index 3) divides t by d and blows up near the
        # camera plane -- that is the classic composition bug this line avoids.
        p4 = np.eye(4, dtype=np.float64)
        p4[:2, :2] = post_rots[i][:2, :2]
        p4[:2, 2] = post_trans[i][:2]
        out[i] = p4 @ k4 @ rt @ bda_inv
    return out


def _split_img_inputs(img_inputs):
    """Return ``(rots, trans, intrins, post_rots, post_trans, bda)`` as numpy."""
    if hasattr(img_inputs, 'data'):
        img_inputs = img_inputs.data
    if not isinstance(img_inputs, (list, tuple)) or len(img_inputs) < 6:
        raise RuntimeError(
            'BuildBEVGrid needs results["img_inputs"] with at least 6 entries '
            '(rots, trans, intrins, post_rots, post_trans); got %r'
            % (type(img_inputs),))
    rots, trans, intrins = img_inputs[1:4]
    post_rots, post_trans = img_inputs[4:6]
    bda = img_inputs[6] if len(img_inputs) > 6 else None
    arr = np.asarray
    return (arr(rots), arr(trans), arr(intrins), arr(post_rots),
            arr(post_trans), None if bda is None else arr(bda))


@PIPELINES.register_module()
class BuildBEVGrid(object):
    """Build the per-sample BEV LUT inside the data loader.

    Reads ``results['img_inputs']`` (preferred) and writes
    ``results['bev_grid']`` as ``(num_cams, num_z*bev_h, bev_w, 2)`` float32.
    Falls back to ``img_metas['lidar2img']`` only when ``img_inputs`` is absent,
    with a warning that the result may miss the image augmentation.
    """

    def __init__(self, pc_range, bev_h, bev_w, num_z=2, stride=8,
                 cam_names=None, half_pixel='exact', input_size=None,
                 apply_bda=True, strict=True, include_valid=False,
                 include_depth=False, depth_scale=42.0):
        self.pc_range = [float(v) for v in pc_range]
        self.bev_h = int(bev_h)
        self.bev_w = int(bev_w)
        self.num_z = int(num_z)
        self.stride = int(stride)
        self.cam_names = None if cam_names is None else list(cam_names)
        self.half_pixel = half_pixel
        self.input_size = None if input_size is None else tuple(int(v)
                                                                for v in input_size)
        self.apply_bda = bool(apply_bda)
        self.strict = bool(strict)
        self.include_valid = bool(include_valid)
        self.include_depth = bool(include_depth)
        self.depth_scale = float(depth_scale)

    def _size_from_metas(self, results):
        if self.input_size is not None:
            return self.input_size
        img = results.get('img')
        if isinstance(img, (list, tuple)) and img:
            h, w = img[0].shape[:2]
            return (int(h), int(w))
        metas = results.get('img_metas')
        meta = metas[0] if isinstance(metas, (list, tuple)) else metas
        if isinstance(meta, (list, tuple)):
            meta = meta[0]
        for key in ('pad_shape', 'img_shape'):
            if meta is not None and key in meta:
                shape = meta[key]
                shape = shape[0] if isinstance(shape[0], (list, tuple)) else shape
                return (int(shape[0]), int(shape[1]))
        raise RuntimeError(
            'BuildBEVGrid cannot determine the input image size: pass '
            'input_size=... or run after the image is loaded/padded')

    def _l2i(self, results):
        if 'img_inputs' in results:
            rots, trans, intrins, post_rots, post_trans, bda = \
                _split_img_inputs(results['img_inputs'])
            return build_lidar2img(rots, trans, intrins, post_rots,
                                   post_trans, bda if self.apply_bda else None)
        # Legacy fallback: img_metas['lidar2img'] (pre-augmentation).
        metas = results.get('img_metas')
        meta = metas[0] if isinstance(metas, (list, tuple)) else metas
        if isinstance(meta, (list, tuple)):
            meta = meta[0]
        l2i = None if meta is None else meta.get('lidar2img')
        if l2i is None:
            raise RuntimeError(
                'BuildBEVGrid needs results["img_inputs"] (bevdet prototype) or '
                'img_metas["lidar2img"]; neither is present')
        if self.strict:
            raise RuntimeError(
                'img_metas["lidar2img"] is the pre-augmentation matrix; the LUT '
                'would sample a different image than the backbone sees. Run '
                'BuildBEVGrid after PrepareImageInputs, or pass strict=False to '
                'accept the risk explicitly')
        return np.asarray(l2i, dtype=np.float64)

    def __call__(self, results):
        lidar2img = self._l2i(results)
        input_size = self._size_from_metas(results)

        names = self.cam_names
        if names is None:
            names = list(bev_grid.DEFAULT_CAM_ORDER[:lidar2img.shape[0]])
        elif len(names) != lidar2img.shape[0]:
            raise ValueError('cam_names %d != lidar2img %d'
                             % (len(names), lidar2img.shape[0]))

        payload = bev_grid.build_constant_grid(
            pc_range=self.pc_range,
            bev_h=self.bev_h,
            bev_w=self.bev_w,
            num_z=self.num_z,
            lidar2img=lidar2img,
            input_size=input_size,
            stride=self.stride,
            cam_names=names,
            half_pixel=self.half_pixel,
            include_valid=self.include_valid,
            include_depth=self.include_depth,
            depth_scale=self.depth_scale)
        results['bev_grid'] = payload['grid'].astype(np.float32)
        return results

    def __repr__(self):
        return '%s(stride=%d, bev=%dx%d, num_z=%d, bda=%s)' % (
            self.__class__.__name__, self.stride, self.bev_h, self.bev_w,
            self.num_z, self.apply_bda)
