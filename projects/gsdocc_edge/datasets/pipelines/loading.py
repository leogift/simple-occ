#---------------------------------------------------------------------------------------#
# Fork-only pipeline classes, moved out of the vendored mmdet3d fork.                    #
#---------------------------------------------------------------------------------------#
"""Copied verbatim from the GSDOCC fork's ``mmdet3d/datasets/pipelines/loading.py``.

These classes are BEVDet-derived and do not exist in upstream mmdet3d, which is now an
*installed* dependency. Keeping them here is what lets the project drop the vendored
tree: the config resolves ``PrepareImageInputs`` / ``LoadOccupancy`` from this module.

Two intentional edits, both marked inline:

* imports point at the installed ``mmdet3d`` instead of the fork's relative ones;
* ``LoadOccupancy`` reads ``results.get('rotate_bda', 0)``. The edge pipeline does not
  run ``LoadAnnotationsBEVDepth``, which is what used to set ``rotate_bda``; the old
  ``results['rotate_bda']`` would raise KeyError. BDA stays identity unless a pipeline
  sets it explicitly.
"""

import numpy as np
import os
import os.path as osp
import torch
from PIL import Image
from pyquaternion import Quaternion
from torchvision.transforms.functional import rotate

from mmdet3d.datasets import PIPELINES


def mmlabNormalize(img, mean=[123.675, 116.28, 103.53],
                   std=[58.395, 57.12, 57.375], to_rgb=True, debug=False):
    """mmcv's ``imnormalize`` arithmetic, written out.

    The formula is three lines (float cast, optional channel swap, (x-mean)/std),
    and keeping it local means the whole image chain runs without mmcv -- which is
    what makes ``tools/probe_image_pipeline.py`` possible. ``to_rgb`` produces a
    negative-stride view, so the array is made contiguous before it becomes a
    tensor.
    """
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    arr = np.asarray(img)
    if debug:
        print('warning, debug in mmlabNormalize')
        arr = arr.astype(np.float32)
    else:
        arr = arr.astype(np.float32)
        if to_rgb:
            arr = arr[:, :, ::-1]
        arr = (arr - mean) / std
    arr = np.ascontiguousarray(arr)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().float()


def _bgr2hsv(img):
    """BGR float32 -> HSV with mmcv's unit conventions.

    ``cv2.cvtColor`` on a float32 image gives H in [0, 360], S in [0, 1], V in
    [0, 255]; mmcv gives S in [0, 255]. Saturation is only ever *multiplied* by a
    scalar here, so the S unit does not matter -- H and V already match mmcv, which
    is what hue_delta=18 and brightness_delta=32 assume.
    """
    import cv2
    return cv2.cvtColor(np.ascontiguousarray(img, dtype=np.float32),
                        cv2.COLOR_BGR2HSV)


def _hsv2bgr(hsv):
    import cv2
    return cv2.cvtColor(np.ascontiguousarray(hsv, dtype=np.float32),
                        cv2.COLOR_HSV2BGR)


def _photo_metric_np(img, brightness_delta=32, contrast_range=(0.5, 1.5),
                     saturation_range=(0.5, 1.5), hue_delta=18,
                     swap_channels=False, rng=None):
    """Pointwise photometric distortion, mmcv ``PhotoMetricDistortion`` order.

    brightness -> contrast(mode 0) -> BGR2HSV -> saturation -> hue ->
    HSV2BGR -> contrast(mode 1).

    ``swap_channels`` defaults to **False**, unlike mmcv/LaneSegNet: randomly
    permuting BGR breaks the colour order an ImageNet-pretrained backbone was
    trained with, and this network feeds the same tensor to a depth-wise BEV
    path where a channel flip is not a nuisance but a domain change.
    """
    import random as _random
    rng = _random if rng is None else rng
    img = np.asarray(img, dtype=np.float32).copy()

    if rng.randint(0, 2):
        img += rng.uniform(-brightness_delta, brightness_delta)

    mode = rng.randint(0, 2)
    if mode == 1 and rng.randint(0, 2):
        img *= rng.uniform(*contrast_range)

    hsv = _bgr2hsv(img)
    if rng.randint(0, 2):
        hsv[..., 1] *= rng.uniform(*saturation_range)
    if rng.randint(0, 2):
        hsv[..., 0] += rng.uniform(-hue_delta, hue_delta)
        hsv[..., 0][hsv[..., 0] > 360] -= 360
        hsv[..., 0][hsv[..., 0] < 0] += 360
    img = _hsv2bgr(hsv)

    if mode == 0 and rng.randint(0, 2):
        img *= rng.uniform(*contrast_range)

    if swap_channels:
        img = img[..., np.random.permutation(3)]
    return img


@PIPELINES.register_module()
class PhotoMetricDistortionMultiViewImage(object):
    """LaneSegNet-compatible pipeline element operating on ``results['img']``.

    Kept for configs that list it explicitly. ``PrepareImageInputs`` can also run
    the same transform inline through ``photo_metric=dict(type=... )``, which is
    the form the GSDOCC config uses so the ordering stays inside one stage.
    """

    def __init__(self, brightness_delta=32, contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5), hue_delta=18,
                 swap_channels=False):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta
        self.swap_channels = swap_channels

    def __call__(self, results):
        imgs = results['img']
        if isinstance(imgs, np.ndarray):
            imgs = [imgs]
        results['img'] = [
            _photo_metric_np(
                img,
                brightness_delta=self.brightness_delta,
                contrast_range=(self.contrast_lower, self.contrast_upper),
                saturation_range=(self.saturation_lower, self.saturation_upper),
                hue_delta=self.hue_delta,
                swap_channels=self.swap_channels)
            for img in imgs]
        return results


@PIPELINES.register_module()
class LoadOccupancy(object):
    """Load an image from file in monocular 3D object detection. Compared to 2D
    detection, additional camera parameters need to be loaded.

    Args:
        kwargs (dict): Arguments are the same as those in
            :class:`LoadImageFromFile`.
    """

    def __init__(self, occupancy_path='/mount/dnn_data/occupancy_2023/gts',
                    ignore_nonvisible=False,
                    mask='mask_camera',
                    ignore_classes=[]) :
        self.occupancy_path = occupancy_path
        self.ignore_nonvisible = ignore_nonvisible
        self.mask = mask

        self.ignore_classes=ignore_classes

    def __call__(self, results):
        """Call functions to load image and get image meta information.

        Args:
            results (dict): Result dict from :obj:`mmdet.CustomDataset`.

        Returns:
            dict: The dict contains loaded image and meta information.
        """

        scene_name = results['curr']['scene_name']
        sample_token = results['curr']['token']


        occupancy_file_path = osp.join(self.occupancy_path, scene_name, sample_token, 'labels.npz')
        data = np.load(occupancy_file_path)
        occupancy = torch.tensor(data['semantics'])
        visible_mask = torch.tensor(data[self.mask])
        # visible_mask_lidar = data['mask_lidar']
        # visible_mask = torch.ones_like(visible_mask) # remove visible mask

        if self.ignore_nonvisible:
            occupancy[~visible_mask.to(torch.bool)] = 255
            # occupancy[~visible_mask.to(torch.bool) & (occupancy==17)] = 255 # add more voxels to train


        # to BEVDet format
        occupancy = occupancy.permute(2, 0, 1)
        occupancy = torch.rot90(occupancy, 1, [1, 2])
        occupancy = torch.flip(occupancy, [1])
        occupancy = occupancy.permute(1, 2, 0)

        for class_ in self.ignore_classes:
            occupancy[occupancy==class_] = 255
        # NOTE: BDA is identity unless a pipeline sets it (the edge config
        # does not run LoadAnnotationsBEVDepth, so the key may be absent).
        rotate_bda = results.get('rotate_bda', 0)
        if rotate_bda != 0:
            occupancy = occupancy.permute(2, 0, 1)
            occupancy = rotate(occupancy, -rotate_bda, fill=255).permute(1, 2, 0)
            visible_mask = visible_mask.permute(2, 0, 1)
            visible_mask = rotate(visible_mask, -rotate_bda, fill=1).permute(1, 2, 0)

        if results['flip_dx']:
            occupancy = torch.flip(occupancy, [1])
            visible_mask = torch.flip(visible_mask, [1])

        if results['flip_dy']:
            occupancy = torch.flip(occupancy, [0])
            visible_mask = torch.flip(visible_mask, [0])


        results['gt_occupancy'] = occupancy
        results['visible_mask'] = visible_mask
        
        results['visible_mask_bev'] = (occupancy==255).sum(-1)

        return results


@PIPELINES.register_module()
class PrepareImageInputs(object):
    """Load multi channel images from a list of separate channel files.

    Expects results['img_filename'] to be a list of filenames.

    Args:
        to_float32 (bool): Whether to convert the img to float32.
            Defaults to False.
        color_type (str): Color type of the file. Defaults to 'unchanged'.
    """

    def __init__(
        self,
        data_config,
        is_train=False,
        sequential=False,
        ego_cam='CAM_FRONT',
        normalize_cfg=dict(
            mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375],
            to_rgb=True, debug=False),
        # --- knobs adopted from projects/lanesegnet's PrepareImageInputs ---
        input_size=None,        # (H, W); checked, not applied (size is fixed)
        size_divisor=32,        # asserted against input_size; we do not pad
        to_float32=True,        # accepted for config parity
        cam_names=None,         # optional camera-order check
        photo_metric=None,      # dict(type=..., ...) or None; train only
    ):
        self.is_train = is_train
        self.data_config = data_config
        self.normalize_img = mmlabNormalize
        self.sequential = sequential
        self.ego_cam = ego_cam
        self.normalize_cfg = normalize_cfg
        self.to_float32 = bool(to_float32)
        self.cam_names = None if cam_names is None else list(cam_names)
        self.photo_metric = None if photo_metric is None else dict(photo_metric)

        # The BEVDet contract fixes the image size before the model sees it, so
        # there is nothing to pad: a non-multiple of size_divisor is a config
        # error here, not something to paper over with a pad step.
        target = input_size if input_size is not None else \
            (data_config or {}).get('input_size')
        if target is not None and size_divisor is not None:
            h, w = int(target[0]), int(target[1])
            if h % int(size_divisor) or w % int(size_divisor):
                raise ValueError(
                    'input_size %r is not a multiple of size_divisor=%r; the '
                    'edge export assumes a fixed, aligned resolution'
                    % ((h, w), size_divisor))

    def get_rot(self, h):
        return torch.Tensor([
            [np.cos(h), np.sin(h)],
            [-np.sin(h), np.cos(h)],
        ])

    def img_transform(self, img, post_rot, post_tran, resize, resize_dims,
                      crop, flip, rotate):
        # adjust image
        img = self.img_transform_core(img, resize_dims, crop, flip, rotate)

        # post-homography transformation
        post_rot *= resize
        post_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            post_rot = A.matmul(post_rot)
            post_tran = A.matmul(post_tran) + b
        A = self.get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        post_rot = A.matmul(post_rot)
        post_tran = A.matmul(post_tran) + b

        return img, post_rot, post_tran

    def img_transform_core(self, img, resize_dims, crop, flip, rotate):
        # adjust image
        img = img.resize(resize_dims)
        img = img.crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)
        return img

    def choose_cams(self):
        if self.is_train and self.data_config['Ncams'] < len(
                self.data_config['cams']):
            cam_names = np.random.choice(
                self.data_config['cams'],
                self.data_config['Ncams'],
                replace=False)
        else:
            cam_names = self.data_config['cams']
        return cam_names

    def sample_augmentation(self, H, W, flip=None, scale=None):
        fH, fW = self.data_config['input_size']
        if self.is_train:
            resize = float(fW) / float(W)
            resize += np.random.uniform(*self.data_config['resize'])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.data_config['crop_h'])) *
                         newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = self.data_config['flip'] and np.random.choice([0, 1])
            rotate = np.random.uniform(*self.data_config['rot'])
        else:
            resize = float(fW) / float(W)
            resize += self.data_config.get('resize_test', 0.0)
            if scale is not None:
                resize = scale
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_config['crop_h'])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False if flip is None else flip
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def get_sensor2ego_transformation(self,
                                      cam_info,
                                      key_info,
                                      cam_name,
                                      ego_cam=None):
        if ego_cam is None:
            ego_cam = cam_name
        w, x, y, z = cam_info['cams'][cam_name]['sensor2ego_rotation']
        # sweep sensor to sweep ego
        sweepsensor2sweepego_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)
        sweepsensor2sweepego_tran = torch.Tensor(
            cam_info['cams'][cam_name]['sensor2ego_translation'])
        sweepsensor2sweepego = sweepsensor2sweepego_rot.new_zeros((4, 4))
        sweepsensor2sweepego[3, 3] = 1
        sweepsensor2sweepego[:3, :3] = sweepsensor2sweepego_rot
        sweepsensor2sweepego[:3, -1] = sweepsensor2sweepego_tran
        # sweep ego to global
        w, x, y, z = cam_info['cams'][cam_name]['ego2global_rotation']
        sweepego2global_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)
        sweepego2global_tran = torch.Tensor(
            cam_info['cams'][cam_name]['ego2global_translation'])
        sweepego2global = sweepego2global_rot.new_zeros((4, 4))
        sweepego2global[3, 3] = 1
        sweepego2global[:3, :3] = sweepego2global_rot
        sweepego2global[:3, -1] = sweepego2global_tran

        # global sensor to cur ego
        w, x, y, z = key_info['cams'][ego_cam]['ego2global_rotation']
        keyego2global_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)
        keyego2global_tran = torch.Tensor(
            key_info['cams'][ego_cam]['ego2global_translation'])
        keyego2global = keyego2global_rot.new_zeros((4, 4))
        keyego2global[3, 3] = 1
        keyego2global[:3, :3] = keyego2global_rot
        keyego2global[:3, -1] = keyego2global_tran
        global2keyego = keyego2global.inverse()

        sweepsensor2keyego = \
            global2keyego @ sweepego2global @ sweepsensor2sweepego

        # global sensor to cur ego
        w, x, y, z = key_info['cams'][cam_name]['ego2global_rotation']
        keyego2global_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)
        keyego2global_tran = torch.Tensor(
            key_info['cams'][cam_name]['ego2global_translation'])
        keyego2global = keyego2global_rot.new_zeros((4, 4))
        keyego2global[3, 3] = 1
        keyego2global[:3, :3] = keyego2global_rot
        keyego2global[:3, -1] = keyego2global_tran
        global2keyego = keyego2global.inverse()

        # cur ego to sensor
        w, x, y, z = key_info['cams'][cam_name]['sensor2ego_rotation']
        keysensor2keyego_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)
        keysensor2keyego_tran = torch.Tensor(
            key_info['cams'][cam_name]['sensor2ego_translation'])
        keysensor2keyego = keysensor2keyego_rot.new_zeros((4, 4))
        keysensor2keyego[3, 3] = 1
        keysensor2keyego[:3, :3] = keysensor2keyego_rot
        keysensor2keyego[:3, -1] = keysensor2keyego_tran
        keyego2keysensor = keysensor2keyego.inverse()
        keysensor2sweepsensor = (
            keyego2keysensor @ global2keyego @ sweepego2global
            @ sweepsensor2sweepego).inverse()
        return sweepsensor2keyego, keysensor2sweepsensor


    def get_sensor_transforms(self, cam_info, cam_name):
        w, x, y, z = cam_info['cams'][cam_name]['sensor2ego_rotation']
        # sweep sensor to sweep ego
        sensor2ego_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)
        sensor2ego_tran = torch.Tensor(
            cam_info['cams'][cam_name]['sensor2ego_translation'])
        sensor2ego = sensor2ego_rot.new_zeros((4, 4))
        sensor2ego[3, 3] = 1
        sensor2ego[:3, :3] = sensor2ego_rot
        sensor2ego[:3, -1] = sensor2ego_tran
        # sweep ego to global
        w, x, y, z = cam_info['cams'][cam_name]['ego2global_rotation']
        ego2global_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)
        ego2global_tran = torch.Tensor(
            cam_info['cams'][cam_name]['ego2global_translation'])
        ego2global = ego2global_rot.new_zeros((4, 4))
        ego2global[3, 3] = 1
        ego2global[:3, :3] = ego2global_rot
        ego2global[:3, -1] = ego2global_tran
        return sensor2ego, ego2global

    def get_inputs(self, results, scale=None):
        imgs = []
        rots = []
        trans = []
        intrins = []
        post_rots = []
        post_trans = []
        sensor2egos = []
        ego2globals = []
        cam_names = self.choose_cams()
        if self.cam_names is not None and list(cam_names) != self.cam_names:
            raise ValueError('sample camera order %r != pipeline cam_names %r'
                             % (list(cam_names), self.cam_names))
        results['cam_names'] = cam_names
        canvas = []
        sensor2sensors = []
        results['img_augs'] = {}
        for cam_name in cam_names:
            cam_data = results['curr']['cams'][cam_name]
            filename = cam_data['data_path']
            img = Image.open(filename)
            # i+=1
            # if cam_name == "CAM_FRONT":
            # print("filename", filename)
            # img.save("test_img_{}.png".format(cam_name))
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)

            intrin = torch.Tensor(cam_data['cam_intrinsic'])

            sensor2keyego, sensor2sensor = \
                self.get_sensor2ego_transformation(results['curr'],
                                                   results['curr'],
                                                   cam_name,
                                                   self.ego_cam)
            rot = sensor2keyego[:3, :3]
            tran = sensor2keyego[:3, 3]
            sensor2ego, ego2global = \
                self.get_sensor_transforms(results['curr'], cam_name)
            # image view augmentation (resize, crop, horizontal flip, rotate)
            if results.get('tta_config', None) is not None:
                flip = results['tta_config']['tta_flip']
            else: flip = None
            img_augs = self.sample_augmentation(
                H=img.height, W=img.width, flip=flip, scale=scale)
            resize, resize_dims, crop, flip, rotate = img_augs
            results['img_augs'][cam_name] = img_augs
            img, post_rot2, post_tran2 = \
                self.img_transform(img, post_rot,
                                   post_tran,
                                   resize=resize,
                                   resize_dims=resize_dims,
                                   crop=crop,
                                   flip=flip,
                                   rotate=rotate)

            # for convenience, make augmentation matrices 3x3
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            if self.is_train and self.photo_metric is not None:
                # Pointwise, so applying it after the resize/crop/flip/rotate is
                # equivalent to LaneSegNet applying it before them.
                kw = {k: v for k, v in self.photo_metric.items() if k != 'type'}
                arr = _photo_metric_np(np.asarray(img, dtype=np.float32), **kw)
                img = Image.fromarray(
                    arr.round().clip(0, 255).astype(np.uint8))
            canvas.append(np.array(img))
            imgs.append(self.normalize_img(img, **self.normalize_cfg))

            if self.sequential:
                assert 'adjacent' in results
                for adj_info in results['adjacent']:
                    filename_adj = adj_info['cams'][cam_name]['data_path']
                    img_adjacent = Image.open(filename_adj)
                    img_adjacent = self.img_transform_core(
                        img_adjacent,
                        resize_dims=resize_dims,
                        crop=crop,
                        flip=flip,
                        rotate=rotate)
                    imgs.append(self.normalize_img(img_adjacent, **self.normalize_cfg))
            intrins.append(intrin)
            rots.append(rot)
            trans.append(tran)
            post_rots.append(post_rot)
            post_trans.append(post_tran)
            sensor2sensors.append(sensor2sensor)
            sensor2egos.append(sensor2ego)
            ego2globals.append(ego2global)

        if self.sequential:
            for adj_info in results['adjacent']:
                post_trans.extend(post_trans[:len(cam_names)])
                post_rots.extend(post_rots[:len(cam_names)])
                intrins.extend(intrins[:len(cam_names)])

                # align
                trans_adj = []
                rots_adj = []
                sensor2sensors_adj = []
                for cam_name in cam_names:
                    adjsensor2keyego, sensor2sensor = \
                        self.get_sensor2ego_transformation(adj_info,
                                                           results['curr'],
                                                           cam_name,
                                                           self.ego_cam)
                    rot = adjsensor2keyego[:3, :3]
                    tran = adjsensor2keyego[:3, 3]
                    rots_adj.append(rot)
                    trans_adj.append(tran)
                    sensor2sensors_adj.append(sensor2sensor)
                for cam_name in cam_names:
                    sensor2ego, ego2global = \
                        self.get_sensor_transforms(adj_info, cam_name)
                    sensor2egos.append(sensor2ego)
                    ego2globals.append(ego2global)

                rots.extend(rots_adj)
                trans.extend(trans_adj)
                sensor2sensors.extend(sensor2sensors_adj)
        imgs = torch.stack(imgs)
        
        sensor2egos = torch.stack(sensor2egos)
        ego2globals = torch.stack(ego2globals)

        rots = torch.stack(rots)
        trans = torch.stack(trans)
        intrins = torch.stack(intrins)
        post_rots = torch.stack(post_rots)
        post_trans = torch.stack(post_trans)
        sensor2sensors = torch.stack(sensor2sensors)
        results['canvas'] = canvas
        results['sensor2sensors'] = sensor2sensors
        return (imgs, rots, trans, intrins, post_rots, post_trans), (sensor2egos, ego2globals)

    def __call__(self, results):
        results['img_inputs'], results['aux_cam_params'] = self.get_inputs(results)
        return results
