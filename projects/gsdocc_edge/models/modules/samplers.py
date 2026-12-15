#---------------------------------------------------------------------------------------#
# Ported from FlashOCC: projects/simpleocc/models/modules/samplers.py                  #
#---------------------------------------------------------------------------------------#
"""Bilinear sampling: native ``grid_sample`` plus an explicit gather fallback.

Two samplers, one numerics contract:

* ``bilinear_grid_sample`` -- the native ``F.grid_sample(..., align_corners=False,
  padding_mode='zeros')``. This is the default on J6 / SA8775P / M57, which have a
  texture/bilinear unit.
* ``bilinear_gather_sample`` -- an explicit four-corner bilinear gather that is
  numerically equivalent to the native sampler (zero padding outside the map),
  for targets whose toolchain has no texture unit (e.g. RKNN on RK3588) or where
  ``GridSample`` is observed to fall back to the CPU (reported on some J6B
  builds). It is more expensive -- the int64 index tensor dwarfs the feature
  map -- so ``chunk_points`` slices the point axis to cap peak memory.

The gather path is the fallback, not the default. Only switch to it after a
board-level profile shows the native ``GridSample`` is not on the accelerator.
"""

import torch
import torch.nn.functional as F


def bilinear_grid_sample(feature_map, sampling_grid):
    """Native bilinear sample. ``align_corners=False`` matches the baked LUT."""
    return F.grid_sample(feature_map, sampling_grid, mode='bilinear',
                         padding_mode='zeros', align_corners=False)


def _sample_flat_points(feature_map, flat_grid):
    """Four-corner bilinear gather for ``flat_grid`` of shape (B, P, 2).

    Equivalent to ``grid_sample`` with ``padding_mode='zeros'``: a tap outside
    ``[-1, 1]`` contributes zero (handled via the ``keep_*`` masks).
    """
    batch, channels, height, width = feature_map.shape
    num_points = flat_grid.shape[1]
    dtype = feature_map.dtype

    # align_corners=False inverse: p = ((n + 1) * W - 1) / 2.
    x = ((flat_grid[..., 0] + 1.0) * width - 1.0) * 0.5
    y = ((flat_grid[..., 1] + 1.0) * height - 1.0) * 0.5
    # Clamp before the int cast: a float->int overflow is undefined across
    # backends. The masks below zero out any tap that is actually out of range.
    x = x.clamp(-2.0, float(width) + 1.0)
    y = y.clamp(-2.0, float(height) + 1.0)

    x_floor = x.floor()
    y_floor = y.floor()
    weight_x = (x - x_floor).unsqueeze(1)
    weight_y = (y - y_floor).unsqueeze(1)
    weight_x_inv = 1.0 - weight_x
    weight_y_inv = 1.0 - weight_y

    x0 = x_floor.to(torch.int32).unsqueeze(1)
    y0 = y_floor.to(torch.int32).unsqueeze(1)

    keep_x0 = ((x0 >= 0) & (x0 <= width - 1)).to(dtype)
    keep_x1 = ((x0 >= -1) & (x0 <= width - 2)).to(dtype)
    keep_y0 = ((y0 >= 0) & (y0 <= height - 1)).to(dtype)
    keep_y1 = ((y0 >= -1) & (y0 <= height - 2)).to(dtype)

    weight_00 = (weight_x_inv * keep_x0) * (weight_y_inv * keep_y0)
    weight_10 = (weight_x * keep_x1) * (weight_y_inv * keep_y0)
    weight_01 = (weight_x_inv * keep_x0) * (weight_y * keep_y1)
    weight_11 = (weight_x * keep_x1) * (weight_y * keep_y1)

    x0_clamped = x0.clamp(0, width - 1)
    y0_clamped = y0.clamp(0, height - 1)
    x1_clamped = (x0 + 1).clamp(0, width - 1)
    y1_clamped = (y0 + 1).clamp(0, height - 1)

    flat_feature = feature_map.reshape(batch, channels, height * width)

    def corner(x_index, y_index):
        # torch.gather requires int64 indices; arithmetic stays in int32 above.
        index = (y_index * width + x_index).reshape(batch, 1, num_points)
        return torch.gather(flat_feature, 2,
                            index.expand(-1, channels, -1).to(torch.int64))

    sampled = corner(x0_clamped, y0_clamped)
    sampled.mul_(weight_00)
    sampled.addcmul_(corner(x1_clamped, y0_clamped), weight_10)
    sampled.addcmul_(corner(x0_clamped, y1_clamped), weight_01)
    sampled.addcmul_(corner(x1_clamped, y1_clamped), weight_11)
    return sampled


def bilinear_gather_sample(feature_map, sampling_grid, chunk_points=0):
    """Bilinear sample equivalent to ``grid_sample(zeros)``, via Gather.

    Args:
        feature_map (torch.Tensor): ``(B, C, H, W)``.
        sampling_grid (torch.Tensor): ``(B, P_h, P_w, 2)`` normalised coords.
        chunk_points (int): If > 0 and smaller than ``P_h*P_w``, sample the point
            axis in slices of this size to cap the int64 index tensor. 0 keeps a
            single slice.

    Returns:
        torch.Tensor: ``(B, C, P_h, P_w)``.
    """
    batch, channels, height, width = feature_map.shape
    out_h, out_w = sampling_grid.shape[1], sampling_grid.shape[2]
    num_points = out_h * out_w
    flat_grid = sampling_grid.reshape(batch, num_points, 2)

    if chunk_points and chunk_points < num_points:
        start = 0
        sampled = None
        while start < num_points:
            stop = start + chunk_points
            piece = _sample_flat_points(feature_map, flat_grid[:, start:stop])
            sampled = piece if sampled is None else torch.cat((sampled, piece),
                                                              dim=2)
            start = stop
    else:
        sampled = _sample_flat_points(feature_map, flat_grid)
    return sampled.reshape(batch, channels, out_h, out_w)
