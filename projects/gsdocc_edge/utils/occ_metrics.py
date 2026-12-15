#---------------------------------------------------------------------------------------#
# Occupancy evaluation: semantic mIoU and ray-based RayIoU.                             #
#---------------------------------------------------------------------------------------#
"""mIoU and RayIoU for 3D semantic occupancy.

`mIoU` counts voxels. `RayIoU` casts rays and compares the **first hit** (surface
class and distance), which is what the metric in GSD-Occ / SparseOcc reports and
what actually matters for a planner: a voxel-level mIoU can be high while the
visible surface is off by metres.

RayIoU definition implemented here
----------------------------------
For each ray with a GT surface inside the volume:

* TP(c, tau): pred and GT first-hit class equal `c`, and
  ``|d_pred - d_gt| <= tau``
* FP(c, tau): pred first-hit class is `c` but the pair is not TP
* FN(c, tau): GT first-hit class is `c` but the pair is not TP

``RayIoU(c, tau) = TP / (TP + FP + FN)``, and ``mRayIoU`` averages over the
semantic classes (free space excluded) and ``tau in {1, 2, 4}`` m.

Scope / honesty
---------------
This is an independent implementation of that definition, not the official
`raymIoU` script. The official one samples rays from the six camera images;
here the default is a deterministic Fibonacci sphere over the whole volume,
which is calibration-free. Absolute numbers therefore are **not** bit-identical
to reported paper values -- use it for A/B between checkpoints of this project,
and pass explicit ``directions`` to match a specific camera rig.
"""

import numpy as np

FREE_CLASS = 17
IGNORE_CLASS = 255


class Metric_mIoU(object):
    """Semantic mIoU over a fixed voxel grid.

    Args:
        num_classes (int): Total classes including free space.
        pc_range (sequence[float]): ``[x0, y0, z0, x1, y1, z1]`` metres.
        voxel_size (float): Cubic voxel edge, metres.
        free_index (int): Class treated as free (excluded from the mean).
        max_range (float | None): Drop voxels farther than this from the ego.
    """

    def __init__(self, num_classes=18, pc_range=(-40, -40, -1, 40, 40, 5.4),
                 voxel_size=0.4, free_index=FREE_CLASS, max_range=None):
        self.num_classes = int(num_classes)
        self.free_index = int(free_index)
        self.pc_range = [float(v) for v in pc_range]
        self.voxel_size = float(voxel_size)
        self.max_range = max_range
        self.hist = np.zeros((self.num_classes, self.num_classes), np.int64)

    def reset(self):
        self.hist[:] = 0

    def _geom_mask(self, shape):
        if self.max_range is None:
            return None
        xs = self.pc_range[0] + (np.arange(shape[0]) + 0.5) * self.voxel_size
        ys = self.pc_range[1] + (np.arange(shape[1]) + 0.5) * self.voxel_size
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        return np.sqrt(gx ** 2 + gy ** 2) <= float(self.max_range)

    def add_batch(self, pred, gt, mask=None):
        """Accumulate one sample.

        Args:
            pred (np.ndarray): ``(X, Y, Z)`` predicted labels.
            gt (np.ndarray): ``(X, Y, Z)`` GT labels, ``IGNORE_CLASS`` ignored.
            mask (np.ndarray | None): ``(X, Y, Z)`` bool validity mask.
        """
        pred = np.asarray(pred)
        gt = np.asarray(gt)
        if pred.shape != gt.shape:
            raise ValueError('pred %r != gt %r' % (pred.shape, gt.shape))
        valid = (gt >= 0) & (gt < self.num_classes)
        if mask is not None:
            mask = np.asarray(mask).astype(bool)
            if mask.shape != gt.shape:
                raise ValueError('mask %r != gt %r' % (mask.shape, gt.shape))
            valid &= mask
        geom = self._geom_mask(gt.shape)
        if geom is not None:
            valid &= geom[:, :, None]

        g = gt[valid].astype(np.int64)
        p = pred[valid].astype(np.int64)
        p = np.clip(p, 0, self.num_classes - 1)
        np.add.at(self.hist, (g, p), 1)

    def per_class_iou(self):
        hist = self.hist.astype(np.float64)
        inter = np.diag(hist)
        union = hist.sum(1) + hist.sum(0) - inter
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(union > 0, inter / union, np.nan)

    def compute(self):
        iou = self.per_class_iou()
        keep = [c for c in range(self.num_classes) if c != self.free_index]
        values = iou[keep]
        mean = float(np.nanmean(values)) * 100.0 if np.isfinite(values).any() \
            else float('nan')
        return {'mIoU': mean,
                'per_class': {c: (None if not np.isfinite(iou[c])
                                  else float(iou[c]) * 100.0) for c in keep},
                'voxels': int(self.hist.sum())}


def fibonacci_directions(num_rays, z_min=-1.0, z_max=1.0):
    """Deterministic near-uniform directions on the sphere (optionally a band).

    Args:
        num_rays (int): Ray count.
        z_min, z_max (float): Keep directions whose ``cos(elevation)`` lies in
            this band. Full sphere is ``(-1, 1)``.
    """
    i = np.arange(int(num_rays), dtype=np.float64) + 0.5
    # Uniform in z over [z_min, z_max] gives equal solid angle per ray.
    z = z_min + (z_max - z_min) * i / num_rays
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)


class Metric_RayIoU(object):
    """Ray-based IoU: compares first-hit class and distance along each ray.

    Args:
        pc_range (sequence[float]): Volume bounds, metres.
        voxel_size (float): Cubic voxel edge.
        num_classes (int): Classes including free.
        free_index (int): Class that does not terminate a ray.
        thresholds (sequence[float]): Distance tolerances in metres.
        num_rays (int): Default ray budget when ``directions`` is not given.
        max_steps (int): DDA step cap (safety bound).
        directions (np.ndarray | None): ``(R, 3)`` unit directions; defaults to a
            Fibonacci sphere band above the ground plane.
    """

    # Ego footprint, metres (x0, y0, z0, x1, y1, z1). Rays start at the ego
    # origin, so a predicted voxel *inside* the car body terminates every ray at
    # t=0. GT masks that region (255), so GT's first hit is metres away and the
    # comparison collapses to 0 for all classes -- measured: 27266/27266 rays
    # hit predicted class 4 at t=0 on iter_00486. Clearing this box to free on
    # both sides is what makes the metric comparable to camera-origin raymIoU.
    EGO_BOX = (-2.5, -1.2, -1.0, 2.5, 1.2, 2.0)

    def __init__(self, pc_range=(-40, -40, -1, 40, 40, 5.4), voxel_size=0.4,
                 num_classes=18, free_index=FREE_CLASS,
                 ignore_index=IGNORE_CLASS, thresholds=(1.0, 2.0, 4.0),
                 num_rays=4096, max_steps=600, directions=None, ego_box=None):
        self.pc_range = np.asarray(pc_range, dtype=np.float64)
        self.voxel_size = float(voxel_size)
        self.num_classes = int(num_classes)
        self.free_index = int(free_index)
        self.ignore_index = int(ignore_index)
        self.thresholds = tuple(float(t) for t in thresholds)
        self.max_steps = int(max_steps)
        self.ego_box = self.EGO_BOX if ego_box is None else ego_box
        self._ego_cache = {}
        if directions is None:
            # Mostly-horizontal band: camera-like coverage without calibration.
            directions = fibonacci_directions(num_rays, z_min=-0.25, z_max=0.45)
        self.directions = self._normalise(directions)
        self.reset()

    @staticmethod
    def _normalise(d):
        d = np.asarray(d, dtype=np.float64).reshape(-1, 3)
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        if np.any(norm < 1e-9):
            raise ValueError('ray direction with zero length')
        return d / norm

    def _ego_mask(self, shape):
        """Boolean volume of the ego footprint, or None when disabled."""
        if self.ego_box is None:
            return None
        key = tuple(int(v) for v in shape)
        if key in self._ego_cache:
            return self._ego_cache[key]
        lo = self.pc_range[:3]
        vs = self.voxel_size
        x0, y0, z0, x1, y1, z1 = [float(v) for v in self.ego_box]
        i0 = max(0, int(np.floor((x0 - lo[0]) / vs)))
        i1 = min(key[0], int(np.ceil((x1 - lo[0]) / vs)))
        j0 = max(0, int(np.floor((y0 - lo[1]) / vs)))
        j1 = min(key[1], int(np.ceil((y1 - lo[1]) / vs)))
        k0 = max(0, int(np.floor((z0 - lo[2]) / vs)))
        k1 = min(key[2], int(np.ceil((z1 - lo[2]) / vs)))
        m = np.zeros(key, bool)
        m[i0:i1, j0:j1, k0:k1] = True
        self._ego_cache[key] = m
        return m

    def reset(self):
        n_cls, n_t = self.num_classes, len(self.thresholds)
        self.tp = np.zeros((n_cls, n_t), np.int64)
        self.fp = np.zeros((n_cls, n_t), np.int64)
        self.fn = np.zeros((n_cls, n_t), np.int64)
        self.rays_evaluated = 0

    def _first_hit(self, occ):
        """DDA traversal. Returns (class, distance) per ray; -1 / inf if none."""
        occ = np.asarray(occ)
        shape = occ.shape
        lo = self.pc_range[:3]
        hi = self.pc_range[3:]
        vs = self.voxel_size
        dirs = self.directions
        n_rays = dirs.shape[0]

        # Ego origin is inside the volume; start there.
        origin = np.zeros(3)
        t_exit = np.full(n_rays, np.inf)
        for axis in range(3):
            d = dirs[:, axis]
            with np.errstate(divide='ignore', invalid='ignore'):
                t_hi = (hi[axis] - origin[axis]) / d
                t_lo = (lo[axis] - origin[axis]) / d
            t_exit = np.minimum(t_exit, np.where(d >= 0, t_hi, t_lo))

        vox = np.floor((origin - lo) / vs).astype(np.int64)
        vox = np.broadcast_to(vox, (n_rays, 3)).copy()
        step = np.sign(dirs).astype(np.int64)

        with np.errstate(divide='ignore', invalid='ignore'):
            boundary = lo[None, :] + (vox + (step > 0)) * vs
            t_max = np.where(dirs != 0, (boundary - origin[None, :]) / dirs,
                             np.inf)
            t_delta = np.where(dirs != 0, np.abs(vs / dirs), np.inf)

        hit_cls = np.full(n_rays, -1, np.int64)
        hit_t = np.full(n_rays, np.inf)
        alive = np.ones(n_rays, bool)
        t_now = np.zeros(n_rays)

        for _ in range(self.max_steps):
            if not alive.any():
                break
            inside = (alive
                      & (vox[:, 0] >= 0) & (vox[:, 0] < shape[0])
                      & (vox[:, 1] >= 0) & (vox[:, 1] < shape[1])
                      & (vox[:, 2] >= 0) & (vox[:, 2] < shape[2]))
            if inside.any():
                cls = np.full(n_rays, -1, np.int64)
                idx = np.nonzero(inside)[0]
                cls[idx] = occ[vox[idx, 0], vox[idx, 1], vox[idx, 2]]
                free = (cls == self.free_index) | (cls == self.ignore_index) \
                    | (cls < 0)
                newly = inside & ~free
                hit_cls[newly] = cls[newly]
                hit_t[newly] = t_now[newly]
                alive &= ~newly

            axis = np.argmin(t_max, axis=1)
            rows = np.arange(n_rays)
            vox[rows, axis] += step[rows, axis]
            t_now = t_max[rows, axis]
            t_max[rows, axis] += t_delta[rows, axis]
            alive &= (t_now < t_exit)
        return hit_cls, hit_t

    def add_batch(self, pred, gt, mask=None):
        """Accumulate one sample. Rays without a GT surface are skipped."""
        pred = np.asarray(pred)
        gt = np.asarray(gt)
        if pred.shape != gt.shape:
            raise ValueError('pred %r != gt %r' % (pred.shape, gt.shape))
        if mask is not None:
            mask = np.asarray(mask).astype(bool)
            gt = np.where(mask, gt, self.ignore_index)
            pred = np.where(mask, pred, self.ignore_index)

        ego = self._ego_mask(gt.shape)
        if ego is not None:
            # Both sides get the same treatment: the ego body is not scene
            # content, and an unsupervised prediction there would otherwise
            # terminate every ray at t=0.
            gt = gt.copy()
            pred = pred.copy()
            gt[ego] = self.free_index
            pred[ego] = self.free_index

        g_cls, g_t = self._first_hit(gt)
        p_cls, p_t = self._first_hit(pred)
        evaluated = (g_cls >= 0) & (g_cls < self.num_classes) \
            & (g_cls != self.free_index)
        self.rays_evaluated += int(evaluated.sum())
        if not evaluated.any():
            return

        g_cls, g_t = g_cls[evaluated], g_t[evaluated]
        p_cls, p_t = p_cls[evaluated], p_t[evaluated]

        for ti, tau in enumerate(self.thresholds):
            matched = (p_cls == g_cls) & (p_cls >= 0) \
                & (np.abs(p_t - g_t) <= tau)
            # TP
            np.add.at(self.tp[:, ti], g_cls[matched], 1)
            # FP: prediction occupies a class but is not a TP for that ray
            fp_rays = ~matched & (p_cls >= 0) & (p_cls != self.free_index) \
                & (p_cls != self.ignore_index)
            np.add.at(self.fp[:, ti], p_cls[fp_rays], 1)
            # FN: GT surface not matched
            np.add.at(self.fn[:, ti], g_cls[~matched], 1)

    def compute(self):
        keep = [c for c in range(self.num_classes) if c != self.free_index]
        per_tau = {}
        values = []
        for ti, tau in enumerate(self.thresholds):
            tp = self.tp[:, ti].astype(np.float64)
            denom = tp + self.fp[:, ti] + self.fn[:, ti]
            with np.errstate(divide='ignore', invalid='ignore'):
                iou = np.where(denom > 0, tp / denom, np.nan)
            cls_vals = iou[keep]
            mean = float(np.nanmean(cls_vals)) * 100.0 \
                if np.isfinite(cls_vals).any() else float('nan')
            per_tau[tau] = {'RayIoU': mean,
                            'per_class': {c: (None if not np.isfinite(iou[c])
                                              else float(iou[c]) * 100.0)
                                          for c in keep}}
            if np.isfinite(mean):
                values.append(mean)
        overall = float(np.mean(values)) if values else float('nan')
        return {'RayIoU': overall, 'per_tau': per_tau,
                'rays': int(self.rays_evaluated)}


if __name__ == '__main__':
    # Self-checks on a synthetic grid: a wall at x = 8 m.
    pc = (-40, -40, -1, 40, 40, 5.4)
    vs = 0.4
    shape = (200, 200, 16)

    def wall(dx_metres=0.0, cls=4):
        grid = np.full(shape, FREE_CLASS, np.int8)
        xi = int((8.0 + dx_metres - pc[0]) / vs)
        grid[xi:xi + 1, :, 1:9] = cls
        return grid

    gt = wall()

    m = Metric_RayIoU(pc_range=pc, voxel_size=vs, num_rays=2048)
    m.add_batch(wall(), gt)
    r = m.compute()
    print('identical  -> RayIoU = %.2f  rays=%d' % (r['RayIoU'], r['rays']))

    m = Metric_RayIoU(pc_range=pc, voxel_size=vs, num_rays=2048)
    m.add_batch(wall(0.8), gt)          # 0.8 m shift
    r = m.compute()
    print('shift 0.8m -> RayIoU = %.2f  (@1m=%.1f @2m=%.1f @4m=%.1f)'
          % (r['RayIoU'], r['per_tau'][1.0]['RayIoU'],
             r['per_tau'][2.0]['RayIoU'], r['per_tau'][4.0]['RayIoU']))

    m = Metric_RayIoU(pc_range=pc, voxel_size=vs, num_rays=2048)
    m.add_batch(wall(6.0), gt)          # 6 m shift -> outside all thresholds
    r = m.compute()
    print('shift 6.0m -> RayIoU = %.2f' % r['RayIoU'])

    mi = Metric_mIoU(pc_range=pc, voxel_size=vs)
    mi.add_batch(wall(), gt)
    print('mIoU identical -> %.2f' % mi.compute()['mIoU'])
