import operator

import numpy as np

from .mls import MLS, MLS_RIG, MLS_SIMI, _PreparedMLS
from .sampling import _sample_pixels

try:
    from . import _grid_native
except ImportError:
    _grid_native = None


_TRANSFORMS = {'affine': MLS, 'similarity': MLS_SIMI, 'rigid': MLS_RIG}
_EDGE_TOLERANCE = 1e-8
_INVERSE_TOLERANCE = 1e-10
_INVERSE_STEPS = 20
# 密集网格沿用逐点路径，避免为每个顶点与控制点的组合持有系数。
_MAX_MLS_CACHE_PAIRS = 500_000


class _MLSGridCache:
    """只保留当前源侧配置，目标控制点变化时复用系数。"""

    def __init__(self):
        self._prepared = None

    def deform(self, grid, p, q, method, alpha):
        prepared = self._prepared
        if prepared is None or not prepared.matches(grid, p, alpha):
            prepared = _PreparedMLS(grid, p, alpha)
        warped_grid = prepared.deform(q, method)
        if not np.isfinite(warped_grid).all():
            raise ValueError('MLS produced non-finite grid coordinates.')
        self._prepared = prepared
        return warped_grid


def inverse_cell_coordinates(corners, output_pixels):
    """用牛顿法反求双线性四边形内一个或多个像素的 (s, t)。

    四个角按左上、右上、左下、右下的原网格顺序排列。
    output_pixels 的形状为 (2,) 或 (..., 2)，最后一维为 (x, y)。
    """
    corners = np.asarray(corners, dtype=float)
    pixels = np.asarray(output_pixels, dtype=float)
    if corners.shape != (4, 2) or pixels.shape[-1:] != (2,):
        raise ValueError('Expected four corners and pixel coordinates of shape (..., 2).')
    if pixels.size == 0:
        return pixels.copy()

    a, b, c, d = corners
    e, f, h = b - a, c - a, a - b - c + d
    coordinates = np.full_like(pixels, 0.5)
    for _ in range(_INVERSE_STEPS):
        s = coordinates[..., 0, None]
        t = coordinates[..., 1, None]
        # 双线性映射 G(s, t) = a + s*e + t*f + s*t*h。
        error = pixels - (a + s * e + t * f + s * t * h)
        if np.max(np.abs(error)) < _INVERSE_TOLERANCE:
            return coordinates
        jacobian = np.stack((e + t * h, f + s * h), axis=-1)
        coordinates += np.linalg.solve(jacobian, error[..., None])[..., 0]
    raise ValueError('Inverse bilinear mapping did not converge.')


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _render_grid(image, grid, warped_grid, *, output_shape=None, background=0):
    """源网格使用输入像素坐标，目标网格使用输出像素坐标。"""
    shape = image.shape[:2] if output_shape is None else tuple(map(operator.index, output_shape))
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError('output_shape must contain positive (height, width) dimensions.')
    if (
        _grid_native is not None and image.dtype == np.uint8
        and (shape == image.shape[:2] or getattr(_grid_native, 'supports_output_shape', False))
    ):
        output = np.full((*shape, image.shape[2]), background, dtype=image.dtype)
        rendered = _grid_native.render(
            np.ascontiguousarray(image),
            np.require(grid, dtype=np.float64, requirements=("C", "A")),
            np.require(warped_grid, dtype=np.float64, requirements=("C", "A")),
            output,
            _EDGE_TOLERANCE,
            _INVERSE_TOLERANCE,
            _INVERSE_STEPS,
        )
        if rendered:
            return output
    return _render_grid_numpy(image, grid, warped_grid, output_shape=shape, background=background)


def _render_grid_numpy(image, grid, warped_grid, *, output_shape=None, background=0):
    height, width = image.shape[:2] if output_shape is None else output_shape
    output = np.full((height, width, image.shape[2]), background, dtype=image.dtype)
    filled = np.zeros((height, width), dtype=bool)
    integer_pixels = image.dtype.kind in 'ui'
    has_alpha = image.shape[2] == 4
    sampling_image = image
    if has_alpha:
        # 预乘 alpha 后取样，透明像素里隐藏的颜色不会混进可见边缘。
        sampling_image = image.astype(np.float64)
        sampling_image[..., :3] *= sampling_image[..., 3:4]

    for row in range(grid.shape[0] - 1):
        for col in range(grid.shape[1] - 1):
            corners = warped_grid[row:row + 2, col:col + 2].reshape(4, 2)
            polygon = corners[[0, 1, 3, 2]]
            edges = np.roll(polygon, -1, axis=0) - polygon
            turns = _cross(edges, np.roll(edges, -1, axis=0))
            # 角点叉积反映雅可比的符号。凸四边形整体反向时仍可反解，
            # 符号混杂或为零的格子则无法在整个单元内安全反解。
            orientation = np.sign(turns[0])
            if not np.all(orientation * turns > 0):
                continue

            # 只枚举画布内、四边形包围盒中的像素中心。
            low = np.maximum(np.ceil(corners.min(axis=0) - _EDGE_TOLERANCE), 0)
            high = np.minimum(np.floor(corners.max(axis=0) + _EDGE_TOLERANCE), [width - 1, height - 1])
            if np.any(low > high):
                continue
            left, top = low.astype(int)
            right, bottom = high.astype(int)
            xx, yy = np.meshgrid(np.arange(left, right + 1), np.arange(top, bottom + 1))
            positions = np.stack((xx, yy), axis=-1)
            sides = orientation * _cross(edges, positions[..., None, :] - polygon)
            # 共享边或重叠区域沿用第一个覆盖该像素的网格。
            pixels = positions[np.all(sides >= -_EDGE_TOLERANCE, axis=-1) & ~filled[yy, xx]]
            if len(pixels) == 0:
                continue

            try:
                st = inverse_cell_coordinates(corners, pixels)
            except (ValueError, np.linalg.LinAlgError):
                continue
            # 牛顿迭代可能收敛到单元外的根。边界上允许少量浮点误差。
            if not np.all((st >= -_EDGE_TOLERANCE) & (st <= 1 + _EDGE_TOLERANCE)):
                continue
            start = grid[row, col]
            span = grid[row + 1, col + 1] - start
            source_xy = start + np.clip(st, 0, 1) * span
            colors = _sample_pixels(sampling_image, source_xy[:, 0], source_xy[:, 1])
            if has_alpha:
                rgb, alpha = colors[:, :3], colors[:, 3:4]
                np.divide(rgb, alpha, out=rgb, where=alpha > 0)
            x, y = pixels.T
            output[y, x] = np.rint(colors) if integer_pixels else colors
            filled[y, x] = True

    return output


def _image_grid(height, width, step):
    xs = np.append(np.arange(0, width - 1, step), width - 1)
    ys = np.append(np.arange(0, height - 1, step), height - 1)
    return np.stack(np.meshgrid(xs, ys), axis=-1)


def _frame_points(grid):
    return np.concatenate((grid[0], grid[-1], grid[1:-1, 0], grid[1:-1, -1]))


def _deform_grid(grid, source_points, target_points, transform_type, alpha, *, cache=None):
    if transform_type not in _TRANSFORMS:
        raise ValueError('transform_type must be affine, similarity, or rigid.')
    p = np.asarray(source_points, dtype=float)
    q = np.asarray(target_points, dtype=float)
    if cache is not None and (grid.size // 2) * (p.size // 2) <= _MAX_MLS_CACHE_PAIRS:
        return cache.deform(grid, p, q, transform_type, float(alpha))
    transform = _TRANSFORMS[transform_type]
    warped_grid = np.array([
        transform(p, q, xy, alpha) for xy in grid.reshape(-1, 2)
    ]).reshape(grid.shape)
    if not np.isfinite(warped_grid).all():
        raise ValueError('MLS produced non-finite grid coordinates.')
    return warped_grid


def warp_image(
    image, source_points, target_points, transform_type='affine', alpha=1, grid_step=16, *,
    _mls_cache=None,
):
    """对 RGB 或 RGBA 图像做 MLS 变形，返回相同形状和 dtype 的 NumPy 图像。

    image 为 (H, W, 3) 或 (H, W, 4) 的数组或 Pillow 图像，H、W 至少为 2。
    source_points 和 target_points 均为 (N, 2) 的 (x, y) 像素坐标。
    transform_type 可取 affine、similarity、rigid，alpha 为正权重指数。
    grid_step 是正整数像素步长，最后一格延伸至图像边缘。
    输出沿用输入画布。正向和反向的凸格子均可取样，无法反解的格子跳过。
    重叠像素采用按行扫描时第一个成功取色的格子。
    RGB 的未覆盖像素填黑，RGBA 的未覆盖像素全透明。
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) < 2:
        raise ValueError('Expected an RGB or RGBA image with height and width of at least 2.')
    if image.dtype.kind not in 'uif':
        raise ValueError('Image pixels must use an integer or floating-point dtype.')
    step = operator.index(grid_step)
    if step <= 0:
        raise ValueError('grid_step must be a positive integer.')

    height, width = image.shape[:2]
    grid = _image_grid(height, width, step)
    warped_grid = _deform_grid(
        grid, source_points, target_points, transform_type, alpha, cache=_mls_cache,
    )
    return _render_grid(image, grid, warped_grid)
