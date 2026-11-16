import operator

import numpy as np

from .mls import MLS, MLS_RIG, MLS_SIMI
from .sampling import get_rgb


_TRANSFORMS = {'affine': MLS, 'similarity': MLS_SIMI, 'rigid': MLS_RIG}
_EDGE_TOLERANCE = 1e-8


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
    for _ in range(20):
        s = coordinates[..., 0, None]
        t = coordinates[..., 1, None]
        # 双线性映射 G(s, t) = a + s*e + t*f + s*t*h。
        error = pixels - (a + s * e + t * f + s * t * h)
        if np.max(np.abs(error)) < 1e-10:
            return coordinates
        jacobian = np.stack((e + t * h, f + s * h), axis=-1)
        coordinates += np.linalg.solve(jacobian, error[..., None])[..., 0]
    raise ValueError('Inverse bilinear mapping did not converge.')


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _render_grid(image, grid, warped_grid):
    height, width = image.shape[:2]
    output = np.zeros_like(image)
    filled = np.zeros((height, width), dtype=bool)
    integer_rgb = image.dtype.kind in 'ui'
    # 允许整张网格镜像，每个网格单元的绕行方向仍须一致。
    origin = warped_grid[0, 0]
    orientation = np.sign(_cross(warped_grid[0, 1] - origin, warped_grid[1, 0] - origin))

    for row in range(grid.shape[0] - 1):
        for col in range(grid.shape[1] - 1):
            corners = warped_grid[row:row + 2, col:col + 2].reshape(4, 2)
            polygon = corners[[0, 1, 3, 2]]
            edges = np.roll(polygon, -1, axis=0) - polygon
            turns = _cross(edges, np.roll(edges, -1, axis=0))
            if not np.all(orientation * turns > 0):
                raise ValueError(f'Warped grid cell at row {row}, column {col} is folded or degenerate.')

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
            # 相邻网格的共享边只写入一次。
            pixels = positions[np.all(sides >= -_EDGE_TOLERANCE, axis=-1) & ~filled[yy, xx]]
            if len(pixels) == 0:
                continue

            st = inverse_cell_coordinates(corners, pixels)
            start = grid[row, col]
            span = grid[row + 1, col + 1] - start
            source_xy = start + st * span
            colors = np.array([get_rgb(image, x, y) for x, y in source_xy])
            x, y = pixels.T
            output[y, x] = np.rint(colors) if integer_rgb else colors
            filled[y, x] = True

    return output


def _image_grid(height, width, step):
    xs = np.append(np.arange(0, width - 1, step), width - 1)
    ys = np.append(np.arange(0, height - 1, step), height - 1)
    return np.stack(np.meshgrid(xs, ys), axis=-1)


def warp_image(
    image, source_points, target_points, transform_type='affine', alpha=1, grid_step=16
):
    """对 RGB 图像做 MLS 变形，返回相同形状和 dtype 的 NumPy 图像。

    image 为 (H, W, 3) 的 RGB 数组或 RGB Pillow 图像，H、W 至少为 2。
    source_points 和 target_points 均为 (N, 2) 的 (x, y) 像素坐标。
    transform_type 可取 affine、similarity、rigid，alpha 为正权重指数。
    grid_step 是正整数像素步长，最后一格延伸至图像边缘。
    输出沿用输入画布，未覆盖像素填黑。网格翻折或退化时抛出 ValueError。
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
        raise ValueError('Expected an RGB image of shape (H, W, 3), with H and W at least 2.')
    if image.dtype.kind not in 'uif':
        raise ValueError('RGB pixels must use an integer or floating-point dtype.')
    if transform_type not in _TRANSFORMS:
        raise ValueError('transform_type must be affine, similarity, or rigid.')
    step = operator.index(grid_step)
    if step <= 0:
        raise ValueError('grid_step must be a positive integer.')

    height, width = image.shape[:2]
    grid = _image_grid(height, width, step)
    p = np.asarray(source_points, dtype=float)
    q = np.asarray(target_points, dtype=float)
    transform = _TRANSFORMS[transform_type]
    warped_grid = np.array([
        transform(p, q, xy, alpha) for xy in grid.reshape(-1, 2)
    ]).reshape(grid.shape)
    if not np.isfinite(warped_grid).all():
        raise ValueError('MLS produced non-finite grid coordinates.')
    return _render_grid(image, grid, warped_grid)
