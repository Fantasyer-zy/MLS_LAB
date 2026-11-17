import numpy as np


def get_rgb(image, x, y):
    """用双线性插值取得原图 (x, y) 处的浮点 RGB，返回形状为 (3,)。

    image 的形状为 (height, width, 3)。整数坐标对应像素中心，
    x 是列号，y 是行号。越界坐标夹到最近的图像边缘。
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError('image must have nonempty shape (height, width, 3).')
    x, y = float(x), float(y)
    if not (np.isfinite(x) and np.isfinite(y)):
        raise ValueError('x and y must be finite.')
    return _sample_pixels(image, x, y)


def _sample_pixels(image, x, y):
    """按相同的权重对各通道取样，支持单点和批量坐标。"""
    height, width = image.shape[:2]
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)

    # 坐标已非负，取整得到左上像素，右下索引在边缘时复用边缘像素。
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = (x - x0)[..., None], (y - y0)[..., None]

    # image 按 [行, 列] 索引，将四个相邻像素转成浮点数。
    top_left = image[y0, x0].astype(np.float64, copy=False)
    top_right = image[y0, x1].astype(np.float64, copy=False)
    bottom_left = image[y1, x0].astype(np.float64, copy=False)
    bottom_right = image[y1, x1].astype(np.float64, copy=False)

    # 先按 dx 在上下两行分别插值，再按 dy 在两行结果之间插值。
    top = (1 - dx) * top_left + dx * top_right
    bottom = (1 - dx) * bottom_left + dx * bottom_right
    return (1 - dy) * top + dy * bottom
