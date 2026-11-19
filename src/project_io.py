from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from PIL import Image


@dataclass
class MLSProject:
    """可载入的编辑状态，点坐标和网格步长以预览像素为单位。"""

    image: np.ndarray
    preview_size: tuple
    p: np.ndarray
    q: np.ndarray
    locked: np.ndarray
    method: str
    alpha: float
    grid_step: int
    initial_p: np.ndarray


def read_image(path):
    """读取 RGB 或 RGBA 图像，保留原有的透明度。"""
    with Image.open(path) as source:
        has_alpha = 'A' in source.getbands() or 'transparency' in source.info
        return source.convert('RGBA' if has_alpha else 'RGB')


def _preview_image(image, size):
    if image.shape[:2][::-1] == size:
        return image
    preview = Image.fromarray(image).resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0)
    return np.asarray(preview)


def write_project(path, project):
    path = Path(path)
    if path.suffix.lower() != '.npz':
        raise ValueError('Project file names must end in .npz.')
    stream = NamedTemporaryFile(mode='wb', dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, version=1, **vars(project))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_project(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive['version'].item() != 1:
                raise ValueError('Unsupported MLS project version.')
            project = MLSProject(
                image=archive['image'],
                preview_size=tuple(archive['preview_size'].tolist()),
                p=np.asarray(archive['p'], dtype=float),
                q=np.asarray(archive['q'], dtype=float),
                locked=archive['locked'],
                method=archive['method'].item(),
                alpha=float(archive['alpha'].item()),
                grid_step=archive['grid_step'].item(),
                initial_p=np.asarray(archive['initial_p'], dtype=float),
            )
    except (KeyError, TypeError, EOFError, BadZipFile) as error:
        raise ValueError('The MLS project is missing required fields or is damaged.') from error

    image = project.image
    if (
        image.ndim != 3 or image.shape[2] not in (3, 4)
        or min(image.shape[:2]) < 3 or image.dtype.kind not in 'uif'
    ):
        raise ValueError('The project must contain a valid RGB or RGBA source image.')
    size = project.preview_size
    if len(size) != 2 or any(type(dimension) is not int or dimension < 3 for dimension in size):
        raise ValueError('The project has invalid preview dimensions.')
    if project.method not in ('affine', 'similarity', 'rigid'):
        raise ValueError('The project has an invalid MLS method.')
    if not np.isfinite(project.alpha) or project.alpha <= 0:
        raise ValueError('The project alpha must be finite and positive.')
    if type(project.grid_step) is not int or project.grid_step <= 0:
        raise ValueError('The project grid spacing must be a positive integer.')

    last_pixel = np.array(size) - 1
    for points in (project.p, project.initial_p):
        if (
            points.ndim != 2 or points.shape[1] != 2
            or not np.all((points > 0) & (points < last_pixel))
        ):
            raise ValueError('Source control points must lie inside the preview.')
    if len(project.initial_p) == 0:
        raise ValueError('The project must contain at least one initial control point.')
    if project.q.shape != project.p.shape or not np.all((project.q >= 0) & (project.q <= last_pixel)):
        raise ValueError('The project has invalid target control points.')
    if project.locked.shape != (len(project.p),) or project.locked.dtype != np.bool_:
        raise ValueError('The project must store one boolean lock flag per control point.')
    return project


def write_png(path, image):
    """将 RGB 或 RGBA 数组写入 PNG，保留透明度。"""
    if image.dtype.kind == 'f':
        image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    png = Image.fromarray(image)
    path = Path(path)
    with path.open('xb') as stream:
        try:
            png.save(stream, format='PNG')
            stream.flush()
        except Exception:
            stream.close()
            path.unlink()
            raise
