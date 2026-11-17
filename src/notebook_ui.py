import operator
from pathlib import Path

import ipywidgets as widgets
import numpy as np
from ipympl.backend_nbagg import Canvas, FigureManager
from matplotlib.backend_bases import MouseButton
from matplotlib.figure import Figure
from PIL import Image

from .project_io import MLSProject, read_project, write_png, write_project
from .warp import _MLSGridCache, _deform_grid, _image_grid, _render_grid, warp_image


def _preview_image(image, size):
    if image.shape[:2][::-1] == size:
        return image
    preview = Image.fromarray(image).resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0)
    return np.asarray(preview)


def _frame_points(grid):
    return np.concatenate((grid[0], grid[-1], grid[1:-1, 0], grid[1:-1, -1]))


def _make_canvas(image):
    height, width = image.shape[:2]
    figure = Figure(figsize=(width / 100, height / 100), dpi=100)
    canvas = Canvas(figure)
    FigureManager(canvas, 0)
    canvas.header_visible = False
    canvas.footer_visible = False
    canvas.toolbar_visible = False
    canvas.resizable = False
    axes = figure.add_axes([0, 0, 1, 1])
    artist = axes.imshow(image, interpolation='nearest')
    axes.set_axis_off()
    axes.set_autoscale_on(False)
    markers = axes.scatter([], [], s=52, linewidths=1.5, zorder=3)
    return canvas, axes, artist, markers


class MLSNotebook:
    """Notebook 中的 MLS 交互预览。控制点与步长以预览像素为单位。"""

    def __init__(self, image, points, *, alpha=1, grid_step=12, preview_size=None):
        self.original_image = np.asarray(image)
        original = self.original_image
        if original.ndim != 3 or original.shape[2] not in (3, 4) or min(original.shape[:2]) < 3:
            raise ValueError('Expected an RGB or RGBA image with height and width of at least 3.')
        size = original.shape[:2][::-1] if preview_size is None else tuple(preview_size)
        if len(size) != 2 or min(size) < 3:
            raise ValueError('Preview width and height must be at least 3.')
        self.image = _preview_image(original, size)
        height, width = self.image.shape[:2]
        self._last_pixel = np.array([width - 1, height - 1])
        self._initial_points = np.array(points, dtype=float, copy=True)
        points = self._initial_points
        if (
            points.ndim != 2 or points.shape[1] != 2 or len(points) == 0
            or not np.all((points > 0) & (points < self._last_pixel))
        ):
            raise ValueError('Expected at least one (x, y) control point inside the image.')
        self.alpha = float(alpha)
        self.grid_step = operator.index(grid_step)
        if not np.isfinite(self.alpha) or self.alpha <= 0 or self.grid_step <= 0:
            raise ValueError('alpha and grid_step must be positive.')
        self._grid = _image_grid(height, width, self.grid_step)
        self._frame = _frame_points(self._grid)
        self._mls_cache = _MLSGridCache()

        self.source_points = points.copy()
        self.target_points = points.copy()
        self.locked = np.zeros(len(points), dtype=bool)
        self.result = self.image
        self._selected = None
        self._drag_position = None
        self._drag_start = None
        self._mode = 'rigid'

        self._left, self._left_axes, self._source_artist, self._left_markers = _make_canvas(self.image)
        self._right, self._right_axes, self._result_artist, self._right_markers = _make_canvas(self.image)
        self.method = widgets.Dropdown(
            options=[('仿射', 'affine'), ('相似', 'similarity'), ('刚性', 'rigid')],
            value=self._mode, description='变形方法', layout=widgets.Layout(width='200px'),
        )
        self.lock_button = widgets.Button(description='锁定选中点', disabled=True)
        self.reset_button = widgets.Button(description='重置')
        self.project_path = widgets.Text(value='mls_project.mls.npz', description='项目路径')
        self.png_path = widgets.Text(value='mls_result.png', description='PNG 路径')
        self.save_project_button = widgets.Button(description='保存项目')
        self.load_project_button = widgets.Button(description='载入项目')
        self.export_png_button = widgets.Button(description='导出 PNG')
        self.status = widgets.Label(value='点左图添加控制点，拖动右图红点，松手后更新结果。')

        left_panel = widgets.VBox([widgets.HTML('<b>原图</b>'), self._left])
        right_panel = widgets.VBox([widgets.HTML('<b>变形结果</b>'), self._right])
        left_panel.layout.margin = '0 12px 8px 0'
        self.widget = widgets.VBox([
            widgets.HBox([self.method, self.lock_button, self.reset_button],
                         layout=widgets.Layout(flex_flow='row wrap')),
            widgets.HBox([left_panel, right_panel], layout=widgets.Layout(flex_flow='row wrap')),
            widgets.HBox([self.project_path, self.save_project_button, self.load_project_button],
                         layout=widgets.Layout(flex_flow='row wrap')),
            widgets.HBox([self.png_path, self.export_png_button], layout=widgets.Layout(flex_flow='row wrap')),
            self.status,
        ])
        self._left.mpl_connect('button_press_event', self._click_source)
        self._right.mpl_connect('button_press_event', self._start_drag)
        self._right.mpl_connect('motion_notify_event', self._move_drag)
        self._right.mpl_connect('button_release_event', self._release_drag)
        self._right.mpl_connect('figure_leave_event', self._cancel_drag)
        self.method.observe(self._change_method, names='value')
        self.lock_button.on_click(self._toggle_lock)
        self.reset_button.on_click(self._reset)
        self.save_project_button.on_click(
            lambda _: self._file_action('保存项目', self.project_path, self.save_project)
        )
        self.load_project_button.on_click(
            lambda _: self._file_action('载入项目', self.project_path, self.load_project)
        )
        self.export_png_button.on_click(
            lambda _: self._file_action('导出 PNG', self.png_path, self.export_png)
        )
        self._draw_points()
        self._left.draw()
        self._right.draw()

    def _file_action(self, label, field, action):
        filename = field.value.strip()
        if not filename:
            self.status.value = '请输入文件路径。'
            return
        self.status.value = f'正在{label}…'
        try:
            action(filename)
        except (OSError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            self.status.value = f'{label}失败。{error}'
        else:
            self.status.value = f'{label}完成。{filename}'

    def save_project(self, path):
        """保存当前已提交的编辑状态与原分辨率图像。"""
        project = MLSProject(
            image=self.original_image, preview_size=self.image.shape[:2][::-1],
            p=self.source_points, q=self.target_points, locked=self.locked,
            method=self._mode, alpha=self.alpha, grid_step=self.grid_step,
            initial_p=self._initial_points,
        )
        write_project(Path(path).expanduser(), project)

    def load_project(self, path):
        """完整读入并验证预览后，再替换当前画布及编辑状态。"""
        project = read_project(Path(path).expanduser())
        image = _preview_image(project.image, project.preview_size)
        height, width = image.shape[:2]
        grid = _image_grid(height, width, project.grid_step)
        frame = _frame_points(grid)
        result = image
        if not np.array_equal(project.p, project.q):
            result = warp_image(
                image, np.concatenate((frame, project.p)), np.concatenate((frame, project.q)),
                transform_type=project.method, alpha=project.alpha, grid_step=project.grid_step,
                _mls_cache=self._mls_cache,
            )

        resized = image.shape[:2] != self.image.shape[:2]
        self.original_image, self.image, self.result = project.image, image, result
        self._last_pixel = np.array([width - 1, height - 1])
        self._grid, self._frame = grid, frame
        self.source_points, self.target_points = project.p, project.q
        self.locked, self._initial_points = project.locked, project.initial_p
        self.alpha, self.grid_step = project.alpha, project.grid_step
        self._selected = self._drag_position = self._drag_start = None
        self._mode = project.method
        self.method.value = project.method
        self._source_artist.set_data(image)
        self._result_artist.set_data(result)
        if resized:
            extent = (-0.5, width - 0.5, height - 0.5, -0.5)
            for canvas, axes, artist in (
                (self._left, self._left_axes, self._source_artist),
                (self._right, self._right_axes, self._result_artist),
            ):
                artist.set_extent(extent)
                axes.set_xlim(extent[:2])
                axes.set_ylim(extent[2:])
                canvas.figure.set_size_inches(width / 100, height / 100)
        self._draw_points()

    def export_png(self, path):
        """把已提交的变形按原图分辨率导出，不含画布标记。"""
        path = Path(path).expanduser()
        if path.exists():
            raise FileExistsError(f'PNG 文件已存在，请另选路径。{path}')

        original = self.original_image
        if np.array_equal(self.source_points, self.target_points):
            result = original
        elif original.shape[:2] == self.image.shape[:2]:
            result = self.result
        else:
            warped_grid = _deform_grid(
                self._grid, np.concatenate((self._frame, self.source_points)),
                np.concatenate((self._frame, self.target_points)), self._mode, self.alpha,
                cache=self._mls_cache,
            )
            # 复用预览的四边形映射，只把采样网格放大到原图坐标。
            scale = (np.array(original.shape[:2][::-1]) - 1) / self._last_pixel
            result = _render_grid(original, self._grid * scale, warped_grid * scale)
        write_png(path, result)

    def _draw_points(self, *, right_only=False):
        shown_targets = self.target_points.copy()
        if self._drag_position is not None:
            shown_targets[self._selected] = self._drag_position
        sides = [
            (self._left, self._left_markers, self.source_points, '#2563eb'),
            (self._right, self._right_markers, shown_targets, '#e11d48'),
        ]
        edges = ['#172033' if i == self._selected else '#ffffff' for i in range(len(self.locked))]
        for canvas, markers, points, color in sides[-1:] if right_only else sides:
            markers.set_offsets(points)
            markers.set_facecolors(['#6b7280' if locked else color for locked in self.locked])
            markers.set_edgecolors(edges)
            canvas.draw_idle()

        selected = self._selected
        self.lock_button.disabled = selected is None
        locked = selected is not None and self.locked[selected]
        self.lock_button.description = '解锁选中点' if locked else '锁定选中点'

    @staticmethod
    def _near_point(event, axes, points):
        # 用屏幕像素判断命中，让标记在不同显示缩放下保持可选。
        distances = np.linalg.norm(axes.transData.transform(points) - [event.x, event.y], axis=1)
        nearest = int(distances.argmin())
        return nearest if distances[nearest] <= 9 * axes.figure.canvas.device_pixel_ratio else None

    def _calculate(self, points, targets, mode):
        self.status.value = '正在计算变形…'
        try:
            result = warp_image(
                self.image, np.concatenate((self._frame, points)),
                np.concatenate((self._frame, targets)),
                transform_type=mode, alpha=self.alpha, grid_step=self.grid_step,
                _mls_cache=self._mls_cache,
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            self.status.value = f'变形失败，已保留上一次结果。{error}'
            return False
        self.result = result
        self._result_artist.set_data(result)
        self.status.value = '变形完成。'
        return True

    def _click_source(self, event):
        if event.inaxes is not self._left_axes or event.button != MouseButton.LEFT:
            return
        self._cancel_drag()
        self._selected = self._near_point(event, self._left_axes, self.source_points)
        if self._selected is not None:
            self._draw_points()
            return

        point = np.array([event.xdata, event.ydata])
        if not np.all((point > 0) & (point < self._last_pixel)):
            self.status.value = '请在图像边框内加点。'
        else:
            points = np.vstack((self.source_points, point))
            targets = np.vstack((self.target_points, point))
            if self._calculate(points, targets, self._mode):
                self.source_points, self.target_points = points, targets
                self.locked = np.append(self.locked, False)
                self._selected = len(points) - 1
                self.status.value = f'已添加控制点，当前共 {len(points)} 个。'
        self._draw_points()

    def _start_drag(self, event):
        if event.inaxes is not self._right_axes or event.button != MouseButton.LEFT:
            return
        self._selected = self._near_point(event, self._right_axes, self.target_points)
        self._drag_position = None
        if self._selected is not None and not self.locked[self._selected]:
            self._drag_position = self.target_points[self._selected].copy()
            self._drag_start = np.array([event.xdata, event.ydata])
        self._draw_points()

    def _drag_target(self, event):
        # 先算鼠标位移，原位松手时位移精确为零，并保留抓取时的偏移。
        displacement = np.array([event.xdata, event.ydata]) - self._drag_start
        position = self.target_points[self._selected] + displacement
        return np.clip(position, 0, self._last_pixel)

    def _move_drag(self, event):
        if self._drag_position is not None and event.inaxes is self._right_axes:
            self._drag_position = self._drag_target(event)
            self._draw_points(right_only=True)

    def _release_drag(self, event):
        if self._drag_position is None or event.button != MouseButton.LEFT:
            return
        previous = self._drag_position
        self._drag_position = None
        if event.inaxes is self._right_axes:
            position = self._drag_target(event)
            # 原位松手只选点，亚像素位移也应提交。
            if not np.array_equal(position, self.target_points[self._selected]):
                targets = self.target_points.copy()
                targets[self._selected] = position
                if self._calculate(self.source_points, targets, self._mode):
                    self.target_points = targets
        elif not np.array_equal(previous, self.target_points[self._selected]):
            self.status.value = '已取消画布外的拖动。'
        self._draw_points(right_only=True)

    def _cancel_drag(self, event=None):
        if self._drag_position is not None:
            self._drag_position = None
            self._draw_points(right_only=True)

    def _toggle_lock(self, button):
        if self._selected is None:
            return
        self._cancel_drag()
        self.locked[self._selected] = not self.locked[self._selected]
        self.status.value = '选中点已锁定。' if self.locked[self._selected] else '选中点已解锁。'
        self._draw_points()

    def _change_method(self, change):
        mode = change['new']
        if mode == self._mode:
            return
        self._cancel_drag()
        if self._calculate(self.source_points, self.target_points, mode):
            self._mode = mode
            self._right.draw_idle()
        else:
            self.method.value = self._mode

    def _reset(self, button):
        self.source_points = self._initial_points.copy()
        self.target_points = self._initial_points.copy()
        self.locked = np.zeros(len(self._initial_points), dtype=bool)
        self._selected = self._drag_position = None
        self.result = self.image
        self._result_artist.set_data(self.result)
        self.status.value = '已恢复原图和初始控制点。'
        self._draw_points()
