"""Qt MLS 图像变形编辑器。"""

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, QPointF, QRectF, QThread, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from .mls import _PreparedRigidDrag
from .project_io import MLSProject, read_image, read_project, write_png, write_project
from .warp import _MLSGridCache, _deform_grid, _image_grid, _render_grid

try:
    from .qt_gl import _GLPreview
except ImportError:
    _GLPreview = None


_DEFAULT_IMAGE = Path(__file__).resolve().parents[1] / 'image' / 'test.png'
_METHODS = {'affine': 'Affine', 'similarity': 'Similarity', 'rigid': 'Rigid'}
_CPU_PREVIEW_LIMITS = ((200, 250), (320, 400))


def _to_qimage(image):
    pixels = np.ascontiguousarray(image)
    height, width, channels = pixels.shape
    layout = QImage.Format_RGBA8888 if channels == 4 else QImage.Format_RGB888
    return QImage(pixels.data, width, height, pixels.strides[0], layout).copy()


class _ImageCanvas(QWidget):
    control_added = pyqtSignal(QPointF)
    control_selected = pyqtSignal(object)
    lock_toggled = pyqtSignal(int)
    drag_started = pyqtSignal(int)
    point_moved = pyqtSignal(QPointF)
    point_released = pyqtSignal(QPointF)

    def __init__(self, *, draggable=False):
        super().__init__()
        self._draggable = draggable
        self._drag_origin = None
        self._dragging = False
        self._selected_control = None
        self._show_grid = True
        self.setMinimumSize(185, 235)
        self.setMouseTracking(draggable)
        if not draggable:
            self.setCursor(Qt.CrossCursor)
        checker = QPixmap(24, 24)
        checker.fill(QColor('#f5f6f7'))
        painter = QPainter(checker)
        gray = QColor('#e0e4e8')
        painter.fillRect(0, 0, 12, 12, gray)
        painter.fillRect(12, 12, 12, 12, gray)
        painter.end()
        self._transparent_background = QBrush(checker)

    def set_document(self, image, grid, coordinate_size, corners, points, locked):
        self._width, self._height = coordinate_size
        self.cancel_drag()
        self._corners = corners
        self.set_controls(points, locked)
        self.set_frame(image, grid)

    def cancel_drag(self):
        self._drag_origin = None
        self._dragging = False
        if self._draggable:
            self.unsetCursor()

    def set_controls(self, points, locked):
        self._points = points
        self._locked = locked

    def selected_point(self):
        if self._selected_control is not None:
            return self._points[self._selected_control]

    def _control_groups(self):
        fixed = np.vstack((self._corners, self._points[self._locked]))
        return fixed, self._points[~self._locked]

    def set_grid_visible(self, visible):
        self._show_grid = visible
        self.update()

    def set_frame(self, image, grid):
        self._image = image
        self.draw_grid(grid)

    def draw_grid(self, grid):
        """将按行列相连的网格顶点保存为绘制路径。"""
        path = QPainterPath()
        for lines in (grid, grid.swapaxes(0, 1)):
            for line in lines:
                path.moveTo(*line[0])
                for vertex in line[1:]:
                    path.lineTo(*vertex)
        self._grid_path = path
        self.update()

    def _image_rect(self):
        scale = min(self.width() / self._width, self.height() / self._height)
        width, height = scale * self._width, scale * self._height
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def _canvas_point(self, point):
        rect = self._image_rect()
        scale = rect.width() / self._width
        return QPointF(
            rect.left() + (point.x() + 0.5) * scale,
            rect.top() + (point.y() + 0.5) * scale,
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#f4f5f6'))
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self._image_rect()
        painter.save()
        painter.setClipRect(rect)
        if self._image.hasAlphaChannel():
            painter.fillRect(rect, self._transparent_background)
        scale = rect.width() / self._width
        center_x, center_y = rect.left() + 0.5 * scale, rect.top() + 0.5 * scale
        # 不同分辨率首尾像素的中心投到同一对网格边界。
        pixel_width = (self._width - 1) * scale / (self._image.width() - 1)
        pixel_height = (self._height - 1) * scale / (self._image.height() - 1)
        painter.drawImage(QRectF(
            center_x - 0.5 * pixel_width, center_y - 0.5 * pixel_height,
            self._image.width() * pixel_width, self._image.height() * pixel_height,
        ), self._image)
        if self._show_grid:
            painter.translate(center_x, center_y)
            painter.scale(scale, scale)
            pen = QPen(QColor(8, 126, 140, 148))
            pen.setCosmetic(True)
            pen.setWidthF(0.8)
            painter.setPen(pen)
            painter.drawPath(self._grid_path)
        painter.restore()
        painter.setClipRect(rect)
        if self._draggable:
            fixed, movable = self._control_groups()
            painter.setPen(QPen(Qt.white, 2))
            painter.setBrush(QColor('#168047'))
            for point in fixed:
                center = self._canvas_point(QPointF(*point))
                painter.drawRect(QRectF(center.x() - 6, center.y() - 6, 12, 12))
            painter.setBrush(QColor('#e92f38'))
            for point in movable:
                painter.drawEllipse(self._canvas_point(QPointF(*point)), 6, 6)
        else:
            painter.setPen(QPen(QColor('#1462c9'), 2))
            painter.setBrush(Qt.NoBrush)
            for point in (*self._corners, *self._points):
                painter.drawEllipse(self._canvas_point(QPointF(*point)), 6, 6)
        selected = self.selected_point()
        if selected is not None:
            center = self._canvas_point(QPointF(*selected))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor('#4c3213'), 4))
            painter.drawEllipse(center, 10, 10)
            painter.setPen(QPen(QColor('#fab423'), 2))
            painter.drawEllipse(center, 10, 10)

    def _hit_control(self, pos):
        nearest = min(
            (((pos - self._canvas_point(QPointF(*point))).manhattanLength(), locked, -index)
             for index, (point, locked) in enumerate(zip(self._points, self._locked))),
            default=None,
        )
        return -nearest[2] if nearest is not None and nearest[0] <= 13 else None

    def mousePressEvent(self, event):
        if self._draggable and self._drag_origin is None and event.button() == Qt.LeftButton:
            index = self._hit_control(event.localPos())
            self.control_selected.emit(index)
            if index is not None and not self._locked[index]:
                scale = self._image_rect().width() / self._width
                self._drag_origin = (index, event.localPos(), QPointF(*self._points[index]), scale)
            event.accept()
        elif self._draggable and self._drag_origin is None and event.button() == Qt.RightButton:
            index = self._hit_control(event.localPos())
            if index is not None:
                self.lock_toggled.emit(index)
                event.accept()
            else:
                super().mousePressEvent(event)
        elif not self._draggable and event.button() == Qt.LeftButton:
            pos = event.localPos()
            rect = self._image_rect()
            if rect.contains(pos):
                scale = rect.width() / self._width
                self.control_added.emit(QPointF(
                    (pos.x() - rect.left()) / scale - 0.5,
                    (pos.y() - rect.top()) / scale - 0.5,
                ))
            event.accept()
        else:
            super().mousePressEvent(event)

    def _drag_position(self, pos):
        _, start, anchor, scale = self._drag_origin
        target = anchor + (pos - start) / scale
        return QPointF(
            min(max(target.x(), 0), self._width - 1),
            min(max(target.y(), 0), self._height - 1),
        )

    def _begin_drag(self, pos):
        index, start, _, _ = self._drag_origin
        if not self._dragging and pos != start:
            self._dragging = True
            self.setCursor(Qt.ClosedHandCursor)
            self.drag_started.emit(index)
        return self._dragging

    def mouseMoveEvent(self, event):
        if self._drag_origin is not None:
            if self._begin_drag(event.localPos()):
                self.point_moved.emit(self._drag_position(event.localPos()))
            event.accept()
        elif self._draggable:
            index = self._hit_control(event.localPos())
            movable = index is not None and not self._locked[index]
            self.setCursor(Qt.OpenHandCursor if movable else Qt.ArrowCursor)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_origin is not None and event.button() == Qt.LeftButton:
            dragging = self._begin_drag(event.localPos())
            if dragging:
                point = self._drag_position(event.localPos())
            self.cancel_drag()
            self.setCursor(Qt.OpenHandCursor)
            if dragging:
                self.point_released.emit(point)
            event.accept()
        else:
            super().mouseReleaseEvent(event)


@dataclass(frozen=True, eq=False)
class _RenderConfig:
    image: np.ndarray
    grid: np.ndarray
    source: np.ndarray
    output_size: tuple
    method: str
    alpha: float
    vertices_only: bool = False


class _MLSRenderer(QObject):
    finished = pyqtSignal(int, object, object, object, str)

    def __init__(self):
        super().__init__()
        self._config = None
        self._prepared = None
        self._cache = None

    @pyqtSlot(int, object, object)
    def render(self, revision, targets, config):
        try:
            if config is not self._config:
                previous = self._config
                if (previous is None or previous.grid is not config.grid
                    or previous.source is not config.source or previous.alpha != config.alpha):
                    self._prepared = None
                    self._cache = _MLSGridCache()
                self._config = config
            if config.method == 'rigid' and len(targets) == 1:
                if self._prepared is None:
                    self._prepared = _PreparedRigidDrag(config.grid, config.source, config.alpha)
                warped = self._prepared.deform(targets[0])
            else:
                target = np.vstack((config.source[:4], targets))
                warped = _deform_grid(
                    config.grid, config.source, target, config.method, config.alpha, cache=self._cache,
                )
            result = None
            if not config.vertices_only:
                scale = (np.array(config.output_size) - 1) / config.grid[-1, -1]
                result = _to_qimage(_render_grid(
                    config.image, config.grid, warped * scale, output_shape=config.output_size[::-1],
                    background=255 if config.image.shape[2] == 3 else 0,
                ))
        except (ValueError, np.linalg.LinAlgError, MemoryError) as error:
            self.finished.emit(revision, targets, None, None, str(error) or 'Could not render the image.')
            return
        self.finished.emit(revision, targets, result, warped, '')


class _RenderQueue(QObject):
    """每个分辨率保留一项正在计算和一个最新请求。"""

    requested = pyqtSignal(int, object, object)
    finished = pyqtSignal(int, object, object, object, str, object)

    def __init__(self, parent):
        super().__init__(parent)
        self._pending = None
        self._running = None
        self._stopped = False
        self._thread = QThread(self)
        self._renderer = _MLSRenderer()
        self._renderer.moveToThread(self._thread)
        self._thread.finished.connect(self._renderer.deleteLater)
        self.requested.connect(self._renderer.render)
        self._renderer.finished.connect(self._complete)
        self._thread.start()

    def submit(self, revision, targets, config):
        if self._running is not None:
            running_revision, running_targets, running_config = self._running
            if running_revision == revision and running_config is config and np.array_equal(running_targets, targets):
                self.clear_pending()
                return
        self._pending = (revision, targets, config)
        self._dispatch()

    def clear_pending(self):
        self._pending = None

    def _dispatch(self):
        if self._running is not None or self._stopped or self._pending is None:
            return
        self._running, self._pending = self._pending, None
        self.requested.emit(*self._running)

    @pyqtSlot(int, object, object, object, str)
    def _complete(self, revision, targets, image, grid, reason):
        config = self._running[2]
        self._running = None
        if not self._stopped:
            self.finished.emit(revision, targets, image, grid, reason, config)
            self._dispatch()

    def stop(self):
        self._stopped = True
        self.clear_pending()
        self._thread.quit()
        self._thread.wait()


class MLSQtWindow(QWidget):
    """在原图像素坐标中编辑成对的控制点。"""

    _HINT = 'Ready'

    def __init__(self, image, *, name='Untitled image', gpu_preview=True):
        super().__init__()
        image = self._validate_image(image)
        self.resize(1000, 690)

        self._file_name = QLabel(textFormat=Qt.PlainText)
        self._file_name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._source_detail = QLabel()
        self._result_detail = QLabel()
        self._status = QLabel(self._HINT, textFormat=Qt.PlainText)
        self._status.setWordWrap(True)

        files = QHBoxLayout()
        self._open_button = QPushButton('Open…', shortcut='Ctrl+O')
        self._save_button = QPushButton('Save project…', shortcut='Ctrl+S')
        self._export_button = QPushButton('Export PNG…', shortcut='Ctrl+E')
        self._delete_button = QPushButton('Delete', shortcut='Delete')
        self._delete_button.setToolTip('Delete the selected pair of control points')
        self._reset_button = QPushButton('Reset')
        self._reset_button.setToolTip('Restore the original image and initial control points')
        self._export_button.setToolTip('Export the current result at the original size')
        files.addWidget(self._open_button)
        files.addWidget(self._save_button)
        files.addWidget(self._export_button)
        files.addWidget(self._delete_button)
        files.addWidget(self._reset_button)
        files.addWidget(self._file_name, 1)

        controls = QHBoxLayout()
        controls.addWidget(QLabel('MLS'))
        self._method = QComboBox()
        for method, label in _METHODS.items():
            self._method.addItem(label, method)
        controls.addWidget(self._method)
        controls.addWidget(QLabel('Preview'))
        self._preview_mode = QComboBox()
        self._preview_mode.addItem('GPU', 'gpu')
        for width, height in _CPU_PREVIEW_LIMITS:
            self._preview_mode.addItem(f'CPU {width}×{height}', (width, height))
        controls.addWidget(self._preview_mode)
        self._grid_toggle = QCheckBox('Show grid', checked=True)
        controls.addStretch()
        controls.addWidget(self._grid_toggle)

        self.left = _ImageCanvas()
        self.right = _ImageCanvas(draggable=True)
        self._gpu_preview = None
        gpu_available = _GLPreview is not None and QApplication.platformName() not in ('offscreen', 'minimal')
        self._preview_mode.model().item(0).setEnabled(gpu_available)
        if gpu_available and gpu_preview:
            self._create_gpu_preview()
        else:
            self._preview_mode.setCurrentIndex(1)
        panels = QHBoxLayout()
        panels.setSpacing(12)
        panels.addLayout(self._panel('Original · Click to add a point', self._source_detail, self.left), 1)
        self.right.setToolTip('Click to select, drag red points, or right-click to lock or unlock.')
        panels.addLayout(self._panel('Result · Select or drag a point', self._result_detail, self.right), 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setSpacing(8)
        layout.addLayout(files)
        layout.addLayout(controls)
        layout.addLayout(panels, 1)
        layout.addWidget(self._status)

        self._revision = 0
        self._preview = _RenderQueue(self)
        self._original = _RenderQueue(self)
        self._preview.finished.connect(partial(self._show_frame, full_size=False))
        self._original.finished.connect(partial(self._show_frame, full_size=True))
        self._open_button.clicked.connect(self._choose_open)
        self._save_button.clicked.connect(self._choose_save)
        self._export_button.clicked.connect(self._choose_export)
        self._delete_button.clicked.connect(self._delete_control)
        self._reset_button.clicked.connect(self._reset)
        self._method.currentIndexChanged.connect(self._change_method)
        self._preview_mode.currentIndexChanged.connect(self._change_preview_mode)
        self._grid_toggle.toggled.connect(self.left.set_grid_visible)
        self._grid_toggle.toggled.connect(self.right.set_grid_visible)
        self.left.control_added.connect(self._add_control)
        self.right.control_selected.connect(self._select_control)
        self.right.lock_toggled.connect(self._toggle_lock)
        self.right.drag_started.connect(self._start_drag)
        self.right.point_moved.connect(self._request_preview)
        self.right.point_released.connect(self._finish_drag)
        QApplication.instance().aboutToQuit.connect(self._stop_renderer)
        self._set_document(image, name)

    @staticmethod
    def _panel(title, detail, canvas):
        caption = QHBoxLayout()
        caption.addWidget(QLabel(title), 1)
        caption.addWidget(detail)
        layout = QVBoxLayout()
        layout.setSpacing(4)
        layout.addLayout(caption)
        layout.addWidget(canvas, 1)
        return layout

    @staticmethod
    def _validate_image(image):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
            raise ValueError('Choose an 8-bit RGB or RGBA image.')
        if min(image.shape[:2]) < 3:
            raise ValueError('The image must be at least 3 pixels wide and 3 pixels high.')
        return image

    def _set_document(self, image, name, project=None):
        height, width = image.shape[:2]
        self._document_name = name
        self._image = image
        self._size = (width, height)
        self._corners = np.array([(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)])
        self._fine_step = min(20, max(1, (min(self._size) - 1) // 4))
        self._alpha = 1.0
        self._mode = 'rigid'
        if project is None:
            coarse_step = min(2 * self._fine_step, (min(self._size) - 1) // 2)
            coarse = _image_grid(height, width, coarse_step)
            center = coarse[coarse.shape[0] // 2, coarse.shape[1] // 2]
            self._initial_points = np.array([center], dtype=float)
            self._p = self._initial_points.copy()
            self._q = self._p.copy()
            self._locked = np.zeros(len(self._p), dtype=bool)
        else:
            scale = (np.array(self._size) - 1) / (np.array(project.preview_size) - 1)
            self._p = project.p * scale
            self._q = project.q * scale
            self._locked = project.locked.copy()
            self._initial_points = project.initial_p * scale
            self._fine_step = max(1, round(project.grid_step * min(scale)))
            self._mode, self._alpha = project.method, project.alpha

        self._update_grid()
        picture = _to_qimage(image)
        self.left.set_document(picture, self._fine_grid, self._size, self._corners, self._p, self._locked)
        self.right.set_document(picture, self._fine_grid, self._size, self._corners, self._p, self._locked)
        self._select_control(None)
        if self._gpu_preview is not None:
            self._gpu_preview.hide()
        self.setWindowTitle(f'MLS Desktop — {name}')
        self._file_name.setText(f'{name} · {width} × {height}')
        self._file_name.setToolTip(name)
        self._update_source_detail()
        signals_blocked = self._method.blockSignals(True)
        self._method.setCurrentIndex(self._method.findData(self._mode))
        self._method.blockSignals(signals_blocked)
        self._refresh_result()
        if self.isVisible() and self._gpu_preview is not None:
            QTimer.singleShot(0, self._warm_gpu_preview)

    def showEvent(self, event):
        super().showEvent(event)
        if self._gpu_preview is not None:
            QTimer.singleShot(0, self._warm_gpu_preview)

    def _warm_gpu_preview(self):
        preview = self._gpu_preview
        if (self._preview_mode.currentData() == 'gpu' and preview is not None
                and self.isVisible() and not preview.isVisible()):
            if not preview.warm_up(self._image, self._fine_grid):
                self._disable_gpu_preview(preview.error or 'OpenGL context is unavailable.')

    def _create_gpu_preview(self):
        self._gpu_preview = _GLPreview(self.right)
        self._gpu_preview.failed.connect(self._disable_gpu_preview, Qt.QueuedConnection)
        overlay = QVBoxLayout(self.right)
        overlay.setContentsMargins(0, 0, 0, 0)
        overlay.addWidget(self._gpu_preview)
        self._grid_toggle.toggled.connect(self._gpu_preview.update)

    @staticmethod
    def _grid_with_controls(height, width, step, controls):
        grid = _image_grid(height, width, step)
        # 插入控制点的行列，使原图与两种结果网格都精确经过控制点。
        xs = np.union1d(grid[0, :, 0], controls[:, 0])
        ys = np.union1d(grid[:, 0, 1], controls[:, 1])
        return np.stack(np.meshgrid(xs, ys), axis=-1)

    def _update_grid(self):
        width, height = self._size
        self._source = np.vstack((self._corners, self._p))
        coarse_step = min(2 * self._fine_step, (min(self._size) - 1) // 2)
        self._fine_grid = self._grid_with_controls(height, width, self._fine_step, self._p)
        self._coarse_grid = self._grid_with_controls(height, width, coarse_step, self._p)

    def _update_source_detail(self):
        self._source_detail.setText(f'{len(self._p)} control points · 4 fixed corners')

    def _update_configs(self):
        self._update_preview_config()
        self._original_config = _RenderConfig(
            self._image, self._fine_grid, self._source, self._size, self._mode, self._alpha,
        )

    def _update_preview_config(self):
        mode = self._preview_mode.currentData()
        gpu = mode == 'gpu'
        if gpu:
            grid, size = self._fine_grid, self._size
        else:
            scale = min(1, *(limit / side for limit, side in zip(mode, self._size)))
            grid = self._coarse_grid
            size = tuple(max(3, round(side * scale)) for side in self._size)
        self._preview_config = _RenderConfig(
            self._image, grid, self._source, size, self._mode, self._alpha, vertices_only=gpu,
        )

    @pyqtSlot()
    def _change_preview_mode(self):
        if self._preview_mode.currentData() == 'gpu':
            if not self._preview_mode.model().item(0).isEnabled():
                self._preview_mode.setCurrentIndex(1)
                return
            if self._gpu_preview is None:
                self._create_gpu_preview()
            QTimer.singleShot(0, self._warm_gpu_preview)
        self._preview.clear_pending()
        self._update_preview_config()
        if self._active_control is not None:
            if self._last_preview_targets is not None:
                self._submit_preview(self._last_preview_targets)
        elif not self._full_size_shown or not np.array_equal(self._q, self.right._points):
            self._submit_preview(self._q)

    def _advance_revision(self):
        self._revision += 1
        self._last_preview_targets = None
        self._preview.clear_pending()
        self._original.clear_pending()

    def _refresh_result(self):
        self._advance_revision()
        self._active_control = None
        self.right.cancel_drag()
        self._update_configs()
        self._full_size_shown = False
        if np.array_equal(self._p, self._q):
            self._show_frame(self._revision, self._q, self.left._image, self._fine_grid, '', full_size=True)
        else:
            self._request_final(preview=True)

    @pyqtSlot(QPointF)
    def _add_control(self, point):
        xy = np.rint([point.x(), point.y()])
        if not np.all((xy > 0) & (xy < np.array(self._size) - 1)) or np.any(np.all(self._p == xy, axis=1)):
            return
        self._p = np.vstack((self._p, xy))
        self._q = np.vstack((self._q, xy))
        self._locked = np.append(self._locked, False)
        self.right.set_controls(np.vstack((self.right._points, xy)), self._locked)
        self._redraw_controls()
        self._update_control_grid()

    def _update_control_grid(self):
        self._update_grid()
        self.left.set_controls(self._p, self._locked)
        self.left.draw_grid(self._fine_grid)
        self._update_source_detail()
        self._refresh_result()

    def _redraw_controls(self):
        preview = self._gpu_preview
        if preview is not None and preview.isVisible():
            preview.update()
        else:
            self.right.update()

    @pyqtSlot(object)
    def _select_control(self, index):
        self._selected_control = index
        self.left._selected_control = self.right._selected_control = index
        self._delete_button.setEnabled(index is not None)
        self.left.update()
        self._redraw_controls()

    @pyqtSlot()
    def _delete_control(self):
        index = self._selected_control
        if index is None:
            return
        keep = np.arange(len(self._p)) != index
        self._p, self._q, self._locked = self._p[keep], self._q[keep], self._locked[keep]
        self.right.set_controls(self.right._points[keep], self._locked)
        self._select_control(None)
        self._update_control_grid()

    @pyqtSlot(int)
    def _toggle_lock(self, index):
        self._locked[index] = not self._locked[index]
        self._redraw_controls()

    @pyqtSlot()
    def _reset(self):
        self._p = self._initial_points.copy()
        self._q = self._p.copy()
        self._locked = np.zeros(len(self._p), dtype=bool)
        self._select_control(None)
        self._update_control_grid()

    @pyqtSlot()
    def _change_method(self):
        self._mode = self._method.currentData()
        self._refresh_result()

    def open_path(self, path):
        """打开一张原图或一个已保存的项目。"""
        path = Path(path).expanduser()
        if path.suffix.lower() == '.npz':
            project = read_project(path)
            image = self._validate_image(project.image)
            for points in (project.p, project.initial_p):
                if len(np.unique(points, axis=0)) != len(points):
                    raise ValueError('The project contains source control points at the same position.')
            self._set_document(image, path.name, project)
        else:
            self._set_document(self._validate_image(read_image(path)), path.name)

    def save_project(self, path):
        """保存已松手提交的点位与原图。"""
        project = MLSProject(self._image, self._size, self._p, self._q, self._locked, self._mode,
                             self._alpha, self._fine_step, self._initial_points)
        write_project(Path(path).expanduser(), project)

    def export_png(self, path):
        """另存当前原尺寸结果，保留原图通道数。"""
        if not self._export_button.isEnabled():
            raise ValueError('Wait for the full-size result before exporting.')
        image = self.right._image
        height, width, channels = self._image.shape
        data = image.constBits()
        data.setsize(image.sizeInBytes())
        rows = np.frombuffer(data, dtype=np.uint8).reshape(height, image.bytesPerLine())
        write_png(Path(path).expanduser(), rows[:, :width * channels].reshape(height, width, channels))

    def _choose_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open image or project', '',
            'Images and projects (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.npz);;All files (*)',
        )
        if path:
            self._file_action('Open', self.open_path, path)

    def _choose_save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save MLS project', Path(self._document_name).stem + '.npz', 'MLS projects (*.npz)',
        )
        if path:
            self._file_action('Save', self.save_project, path, suffix='.npz')

    def _choose_export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export PNG', Path(self._document_name).stem + '-deformed.png', 'PNG images (*.png)',
            options=QFileDialog.DontConfirmOverwrite,
        )
        if path:
            self._file_action('Export', self.export_png, path, suffix='.png')

    def _file_action(self, label, action, path, *, suffix=None):
        path = Path(path)
        if suffix and path.suffix.lower() != suffix:
            path = path.with_name(path.name + suffix)
        try:
            action(path)
        except (OSError, TypeError, ValueError) as error:
            self._status.setText(f'{label} failed. {error}')
        else:
            if label != 'Open' or self._full_size_shown:
                self._status.setText(f'{label} complete · {path.name}')

    @pyqtSlot(int)
    def _start_drag(self, index):
        self._advance_revision()
        self._active_control = index
        self._export_button.setEnabled(False)
        self._status.setText(self._HINT)

    @pyqtSlot(QPointF)
    def _request_preview(self, point):
        targets = self._q.copy()
        targets[self._active_control] = (point.x(), point.y())
        self._submit_preview(targets)

    def _submit_preview(self, targets):
        self._last_preview_targets = targets
        self._preview.submit(self._revision, targets, self._preview_config)

    @pyqtSlot(QPointF)
    def _finish_drag(self, point):
        index = self._active_control
        position = (point.x(), point.y())
        if self._last_preview_targets is not None or not np.array_equal(position, self.right._points[index]):
            targets = self._q.copy()
            targets[index] = position
            self._q = targets
        self._active_control = None
        targets_shown = np.array_equal(self._q, self.right._points)
        if targets_shown:
            self._preview.clear_pending()
            if self._full_size_shown:
                self._export_button.setEnabled(True)
                return
        self._request_final(preview=not targets_shown)

    def _request_final(self, *, preview):
        self._export_button.setEnabled(False)
        self._status.setText('Rendering full-size image…')
        if preview:
            self._submit_preview(self._q)
        self._original.submit(self._revision, self._q, self._original_config)

    @pyqtSlot(str)
    def _disable_gpu_preview(self, reason):
        preview = self._gpu_preview
        if preview is None:
            return
        preview.hide()
        preview.release_resources()
        preview.deleteLater()
        self._gpu_preview = None
        self._preview_mode.model().item(0).setEnabled(False)
        if self._preview_mode.currentData() == 'gpu':
            self._preview_mode.setCurrentIndex(1)
        if reason:
            self._result_detail.setToolTip(f'CPU preview · {reason}')

    def _show_frame(self, revision, targets, image, grid, reason, config=None, *, full_size):
        if revision != self._revision or (not full_size and config is not self._preview_config):
            return
        dragging = self._active_control is not None
        if dragging:
            if full_size:
                return
        else:
            if not np.array_equal(targets, self._q):
                return
            if not full_size and self._full_size_shown and np.array_equal(targets, self.right._points):
                return
        if reason:
            if full_size:
                self._status.setText(f'Full-size rendering failed. {reason}')
            elif dragging:
                self._status.setText(f'Preview failed. {reason}')
            return
        if image is None:
            preview = self._gpu_preview
            if preview is None:
                return
            prior_targets = self.right._points
            self.right.set_controls(targets, self._locked)
            if not preview.set_frame(config.image, config.grid, grid):
                self.right.set_controls(prior_targets, self._locked)
                self._disable_gpu_preview(preview.error or 'OpenGL context is unavailable.')
                return
            self._result_detail.setText('GPU preview')
        else:
            if self._gpu_preview is not None:
                self._gpu_preview.hide()
            self.right.set_controls(targets, self._locked)
            self.right.set_frame(image, grid)
            render_label = 'Full size' if full_size else 'Preview'
            self._result_detail.setText(f'{image.width()} × {image.height()} · {render_label}')
        self._full_size_shown = full_size
        if full_size:
            self._export_button.setEnabled(True)
        if full_size or dragging:
            self._status.setText(self._HINT)

    @pyqtSlot()
    def _stop_renderer(self):
        self._preview.stop()
        self._original.stop()

    def closeEvent(self, event):
        self._stop_renderer()
        if self._gpu_preview is not None:
            self._gpu_preview.release_resources()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description='Qt editor for MLS image deformation')
    parser.add_argument('image', nargs='?', type=Path, default=_DEFAULT_IMAGE, help='Path to an input image')
    parser.add_argument('--cpu-preview', action='store_true', help='Start with CPU 200×250 preview')
    args = parser.parse_args()
    app = QApplication([])
    try:
        window = MLSQtWindow(read_image(args.image), name=args.image.name, gpu_preview=not args.cpu_preview)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    window.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
