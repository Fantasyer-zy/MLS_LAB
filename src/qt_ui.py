"""Qt 刚性 MLS 双栏拖动演示。"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, QPointF, QRectF, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QApplication, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .mls import _PreparedRigidDrag
from .project_io import read_image
from .warp import _image_grid, _render_grid


_DEFAULT_IMAGE = Path(__file__).resolve().parents[1] / 'image' / 'test.png'


def _to_qimage(image):
    pixels = np.ascontiguousarray(image)
    height, width, channels = pixels.shape
    layout = QImage.Format_RGBA8888 if channels == 4 else QImage.Format_RGB888
    return QImage(pixels.data, width, height, pixels.strides[0], layout).copy()


class _ImageCanvas(QWidget):
    drag_started = pyqtSignal()
    point_moved = pyqtSignal(QPointF)
    point_released = pyqtSignal(QPointF)

    def __init__(self, image, grid, point, coordinate_size, *, draggable=False):
        super().__init__()
        self._draggable = draggable
        self._drag_origin = None
        self._width, self._height = coordinate_size
        self.setMinimumSize(185, 235)
        self.setMouseTracking(draggable)
        self.set_frame(image, grid, point)

    def set_frame(self, image, grid, point):
        self._image = image
        self._point = QPointF(*point)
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
        painter.fillRect(self.rect(), QColor('#161e26'))
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self._image_rect()
        painter.save()
        painter.setClipRect(rect)
        scale = rect.width() / self._width
        center_x, center_y = rect.left() + 0.5 * scale, rect.top() + 0.5 * scale
        # 不同分辨率首尾像素的中心投到同一对网格边界。
        pixel_width = (self._width - 1) * scale / (self._image.width() - 1)
        pixel_height = (self._height - 1) * scale / (self._image.height() - 1)
        painter.drawImage(QRectF(
            center_x - 0.5 * pixel_width, center_y - 0.5 * pixel_height,
            self._image.width() * pixel_width, self._image.height() * pixel_height,
        ), self._image)
        painter.translate(center_x, center_y)
        painter.scale(scale, scale)
        pen = QPen(QColor(129, 197, 246, 138))
        pen.setCosmetic(True)
        pen.setWidthF(0.9)
        painter.setPen(pen)
        painter.drawPath(self._grid_path)
        painter.restore()
        painter.setPen(QPen(QColor('#4d311b'), 1.5))
        painter.setBrush(QColor('#ffb55e'))
        painter.drawEllipse(self._canvas_point(self._point), 6.5, 6.5)

    def _hits_point(self, pos):
        return (pos - self._canvas_point(self._point)).manhattanLength() <= 13

    def mousePressEvent(self, event):
        if self._draggable and event.button() == Qt.LeftButton and self._hits_point(event.localPos()):
            self._drag_origin = (event.localPos(), self._point)
            self.setCursor(Qt.ClosedHandCursor)
            self.drag_started.emit()
            event.accept()
        else:
            super().mousePressEvent(event)

    def _drag_position(self, pos):
        start, anchor = self._drag_origin
        scale = self._image_rect().width() / self._width
        target = anchor + (pos - start) / scale
        return QPointF(
            min(max(target.x(), 0), self._width - 1),
            min(max(target.y(), 0), self._height - 1),
        )

    def mouseMoveEvent(self, event):
        if self._drag_origin is not None:
            self.point_moved.emit(self._drag_position(event.localPos()))
            event.accept()
        elif self._draggable:
            self.setCursor(Qt.OpenHandCursor if self._hits_point(event.localPos()) else Qt.ArrowCursor)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_origin is not None and event.button() == Qt.LeftButton:
            point = self._drag_position(event.localPos())
            self._drag_origin = None
            self.setCursor(Qt.OpenHandCursor)
            self.point_released.emit(point)
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class _RigidRenderer(QObject):
    finished = pyqtSignal(int, object, object, object, str)

    def __init__(self, image, grid, source, output_size):
        super().__init__()
        self.image = image
        self.grid = grid
        self.output_shape = output_size[::-1]
        self.output_scale = (np.array(output_size) - 1) / grid[-1, -1]
        self.source = source
        self._prepared = None

    @pyqtSlot(int, object)
    def render(self, revision, point):
        try:
            if self._prepared is None:
                self._prepared = _PreparedRigidDrag(self.grid, self.source, 1)
            grid = self._prepared.deform(point)
            result = _to_qimage(_render_grid(
                self.image, self.grid, grid * self.output_scale, output_shape=self.output_shape,
            ))
        except (ValueError, np.linalg.LinAlgError, MemoryError) as error:
            self.finished.emit(revision, point, None, None, str(error) or '无法生成图像。')
            return
        self.finished.emit(revision, point, result, grid, '')


class _RenderQueue(QObject):
    """每个分辨率保留一项正在计算和一个最新请求。"""

    requested = pyqtSignal(int, object)
    finished = pyqtSignal(int, object, object, object, str)

    def __init__(self, image, grid, source, output_size, parent):
        super().__init__(parent)
        self._pending = None
        self._running = False
        self._stopped = False
        self._thread = QThread(self)
        self._renderer = _RigidRenderer(image, grid, source, output_size)
        self._renderer.moveToThread(self._thread)
        self._thread.finished.connect(self._renderer.deleteLater)
        self.requested.connect(self._renderer.render)
        self._renderer.finished.connect(self._complete)
        self._thread.start()

    def submit(self, revision, point):
        self._pending = (revision, point)
        self._dispatch()

    def clear_pending(self):
        self._pending = None

    def _dispatch(self):
        if self._running or self._stopped or self._pending is None:
            return
        job, self._pending = self._pending, None
        self._running = True
        self.requested.emit(*job)

    @pyqtSlot(int, object, object, object, str)
    def _complete(self, revision, point, image, grid, reason):
        self._running = False
        if not self._stopped:
            self.finished.emit(revision, point, image, grid, reason)
            self._dispatch()

    def stop(self):
        self._stopped = True
        self.clear_pending()
        self._thread.quit()
        self._thread.wait()


class MLSQtWindow(QWidget):
    """左图固定，右图显示当前刚性 MLS 结果和它的网格。"""

    _HINT = '拖动右图的橙色控制点，观察图像与网格的变形。'

    def __init__(self, image):
        super().__init__()
        original = np.asarray(image)
        if original.ndim != 3 or original.shape[2] not in (3, 4) or original.dtype != np.uint8:
            raise ValueError('请选择 8 位 RGB 或 RGBA 图像。')
        height, width = original.shape[:2]
        if min(width, height) < 3:
            raise ValueError('图像宽高至少需要 3 像素。')
        size = (width, height)
        scale = min(1, 200 / width, 250 / height)
        preview_size = (max(3, round(width * scale)), max(3, round(height * scale)))
        # 两种步长共享控制点，粗网格顶点也是细网格顶点。
        fine_step = min(20, max(1, (min(size) - 1) // 4))
        coarse_step = min(2 * fine_step, (min(size) - 1) // 2)
        fine_grid = _image_grid(height, width, fine_step)
        coarse_grid = _image_grid(height, width, coarse_step)
        self._point = coarse_grid[coarse_grid.shape[0] // 2, coarse_grid.shape[1] // 2].astype(float)
        corners = [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]
        source = np.vstack((corners, self._point))
        image = _to_qimage(original)
        self.left = _ImageCanvas(image, fine_grid, self._point, size)
        self.right = _ImageCanvas(image, fine_grid, self._point, size, draggable=True)

        self.setWindowTitle('MLS 刚性图像变形')
        self.resize(940, 625)
        panels = QHBoxLayout()
        for title, canvas in (('原图', self.left), ('刚性变形', self.right)):
            column = QVBoxLayout()
            label = QLabel(title)
            font = label.font()
            font.setBold(True)
            label.setFont(font)
            column.addWidget(label)
            column.addWidget(canvas, 1)
            panels.addLayout(column, 1)
        self._status = QLabel(self._HINT)
        layout = QVBoxLayout(self)
        layout.addLayout(panels, 1)
        layout.addWidget(self._status)

        self._revision = 0
        self._dragging = False
        self._full_size_shown = True
        self._preview = _RenderQueue(original, coarse_grid, source, preview_size, self)
        self._original = _RenderQueue(original, fine_grid, source, size, self)
        self._preview.finished.connect(partial(self._show_frame, full_size=False))
        self._original.finished.connect(partial(self._show_frame, full_size=True))
        self.right.drag_started.connect(self._start_drag)
        self.right.point_moved.connect(self._request_preview)
        self.right.point_released.connect(self._finish_drag)
        QApplication.instance().aboutToQuit.connect(self._stop_renderer)

    @pyqtSlot()
    def _start_drag(self):
        self._revision += 1
        self._dragging = True
        self._preview.clear_pending()
        self._original.clear_pending()
        self._status.setText(self._HINT)

    @pyqtSlot(QPointF)
    def _request_preview(self, point):
        self._preview.submit(self._revision, np.array([point.x(), point.y()]))

    @pyqtSlot(QPointF)
    def _finish_drag(self, point):
        self._dragging = False
        self._preview.clear_pending()
        target = np.array([point.x(), point.y()])
        if self._full_size_shown and np.array_equal(target, self._point):
            return
        self._status.setText('正在生成原尺寸结果…')
        self._original.submit(self._revision, target)

    def _show_frame(self, revision, point, image, grid, reason, *, full_size):
        if revision != self._revision or full_size == self._dragging:
            return
        if reason:
            self._status.setText(f'预览失败。{reason}')
            return
        self._point = point
        self._full_size_shown = full_size
        self.right.set_frame(image, grid, point)
        self._status.setText(self._HINT)

    @pyqtSlot()
    def _stop_renderer(self):
        self._preview.stop()
        self._original.stop()

    def closeEvent(self, event):
        self._stop_renderer()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description='Qt 刚性 MLS 图像与网格变形演示')
    parser.add_argument('image', nargs='?', type=Path, default=_DEFAULT_IMAGE, help='图像路径')
    args = parser.parse_args()
    app = QApplication([])
    try:
        window = MLSQtWindow(read_image(args.image))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    window.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
