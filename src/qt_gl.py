"""OpenGL rasterization of the interactive MLS preview."""

import ctypes

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import (
    QImage, QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture,
    QOpenGLVertexArrayObject, QSurfaceFormat, QVector4D,
)
from PyQt5.QtWidgets import QOpenGLWidget

from .warp import _cross


_GL_BLEND = 0x0BE2
_GL_COLOR_BUFFER_BIT = 0x4000
_GL_CULL_FACE = 0x0B44
_GL_DEPTH_BUFFER_BIT = 0x0100
_GL_DEPTH_TEST = 0x0B71
_GL_FLOAT = 0x1406
_GL_LESS = 0x0201
_GL_LINES = 0x0001
_GL_ONE = 1
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_POINTS = 0x0000
_GL_PROGRAM_POINT_SIZE = 0x8642
_GL_RENDERER = 0x1F01
_GL_SCISSOR_TEST = 0x0C11
_GL_TRIANGLES = 0x0004
_GL_TRIANGLE_STRIP = 0x0005
_GL_UNSIGNED_INT = 0x1405

_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 texcoord;
uniform vec4 transform;
uniform float point_size;
uniform int layer;
out vec2 uv;
void main() {
    if (layer == 0) {
        gl_Position = vec4(float(gl_VertexID & 1) * 2.0 - 1.0,
                           float(gl_VertexID >> 1) * 2.0 - 1.0, 0.0, 1.0);
    } else {
        gl_Position = vec4(position * transform.xy + transform.zw, 0.0, 1.0);
    }
    gl_PointSize = point_size;
    uv = texcoord;
}
"""

_FRAGMENT_SHADER = """
#version 330 core
uniform sampler2D source_image;
uniform int layer;
uniform float device_scale;
uniform float viewport_height;
in vec2 uv;
out vec4 color;
void main() {
    if (layer == 0) {
        vec2 pixel = vec2(gl_FragCoord.x, viewport_height - gl_FragCoord.y);
        ivec2 tile = ivec2(floor(pixel / (12.0 * device_scale)));
        vec3 light = vec3(245.0, 246.0, 247.0) / 255.0;
        vec3 dark = vec3(224.0, 228.0, 232.0) / 255.0;
        color = vec4((tile.x + tile.y) % 2 == 0 ? dark : light, 1.0);
    } else if (layer == 1) {
        color = texture(source_image, uv);
    } else if (layer == 2) {
        float alpha = 148.0 / 255.0;
        color = vec4(vec3(8.0, 126.0, 140.0) / 255.0 * alpha, alpha);
    } else if (layer == 5) {
        float radius = length(gl_PointCoord * 2.0 - 1.0);
        float alpha = smoothstep(0.65, 0.72, radius) * (1.0 - smoothstep(0.96, 1.0, radius));
        vec3 border = vec3(76.0, 50.0, 19.0) / 255.0;
        vec3 gold = vec3(250.0, 180.0, 35.0) / 255.0;
        float highlight = smoothstep(0.73, 0.78, radius) * (1.0 - smoothstep(0.88, 0.93, radius));
        color = vec4(mix(border, gold, highlight) * alpha, alpha);
    } else {
        vec2 offset = abs(gl_PointCoord * 2.0 - 1.0);
        float radius = layer == 3 ? max(offset.x, offset.y) : length(offset);
        float alpha = 1.0 - smoothstep(0.83, 1.0, radius);
        if (alpha == 0.0) discard;
        vec3 fill = layer == 3 ? vec3(22.0, 128.0, 71.0) : vec3(233.0, 47.0, 56.0);
        vec3 stroke = mix(fill / 255.0, vec3(1.0), smoothstep(0.64, 0.76, radius));
        color = vec4(stroke * alpha, alpha);
    }
}
"""


class _GLFunctions:
    """Load the small draw API from the current Qt context."""

    def __init__(self, context):
        function = getattr(ctypes, 'WINFUNCTYPE', ctypes.CFUNCTYPE)
        uint, integer, single = ctypes.c_uint, ctypes.c_int, ctypes.c_float
        for name, result, args in (
            ('glClear', None, (uint,)),
            ('glClearColor', None, (single, single, single, single)),
            ('glEnable', None, (uint,)),
            ('glDisable', None, (uint,)),
            ('glViewport', None, (integer, integer, integer, integer)),
            ('glScissor', None, (integer, integer, integer, integer)),
            ('glBlendFunc', None, (uint, uint)),
            ('glDepthFunc', None, (uint,)),
            ('glDrawElements', None, (uint, integer, uint, ctypes.c_void_p)),
            ('glDrawArrays', None, (uint, integer, integer)),
            ('glGetString', ctypes.c_char_p, (uint,)),
            ('glGetError', uint, ()),
        ):
            address = context.getProcAddress(name.encode('ascii'))
            if not address:
                raise RuntimeError(f'OpenGL function {name} is unavailable.')
            setattr(self, name, function(result, *args)(int(address)))


def _mesh_indices(grid):
    ids = np.arange(grid.shape[0] * grid.shape[1], dtype=np.uint32).reshape(grid.shape[:2])
    a, b, c, d = (indices.ravel() for indices in (
        ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:],
    ))
    triangles = np.column_stack((a, b, c, b, d, c))
    horizontal = np.column_stack((ids[:, :-1].ravel(), ids[:, 1:].ravel()))
    vertical = np.column_stack((ids[:-1, :].ravel(), ids[1:, :].ravel()))
    return triangles, np.vstack((horizontal, vertical))


def _drawable_cells(grid):
    # Match the CPU convexity test, including cells with reversed orientation.
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    ab, bd, dc, ca = b - a, d - b, c - d, a - c
    sign = np.sign(_cross(ab, bd))
    return ((sign != 0) & (sign * _cross(bd, dc) > 0) &
            (sign * _cross(dc, ca) > 0) & (sign * _cross(ca, ab) > 0)).ravel()


class _GLPreview(QOpenGLWidget):
    failed = pyqtSignal(str)

    def __init__(self, canvas):
        super().__init__(canvas)
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        self.setFormat(fmt)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.NoFocus)
        self.error = None
        self.renderer = ''
        self._frame = None
        self._ready = False
        self._texture = None
        self._source = None
        self._grid = None
        self._warped = None
        self._buffers = []
        self._vao = None
        self._program = None
        self.hide()

    def set_frame(self, source, grid, warped):
        self._frame = (source, grid, warped)
        self.show()
        if not self._ready or not self.isValid() or self.error:
            return False
        self.update()
        return True

    def warm_up(self, source, grid):
        if self._source is source and self._grid is grid and self._ready:
            return True
        try:
            if not self.set_frame(source, grid, grid):
                return False
            if self._source is not source:
                self.makeCurrent()
                self.paintGL()
                self.doneCurrent()
            return self.error is None
        finally:
            self.hide()

    def initializeGL(self):
        try:
            context = self.context()
            if context.isOpenGLES() or context.format().version() < (3, 3):
                raise RuntimeError('The preview requires desktop OpenGL 3.3.')
            self._gl = _GLFunctions(context)
            self.renderer = (self._gl.glGetString(_GL_RENDERER) or b'').decode(errors='replace')
            self._program = program = QOpenGLShaderProgram()
            if not (program.addShaderFromSourceCode(QOpenGLShader.Vertex, _VERTEX_SHADER)
                    and program.addShaderFromSourceCode(QOpenGLShader.Fragment, _FRAGMENT_SHADER)
                    and program.link()):
                raise RuntimeError(program.log())
            self._vao = QOpenGLVertexArrayObject()
            if not self._vao.create():
                raise RuntimeError('Could not create the preview vertex array.')
            for kind, usage in (
                (QOpenGLBuffer.VertexBuffer, QOpenGLBuffer.DynamicDraw),
                (QOpenGLBuffer.VertexBuffer, QOpenGLBuffer.StaticDraw),
                (QOpenGLBuffer.IndexBuffer, QOpenGLBuffer.DynamicDraw),
                (QOpenGLBuffer.IndexBuffer, QOpenGLBuffer.StaticDraw),
                (QOpenGLBuffer.VertexBuffer, QOpenGLBuffer.DynamicDraw),
            ):
                buffer = QOpenGLBuffer(kind)
                if not buffer.create():
                    raise RuntimeError('Could not create a preview buffer.')
                buffer.setUsagePattern(usage)
                self._buffers.append(buffer)
            context.aboutToBeDestroyed.connect(self.release_resources)
            self._ready = True
        except (RuntimeError, ValueError, TypeError) as error:
            self._fail(error)

    def release_resources(self):
        context = self.context()
        if context is not None and context.isValid():
            self.makeCurrent()
            if self._texture is not None:
                self._texture.destroy()
            for buffer in self._buffers:
                buffer.destroy()
            if self._vao is not None:
                self._vao.destroy()
            self._program = None
            self.doneCurrent()
        self._buffers.clear()
        self._texture = self._vao = self._source = self._grid = self._warped = None
        self._ready = False

    def _fail(self, error):
        if self.error is None:
            self.error = str(error)
            self.failed.emit(self.error)

    @staticmethod
    def _upload(buffer, values):
        if not buffer.bind():
            raise RuntimeError('Could not bind a preview buffer.')
        buffer.allocate(values.tobytes(), values.nbytes)

    def _upload_source(self, source):
        if source is self._source:
            return
        if self._texture is not None:
            self._texture.destroy()
        height, width, channels = source.shape
        pixels = np.ascontiguousarray(source)
        layout = QImage.Format_RGBA8888 if channels == 4 else QImage.Format_RGB888
        picture = QImage(pixels.data, width, height, pixels.strides[0], layout)
        picture = picture.convertToFormat(QImage.Format_RGBA8888_Premultiplied)
        texture = QOpenGLTexture(QOpenGLTexture.Target2D)
        if not texture.create():
            raise RuntimeError('Could not create the preview texture.')
        self._texture = texture
        texture.setSize(width, height)
        texture.setFormat(QOpenGLTexture.RGBA8_UNorm)
        texture.allocateStorage(QOpenGLTexture.RGBA, QOpenGLTexture.UInt8)
        texture.setData(QOpenGLTexture.RGBA, QOpenGLTexture.UInt8, picture.constBits())
        texture.setWrapMode(QOpenGLTexture.ClampToEdge)
        texture.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
        self._source = source

    def _upload_mesh(self, grid, warped):
        position, texcoords, triangles, lines, _ = self._buffers
        if grid is not self._grid:
            self._triangles, line_indices = _mesh_indices(grid)
            self._line_count = line_indices.size
            self._upload(lines, line_indices)
            uv = (grid.reshape(-1, 2) + 0.5) / (np.array(self._source.shape[1::-1]))
            self._upload(texcoords, uv.astype(np.float32))
            self._grid, self._warped, self._mask = grid, None, None
        if warped is not self._warped:
            mask = _drawable_cells(warped)
            if not np.array_equal(mask, self._mask):
                draw_indices = self._triangles[mask]
                self._upload(triangles, draw_indices)
                self._triangle_count, self._mask = draw_indices.size, mask
            self._upload(position, warped.astype(np.float32))
            self._warped = warped
        elif not position.bind():
            raise RuntimeError('Could not bind the preview position buffer.')
        self._program.setAttributeBuffer(0, _GL_FLOAT, 0, 2)
        self._program.enableAttributeArray(0)
        texcoords.bind()
        self._program.setAttributeBuffer(1, _GL_FLOAT, 0, 2)
        self._program.enableAttributeArray(1)

    def paintGL(self):
        if not self._ready or self.error or self._frame is None:
            return
        try:
            self._paint_frame()
            error = self._gl.glGetError()
            if error:
                raise RuntimeError(f'OpenGL preview error 0x{error:04x}.')
        except (RuntimeError, ValueError, TypeError, MemoryError, OverflowError) as error:
            self._fail(error)

    def _paint_frame(self):
        source, grid, warped = self._frame
        gl, program = self._gl, self._program
        canvas = self.parentWidget()
        rect = canvas._image_rect()
        dpr = self.devicePixelRatioF()
        width, height = round(self.width() * dpr), round(self.height() * dpr)
        if width == 0 or height == 0:
            return
        gl.glViewport(0, 0, width, height)
        gl.glDisable(_GL_SCISSOR_TEST)
        gl.glDisable(_GL_CULL_FACE)
        gl.glClearColor(244 / 255, 245 / 255, 246 / 255, 1)
        gl.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)
        left, top = round(rect.left() * dpr), round(rect.top() * dpr)
        right, bottom = round(rect.right() * dpr), round(rect.bottom() * dpr)
        gl.glScissor(left, height - bottom, right - left, bottom - top)
        gl.glEnable(_GL_SCISSOR_TEST)
        self._vao.bind()
        if not program.bind():
            raise RuntimeError('Could not bind the preview shader.')

        gl.glDisable(_GL_DEPTH_TEST)
        gl.glDisable(_GL_BLEND)
        if source.shape[2] == 4:
            program.setUniformValue('layer', 0)
            program.setUniformValue('device_scale', dpr)
            program.setUniformValue('viewport_height', float(height))
            gl.glDrawArrays(_GL_TRIANGLE_STRIP, 0, 4)
        else:
            gl.glClearColor(1, 1, 1, 1)
            gl.glClear(_GL_COLOR_BUFFER_BIT)

        scale = rect.width() / source.shape[1]
        program.setUniformValue('transform', QVector4D(
            2 * scale / self.width(), -2 * scale / self.height(),
            2 * (rect.left() + scale / 2) / self.width() - 1,
            1 - 2 * (rect.top() + scale / 2) / self.height(),
        ))
        self._upload_source(source)
        self._upload_mesh(grid, warped)
        self._texture.bind(0)
        program.setUniformValue('source_image', 0)
        gl.glEnable(_GL_BLEND)
        gl.glBlendFunc(_GL_ONE, _GL_ONE_MINUS_SRC_ALPHA)
        # All triangles share one depth. GL_LESS keeps the first covering cell
        # even when its sampled pixel is transparent.
        gl.glEnable(_GL_DEPTH_TEST)
        gl.glDepthFunc(_GL_LESS)
        program.setUniformValue('layer', 1)
        self._buffers[2].bind()
        gl.glDrawElements(_GL_TRIANGLES, self._triangle_count, _GL_UNSIGNED_INT, None)
        gl.glDisable(_GL_DEPTH_TEST)

        if canvas._show_grid:
            program.setUniformValue('layer', 2)
            self._buffers[3].bind()
            gl.glDrawElements(_GL_LINES, self._line_count, _GL_UNSIGNED_INT, None)
        self._draw_controls(*canvas._control_groups(), canvas.selected_point(), dpr)
        self._vao.release()
        program.release()
        gl.glDisable(_GL_BLEND)
        gl.glDisable(_GL_SCISSOR_TEST)

    def _draw_controls(self, fixed, movable, selected, dpr):
        program, gl = self._program, self._gl
        groups = (fixed, movable) if selected is None else (fixed, movable, selected)
        self._upload(self._buffers[4], np.vstack(groups).astype(np.float32))
        program.setAttributeBuffer(0, _GL_FLOAT, 0, 2)
        program.disableAttributeArray(1)
        program.setUniformValue('point_size', 14.0 * dpr)
        gl.glEnable(_GL_PROGRAM_POINT_SIZE)
        program.setUniformValue('layer', 3)
        gl.glDrawArrays(_GL_POINTS, 0, len(fixed))
        program.setUniformValue('layer', 4)
        gl.glDrawArrays(_GL_POINTS, len(fixed), len(movable))
        if selected is not None:
            program.setUniformValue('layer', 5)
            program.setUniformValue('point_size', 24.0 * dpr)
            gl.glDrawArrays(_GL_POINTS, len(fixed) + len(movable), 1)
        gl.glDisable(_GL_PROGRAM_POINT_SIZE)
