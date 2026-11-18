#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    double x, y;
} Point;

typedef struct {
    Py_ssize_t x, y;
    double s, t, error_x, error_y;
} Candidate;

enum RenderStatus {
    NO_MEMORY = -1,
    USE_NUMPY,
    RENDERED,
};

enum InverseStatus {
    INVERSE_RETRY = -1,
    INVERSE_FAILED,
    INVERSE_OK,
};

static Point subtract(Point a, Point b)
{
    return (Point){a.x - b.x, a.y - b.y};
}

static double cross(Point a, Point b)
{
    return a.x * b.y - a.y * b.x;
}

static Point vertex(const char *vertices, Py_ssize_t cols, Py_ssize_t row, Py_ssize_t col)
{
    const char *offset = vertices + 2 * sizeof(double) * (row * cols + col);
    Point point;
    memcpy(&point.x, offset, sizeof(double));
    memcpy(&point.y, offset + sizeof(double), sizeof(double));
    return point;
}

static enum InverseStatus invert_cell(
    Point a, Point b, Point c, Point d, Candidate *pixels, Py_ssize_t count,
    double edge_tolerance, double tolerance, int steps
)
{
    Point e = subtract(b, a), f = subtract(c, a);
    Point h = {a.x - b.x - c.x + d.x, a.y - b.y - c.y + d.y};

    // Keep the per-cell stopping rule used by the batched NumPy solver.
    for (int iteration = 0; iteration < steps; ++iteration) {
        int converged = 1;
        for (Py_ssize_t i = 0; i < count; ++i) {
            Candidate *pixel = &pixels[i];
            double s = pixel->s, t = pixel->t;
            pixel->error_x = (double)pixel->x - (a.x + s * e.x + t * f.x + s * t * h.x);
            pixel->error_y = (double)pixel->y - (a.y + s * e.y + t * f.y + s * t * h.y);
            converged &= fabs(pixel->error_x) < tolerance && fabs(pixel->error_y) < tolerance;
        }
        if (converged) {
            for (Py_ssize_t i = 0; i < count; ++i) {
                double s = pixels[i].s, t = pixels[i].t;
                if (s < -edge_tolerance || s > 1 + edge_tolerance ||
                    t < -edge_tolerance || t > 1 + edge_tolerance)
                    return INVERSE_FAILED;
            }
            return INVERSE_OK;
        }
        for (Py_ssize_t i = 0; i < count; ++i) {
            Candidate *pixel = &pixels[i];
            double j00 = e.x + pixel->t * h.x, j01 = f.x + pixel->s * h.x;
            double j10 = e.y + pixel->t * h.y, j11 = f.y + pixel->s * h.y;
            double ad = j00 * j11, bc = j01 * j10;
            double det = ad - bc;
            if (!isfinite(det) || fabs(det) <= 8 * DBL_EPSILON * (fabs(ad) + fabs(bc)))
                return INVERSE_RETRY;
            pixel->s += (pixel->error_x * j11 - j01 * pixel->error_y) / det;
            pixel->t += (j00 * pixel->error_y - pixel->error_x * j10) / det;
        }
    }
    return INVERSE_FAILED;
}

static double bilinear(double ul, double ur, double ll, double lr, double dx, double dy)
{
    double top = (1 - dx) * ul + dx * ur;
    double bottom = (1 - dx) * ll + dx * lr;
    return (1 - dy) * top + dy * bottom;
}

static int write_channel(double value, unsigned char *destination)
{
    int lower = (int)value;
    double fraction = value - lower;
    // A last-bit difference in the inverse can change rounding at a half integer.
    if (fabs(fraction - 0.5) <= 1e-8)
        return 0;
    *destination = (unsigned char)(lower + (fraction > 0.5));
    return 1;
}

static int sample(
    const unsigned char *image, unsigned char *output, Py_ssize_t width,
    Py_ssize_t height, Py_ssize_t channels, double x, double y
)
{
    x = fmin(fmax(x, 0), (double)(width - 1));
    y = fmin(fmax(y, 0), (double)(height - 1));
    Py_ssize_t x0 = (Py_ssize_t)x, y0 = (Py_ssize_t)y;
    Py_ssize_t x1 = x0 < width - 1 ? x0 + 1 : x0;
    Py_ssize_t y1 = y0 < height - 1 ? y0 + 1 : y0;
    const unsigned char *ul = image + (y0 * width + x0) * channels;
    const unsigned char *ur = image + (y0 * width + x1) * channels;
    const unsigned char *ll = image + (y1 * width + x0) * channels;
    const unsigned char *lr = image + (y1 * width + x1) * channels;
    double dx = x - (double)x0, dy = y - (double)y0;

    if (channels == 4) {
        double a0 = ul[3], a1 = ur[3], a2 = ll[3], a3 = lr[3];
        double alpha = bilinear(a0, a1, a2, a3, dx, dy);
        if (alpha > 0) {
            for (int ch = 0; ch < 3; ++ch) {
                double color = bilinear(ul[ch] * a0, ur[ch] * a1, ll[ch] * a2, lr[ch] * a3, dx, dy);
                if (!write_channel(color / alpha, output + ch))
                    return 0;
            }
        }
        return write_channel(alpha, output + 3);
    } else {
        for (int ch = 0; ch < 3; ++ch) {
            if (!write_channel(bilinear(ul[ch], ur[ch], ll[ch], lr[ch], dx, dy), output + ch))
                return 0;
        }
        return 1;
    }
}

static enum RenderStatus render(
    const Py_buffer *image, const Py_buffer *grid, const Py_buffer *warped, Py_buffer *output,
    double edge_tolerance, double tolerance, int steps
)
{
    Py_ssize_t input_height = image->shape[0], input_width = image->shape[1];
    Py_ssize_t height = output->shape[0], width = output->shape[1], channels = image->shape[2];
    Py_ssize_t rows = grid->shape[0], cols = grid->shape[1];
    size_t pixels = (size_t)(output->len / channels);
    size_t capacity = pixels < 256 ? pixels : 256;
    unsigned char *filled = calloc(pixels, sizeof(*filled));
    Candidate *candidates = malloc(capacity * sizeof(*candidates));
    enum RenderStatus status = NO_MEMORY;
    if (filled == NULL || candidates == NULL)
        goto done;

    status = RENDERED;
    for (Py_ssize_t row = 0; row < rows - 1; ++row) {
        for (Py_ssize_t col = 0; col < cols - 1; ++col) {
            Point a = vertex(warped->buf, cols, row, col);
            Point b = vertex(warped->buf, cols, row, col + 1);
            Point c = vertex(warped->buf, cols, row + 1, col);
            Point d = vertex(warped->buf, cols, row + 1, col + 1);
            Point polygon[4] = {a, b, d, c};
            Point edges[4];
            for (int side = 0; side < 4; ++side)
                edges[side] = subtract(polygon[(side + 1) % 4], polygon[side]);
            double orientation = cross(edges[0], edges[1]) > 0 ? 1 : -1;
            int convex = 1;
            for (int side = 0; side < 4; ++side)
                convex &= orientation * cross(edges[side], edges[(side + 1) % 4]) > 0;
            if (!convex)
                continue;

            double low_x = fmax(0, ceil(fmin(fmin(a.x, b.x), fmin(c.x, d.x)) - edge_tolerance));
            double low_y = fmax(0, ceil(fmin(fmin(a.y, b.y), fmin(c.y, d.y)) - edge_tolerance));
            double high_x = fmin((double)(width - 1),
                                 floor(fmax(fmax(a.x, b.x), fmax(c.x, d.x)) + edge_tolerance));
            double high_y = fmin((double)(height - 1),
                                 floor(fmax(fmax(a.y, b.y), fmax(c.y, d.y)) + edge_tolerance));
            if (low_x > high_x || low_y > high_y)
                continue;

            // Reuse this buffer across cells and publish nothing before inversion succeeds.
            Py_ssize_t count = 0;
            for (Py_ssize_t y = (Py_ssize_t)low_y; y <= (Py_ssize_t)high_y; ++y) {
                for (Py_ssize_t x = (Py_ssize_t)low_x; x <= (Py_ssize_t)high_x; ++x) {
                    if (filled[y * width + x])
                        continue;
                    int covered = 1;
                    for (int side = 0; side < 4 && covered; ++side) {
                        Point offset = subtract((Point){(double)x, (double)y}, polygon[side]);
                        covered = orientation * cross(edges[side], offset) >= -edge_tolerance;
                    }
                    if (!covered)
                        continue;
                    if ((size_t)count == capacity) {
                        size_t next = capacity <= pixels / 2 ? capacity * 2 : pixels;
                        Candidate *grown = next <= SIZE_MAX / sizeof(*grown)
                            ? realloc(candidates, next * sizeof(*grown)) : NULL;
                        if (grown == NULL) {
                            status = NO_MEMORY;
                            goto done;
                        }
                        candidates = grown;
                        capacity = next;
                    }
                    candidates[count++] = (Candidate){x, y, 0.5, 0.5, 0, 0};
                }
            }
            if (!count)
                continue;
            enum InverseStatus inverted = invert_cell(a, b, c, d, candidates, count,
                                                       edge_tolerance, tolerance, steps);
            if (inverted == INVERSE_RETRY) {
                status = USE_NUMPY;
                goto done;
            }
            if (inverted == INVERSE_FAILED)
                continue;

            Point start = vertex(grid->buf, cols, row, col);
            Point span = subtract(vertex(grid->buf, cols, row + 1, col + 1), start);
            for (Py_ssize_t i = 0; i < count; ++i) {
                const Candidate *pixel = &candidates[i];
                Py_ssize_t index = pixel->y * width + pixel->x;
                double source_x = start.x + fmin(fmax(pixel->s, 0), 1) * span.x;
                double source_y = start.y + fmin(fmax(pixel->t, 0), 1) * span.y;
                if (!sample(image->buf, (unsigned char *)output->buf + index * channels,
                            input_width, input_height, channels, source_x, source_y)) {
                    status = USE_NUMPY;
                    goto done;
                }
                filled[index] = 1;
            }
        }
    }

done:
    free(candidates);
    free(filled);
    return status;
}

static int matching_shape(const Py_buffer *a, const Py_buffer *b)
{
    return a->shape[0] == b->shape[0] && a->shape[1] == b->shape[1] && a->shape[2] == b->shape[2];
}

static PyObject *render_image(PyObject *self, PyObject *args)
{
    PyObject *objects[4], *result = NULL;
    Py_buffer buffers[4] = {{0}};
    double edge_tolerance, tolerance;
    int steps;
    enum RenderStatus status;
    if (!PyArg_ParseTuple(args, "OOOOddi", &objects[0], &objects[1], &objects[2],
                          &objects[3], &edge_tolerance, &tolerance, &steps))
        return NULL;
    for (int i = 0; i < 4; ++i) {
        int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
        if (i == 3)
            flags |= PyBUF_WRITABLE;
        if (PyObject_GetBuffer(objects[i], &buffers[i], flags) < 0)
            goto release;
        const char *format = i == 0 || i == 3 ? "B" : "d";
        if (buffers[i].ndim != 3 || strcmp(buffers[i].format, format) != 0) {
            PyErr_SetString(PyExc_ValueError, "Unexpected native grid renderer array type.");
            goto release;
        }
    }
    const Py_buffer *image = &buffers[0], *grid = &buffers[1], *output = &buffers[3];
    if (image->shape[0] < 1 || image->shape[1] < 1 ||
        output->shape[0] < 1 || output->shape[1] < 1 || output->shape[2] != image->shape[2] ||
        (image->shape[2] != 3 && image->shape[2] != 4) || grid->shape[2] != 2 ||
        !matching_shape(grid, &buffers[2])) {
        PyErr_SetString(PyExc_ValueError, "Unexpected native grid renderer array shape.");
        goto release;
    }

    Py_BEGIN_ALLOW_THREADS
    status = render(image, grid, &buffers[2], &buffers[3], edge_tolerance, tolerance, steps);
    Py_END_ALLOW_THREADS
    if (status == NO_MEMORY)
        PyErr_NoMemory();
    else
        result = PyBool_FromLong(status == RENDERED);

release:
    for (int i = 0; i < 4; ++i) {
        if (buffers[i].obj != NULL)
            PyBuffer_Release(&buffers[i]);
    }
    return result;
}

static PyMethodDef methods[] = {
    {"render", render_image, METH_VARARGS, "Render a uint8 RGB(A) image into a zeroed output array."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_grid_native", NULL, -1, methods,
};

PyMODINIT_FUNC PyInit__grid_native(void)
{
    PyObject *result = PyModule_Create(&module);
    if (result != NULL && PyModule_AddIntConstant(result, "supports_output_shape", 1) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}
