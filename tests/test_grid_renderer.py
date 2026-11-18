import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src import warp


def overlapping_cells(shoulder, transparent_first=False):
    image = np.empty((1002, 10, 4), dtype=np.uint8)
    image[:, :4] = [220, 0, 0, 0 if transparent_first else 255]
    image[:, 4:] = [0, 220, 0, 255]
    grid = np.array([
        [[0, 0], [4, 0], [9, 0]],
        [[0, 1001], [4, 1001], [9, 1001]],
    ])
    warped = np.array([
        [[4, 0], [7, shoulder], [7, shoulder - 800]],
        [[1, shoulder], [4, 1000], [4, 200]],
    ])
    return image, grid, warped


@unittest.skipIf(warp._grid_native is None, "Build the native extension to test it")
class NativeGridRendererTests(unittest.TestCase):
    def render_native(self, image, grid, warped, *, output_shape=None):
        with patch.object(warp, "_render_grid_numpy", side_effect=AssertionError("Unexpected fallback")):
            result = warp._render_grid(image, grid, warped, output_shape=output_shape)
        np.testing.assert_array_equal(
            result, warp._render_grid_numpy(image, grid, warped, output_shape=output_shape),
        )
        return result

    @unittest.skipUnless(getattr(warp._grid_native, "supports_output_shape", False), "Rebuild the extension")
    def test_input_and_output_coordinates_are_separate(self):
        y, x = np.indices((3, 7))
        image = np.stack((10 * x, 40 * y, 10 * (x + y)), axis=-1).astype(np.uint8)
        grid = warp._image_grid(3, 7, 6)
        result = self.render_native(image, grid, grid * [4 / 6, 0.5], output_shape=(2, 5))
        np.testing.assert_array_equal(result[1], [[0, 80, 20], [15, 80, 35], [30, 80, 50],
                                                  [45, 80, 65], [60, 80, 80]])
        enlarged = self.render_native(image, grid, grid * 2, output_shape=(5, 13))
        np.testing.assert_array_equal(enlarged[::2, ::2], image)

    def test_unconverged_cell_leaves_all_candidates_unwritten(self):
        image, grid, warped = overlapping_cells(1000 - 1e-8)
        corners = warped[:, :2].reshape(4, 2)
        np.testing.assert_allclose(warp.inverse_cell_coordinates(corners, [4, 0]), [0, 0], atol=1e-10)
        with self.assertRaises(ValueError):
            warp.inverse_cell_coordinates(corners, [4, 1000])
        result = self.render_native(image, grid, warped)
        second_cell = warp._render_grid_numpy(image, grid[:, 1:], warped[:, 1:])
        np.testing.assert_array_equal(result, second_cell)
        np.testing.assert_array_equal(result[700, 5], [0, 220, 0, 255])

    def test_first_cell_keeps_ownership_even_if_its_color_is_transparent(self):
        for transparent, color in ((False, [220, 0, 0, 255]), (True, [0, 0, 0, 0])):
            with self.subTest(transparent=transparent):
                image, grid, warped = overlapping_cells(850, transparent_first=transparent)
                result = self.render_native(image, grid, warped)
                np.testing.assert_array_equal(result[700, 5], color)

    def test_sampling_half_values_uses_reference_rounding(self):
        image = np.array([[[0, 1, 2], [1, 2, 3]]] * 2, dtype=np.uint8)
        grid = warp._image_grid(2, 2, 1)
        with patch.object(warp, "_render_grid_numpy", wraps=warp._render_grid_numpy) as fallback:
            result = warp._render_grid(image, grid, grid * [2, 1])
        fallback.assert_called_once()
        np.testing.assert_array_equal(result[:, 1], [[0, 2, 2], [0, 2, 2]])

    def test_equivalent_inverses_can_round_on_opposite_sides_of_a_half_value(self):
        image = np.random.default_rng(44).integers(0, 256, (12, 14, 3), dtype=np.uint8)
        grid = warp._image_grid(12, 14, 5)
        warped = grid @ [[1.25, 0.5], [-0.75, 2.0]] + [-1.5, -1.25]
        np.testing.assert_array_equal(
            warp._render_grid(image, grid, warped), warp._render_grid_numpy(image, grid, warped),
        )

    def test_ill_conditioned_inverse_uses_reference_renderer(self):
        image = np.full((6, 6, 3), 200, dtype=np.uint8)
        grid = warp._image_grid(6, 6, 5)
        warped = np.array([[[0, 0], [10, 10]], [[-8, -8 + 1e-14], [2, 2 + 1e-14]]])
        reference = warp._render_grid_numpy
        with patch.object(warp, "_render_grid_numpy", wraps=reference) as fallback:
            result = warp._render_grid(image, grid, warped)
        fallback.assert_called_once()
        np.testing.assert_array_equal(result, reference(image, grid, warped))


class GridRendererFallbackTests(unittest.TestCase):
    def test_old_extension_falls_back_for_a_different_output_shape(self):
        image = np.array([[[0, 0, 0, 0], [240, 0, 0, 0],
                           [0, 0, 200, 128], [0, 0, 200, 255]]] * 2, dtype=np.uint8)
        grid = warp._image_grid(2, 4, 3)
        with patch.object(warp, "_grid_native", SimpleNamespace()):
            result = warp._render_grid(image, grid, grid * [2 / 3, 1], output_shape=(2, 3))
        np.testing.assert_array_equal(result[:, 1], [[0, 0, 200, 64]] * 2)
        np.testing.assert_array_equal(result[:, 2], [[0, 0, 200, 255]] * 2)

    def test_float_images_use_numpy(self):
        image = np.arange(36, dtype=np.float32).reshape(3, 3, 4) / 36
        grid = warp._image_grid(3, 3, 2)
        with patch.object(warp, "_grid_native") as native:
            result = warp._render_grid(image, grid, grid)
        native.render.assert_not_called()
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, warp._render_grid_numpy(image, grid, grid))

    def test_no_extension_uses_numpy(self):
        image = np.full((3, 3, 3), 200, dtype=np.uint8)
        grid = warp._image_grid(3, 3, 2)
        with patch.object(warp, "_grid_native", None):
            result = warp._render_grid(image, grid, grid)
        np.testing.assert_array_equal(result, warp._render_grid_numpy(image, grid, grid))
