import unittest

import numpy as np

from src.mls import _PreparedRigidDrag
from src.warp import _deform_grid, _frame_points, _image_grid


class RigidDragTests(unittest.TestCase):
    def test_compact_cache_matches_rigid_mls_for_successive_targets(self):
        grid = _image_grid(41, 33, 8)
        source = np.vstack((_frame_points(grid), [16.0, 24.0]))
        for alpha in (1, 0.75):
            cache = _PreparedRigidDrag(grid, source, alpha)
            for point in ((16, 24), (22.4, 13.3), (0, 40), (12, 32)):
                with self.subTest(alpha=alpha, point=point):
                    target = source.copy()
                    target[-1] = point
                    expected = _deform_grid(grid, source, target, 'rigid', alpha)
                    actual = cache.deform(point)
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
                    np.testing.assert_array_equal(actual[3, 2], point)
                    np.testing.assert_array_equal(_frame_points(actual), source[:-1])

    def test_zero_rotation_uses_the_existing_degenerate_case_handling(self):
        grid = _image_grid(5, 5, 2)
        source = np.array([[0, 0], [2, 2]], dtype=float)
        cache = _PreparedRigidDrag(grid, source, 1)
        with self.assertRaisesRegex(ValueError, 'determine a rotation'):
            cache.deform((0, 0))
