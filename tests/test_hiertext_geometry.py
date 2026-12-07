import unittest

import numpy as np

from adet.evaluation.hiertext_geometry import (
    is_usable_polygon,
    project_polygon_sides_to_cubic,
    sanitize_hiertext_polygon,
)


class HierTextGeometryTest(unittest.TestCase):
    def test_valid_polygon_is_unchanged_except_orientation(self):
        first = np.column_stack((np.linspace(0, 10, 25), np.zeros(25)))
        second = np.column_stack((np.linspace(10, 0, 25), np.full(25, 4.0)))
        points = np.vstack((first, second))

        repaired, status = sanitize_hiertext_polygon(points, "bezier_float")

        self.assertEqual(status, "raw_valid")
        self.assertTrue(is_usable_polygon(repaired))
        np.testing.assert_allclose(np.sort(repaired, axis=0), np.sort(points, axis=0))

    def test_projection_preserves_all_four_endpoints(self):
        first = np.column_stack((np.linspace(0, 10, 25), np.sin(np.linspace(0, 8, 25))))
        second = np.column_stack((np.linspace(10, 0, 25), 4 + np.cos(np.linspace(0, 8, 25))))
        points = np.vstack((first, second))

        projected = project_polygon_sides_to_cubic(points)

        np.testing.assert_allclose(projected[[0, 24, 25, 49]], points[[0, 24, 25, 49]])

    def test_cubic_projection_repairs_a_looping_side(self):
        x = np.linspace(0, 10, 25)
        first = np.column_stack((x, np.zeros(25)))
        first[10:15] = first[10:15][::-1]
        second = np.column_stack((x[::-1], np.full(25, 4.0)))
        points = np.vstack((first, second))
        self.assertFalse(is_usable_polygon(points))

        repaired, status = sanitize_hiertext_polygon(points, "bezier_float")

        self.assertEqual(status, "bezier_repaired")
        self.assertTrue(is_usable_polygon(repaired))

    def test_float_mode_drops_instead_of_mutating_invalid_polygon(self):
        first = np.column_stack((np.linspace(0, 10, 25), np.zeros(25)))
        first[10:15] = first[10:15][::-1]
        second = np.column_stack((np.linspace(10, 0, 25), np.full(25, 4.0)))

        repaired, status = sanitize_hiertext_polygon(np.vstack((first, second)), "float")

        self.assertIsNone(repaired)
        self.assertEqual(status, "dropped_invalid")

    def test_legacy_mode_reproduces_integer_truncation(self):
        first = np.column_stack((np.linspace(0.9, 10.9, 25), np.full(25, 0.9)))
        second = np.column_stack((np.linspace(10.9, 0.9, 25), np.full(25, 4.9)))

        repaired, status = sanitize_hiertext_polygon(np.vstack((first, second)), "legacy")

        self.assertEqual(status, "raw_valid")
        self.assertTrue(np.equal(repaired, np.trunc(repaired)).all())


if __name__ == "__main__":
    unittest.main()
