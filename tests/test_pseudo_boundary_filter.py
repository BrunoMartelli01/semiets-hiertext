import unittest

import torch

from adet.utils.polygon_utils import boundary_validity_mask


class PseudoBoundaryFilterTest(unittest.TestCase):
    def test_drops_self_intersection_without_repairing_it(self):
        valid = torch.tensor(
            [
                [0.0, 0.0, 0.0, 2.0],
                [1.0, 0.0, 1.0, 2.0],
                [2.0, 0.0, 2.0, 2.0],
            ]
        )
        looping = valid.clone()
        looping[1, :2] = torch.tensor([3.0, 3.0])

        mask = boundary_validity_mask(torch.stack([valid, looping]))

        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.tolist(), [True, False])

    def test_drops_nonfinite_boundary(self):
        boundary = torch.zeros((1, 3, 4))
        boundary[0, 0, 0] = float("nan")
        self.assertEqual(boundary_validity_mask(boundary).tolist(), [False])


if __name__ == "__main__":
    unittest.main()
