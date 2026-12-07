import os
import sys
import unittest

import numpy as np

# adet.data currently registers datasets from the CLI config at import time.
# Give that legacy import path a real config without leaking its arguments to
# unittest. The behavior is covered separately by the integration audit.
_argv = sys.argv[:]
sys.argv = [
    sys.argv[0],
    "--config-file",
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "configs",
        "R_50",
        "HierText",
        "SemiETS",
        "SemiETS_0.5s_recovered.yaml",
    ),
]
try:
    from adet.data.augmentation import ResizeShortestEdgeWithRecord
finally:
    sys.argv = _argv


class ResizeShortestEdgeWithRecordTest(unittest.TestCase):
    def _assert_record_matches_transform(self, height, width, size, max_size):
        aug = ResizeShortestEdgeWithRecord(
            (size,), max_size=max_size, sample_style="choice"
        )
        image = np.zeros((height, width, 3), dtype=np.uint8)
        transform = aug.get_transform(image)

        points = np.asarray(
            [[0.0, 0.0], [width / 3.0, height / 4.0], [width, height]],
            dtype=np.float32,
        )
        homogeneous = np.concatenate(
            [points, np.ones((len(points), 1), dtype=np.float32)], axis=1
        )
        recorded = (aug.matrix @ homogeneous.T).T[:, :2]
        actual = transform.apply_coords(points.copy())
        np.testing.assert_allclose(recorded, actual, rtol=0, atol=1e-5)
        return transform

    def test_max_size_cap_preserves_aspect_ratio(self):
        transform = self._assert_record_matches_transform(
            height=1000, width=3000, size=1000, max_size=1200
        )
        self.assertEqual((transform.new_h, transform.new_w), (400, 1200))

    def test_record_uses_rounded_output_dimensions(self):
        self._assert_record_matches_transform(
            height=333, width=777, size=640, max_size=2000
        )


if __name__ == "__main__":
    unittest.main()
