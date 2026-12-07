import importlib.util
import os
import unittest


MODULE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "adet", "data", "hiertext_tiling.py",
)


class HierTextTilingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the pure helper module directly so this unit test does not invoke
        # the repository's CLI-coupled adet.data package initializer.
        spec = importlib.util.spec_from_file_location("hiertext_tiling_test", MODULE_PATH)
        cls.module = importlib.util.module_from_spec(spec)
        # The loader imports Detectron2 and the local test-loader only when the
        # production package is used.  Test the deterministic geometry helpers
        # from a source copy with those import lines omitted.
        with open(MODULE_PATH, "r") as source_file:
            source = source_file.read()
        source = source.replace("from detectron2.data import DatasetCatalog\n", "")
        source = source.replace(
            "from .semi_build import build_detection_test_loader\n", ""
        )
        exec(compile(source, MODULE_PATH, "exec"), cls.module.__dict__)

    def test_grid_covers_end_without_duplicate_start(self):
        self.assertEqual(self.module.tile_starts(1000, 448, 0.25), [0, 336, 552])
        self.assertEqual(self.module.tile_starts(300, 448, 0.25), [0])

    def test_valid_region_only_margins_internal_edges(self):
        first = self.module.valid_local_box((0, 0, 448, 448), 900, 900, 8)
        last = self.module.valid_local_box((452, 452, 900, 900), 900, 900, 8)
        self.assertEqual(first, (0.0, 0.0, 440.0, 440.0))
        self.assertEqual(last, (8.0, 8.0, 448.0, 448.0))

    def test_oversized_annotation_is_not_an_anchor_candidate(self):
        self.assertFalse(
            self.module.anchor_box_fits_tile(
                (292, 126, 1160, 239), 1134, 1600, (448, 448), 8
            )
        )
        self.assertTrue(
            self.module.anchor_box_fits_tile(
                (100, 100, 300, 180), 1134, 1600, (448, 448), 8
            )
        )

    def test_expansion_preserves_image_identity(self):
        records = [{"image_id": 7, "height": 500, "width": 700,
                    "file_name": "x.jpg", "annotations": [1, 2]}]
        tiles = self.module.expand_dataset_dicts(records, (448, 448), 0.25, 8)
        self.assertEqual(len(tiles), 4)
        self.assertTrue(all(tile["image_id"] == 7 for tile in tiles))
        self.assertTrue(all("annotations" not in tile for tile in tiles))
        self.assertEqual([tile["tile_index"] for tile in tiles], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
