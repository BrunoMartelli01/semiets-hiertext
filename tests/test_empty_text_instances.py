import os
import types
import unittest


MODULE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "adet", "data", "detection_utils.py",
)


class EmptyTextInstancesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Avoid importing adet.data.__init__, whose dataset registration parses
        # CLI arguments at import time. The function under test does not depend
        # test does not depend on the augmentation helpers removed here.
        cls.module = types.ModuleType("detection_utils_test")
        with open(MODULE_PATH, "r") as source_file:
            source = source_file.read()
        source = source.replace(
            "from .augmentation import Pad, ResizeShortestEdgeWithRecord\n", ""
        )
        source = source.replace(
            "from .augmentation import OneOf, RandomSharpness, RandomEqualize\n",
            "",
        )
        exec(compile(source, MODULE_PATH, "exec"), cls.module.__dict__)

    def test_empty_annotations_keep_text_model_fields(self):
        instances = self.module.annotations_to_instances([], (448, 448))

        self.assertEqual(len(instances), 0)
        self.assertEqual(tuple(instances.beziers.shape), (0,))
        self.assertEqual(tuple(instances.polyline.shape), (0,))
        self.assertEqual(tuple(instances.boundary.shape), (0,))
        self.assertEqual(tuple(instances.texts.shape), (0,))


if __name__ == "__main__":
    unittest.main()
