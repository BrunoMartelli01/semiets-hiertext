import logging
import os
import tempfile
import unittest
from unittest.mock import Mock

from adet.evaluation.text_evaluation_all import TextEvaluator


class HierTextEvaluatorTest(unittest.TestCase):
    def test_none_only_mode_skips_lexicon_evaluation(self):
        with tempfile.TemporaryDirectory(prefix="semiets-evaluator-test-") as root:
            previous_cwd = os.getcwd()
            os.chdir(root)
            try:
                evaluator = TextEvaluator.__new__(TextEvaluator)
                evaluator._distributed = False
                evaluator._predictions = [{"instances": []}]
                evaluator._logger = logging.getLogger("hiertext-none-only-test")
                evaluator._output_dir = os.path.join(root, "out")
                evaluator.submit = False
                evaluator._text_eval_gt_path = "fixed.zip"
                evaluator.dataset_name = "hiertext"
                evaluator.lexicon_type = None
                evaluator._hiertext_tile_enabled = False
                evaluator.to_eval_format = Mock()
                evaluator.sort_detection = Mock(
                    return_value=("det.zip", "det_full.zip")
                )
                evaluator.evaluate_with_official_code = Mock(
                    return_value={
                        "det_only_method": (
                            "DETECTION_ONLY_RESULTS: precision: 0.1, "
                            "recall: 0.2, hmean: 0.3"
                        ),
                        "e2e_method": (
                            "E2E_RESULTS: precision: 0.4, "
                            "recall: 0.5, hmean: 0.6"
                        ),
                    }
                )

                result = evaluator.evaluate()

                self.assertEqual(
                    evaluator.evaluate_with_official_code.call_count, 1
                )
                self.assertEqual(result["None-E2E_RESULTS"]["hmean"], 0.6)
                self.assertNotIn("Generic-E2E_RESULTS", result)
            finally:
                os.chdir(previous_cwd)

    def test_tiled_merge_suppresses_only_overlapping_duplicate(self):
        evaluator = TextEvaluator.__new__(TextEvaluator)
        evaluator._logger = logging.getLogger("hiertext-tile-merge-test")
        evaluator._hiertext_tile_nms_iou = 0.5
        square = [[0, 0], [10, 0], [10, 10], [0, 10]]
        shifted = [[20, 0], [30, 0], [30, 10], [20, 10]]
        predictions = [
            {"image_id": 3, "instances": [
                {"image_id": 3, "polys": square, "score": 0.9, "rec": "A"},
            ]},
            {"image_id": 3, "instances": [
                {"image_id": 3, "polys": square, "score": 0.8, "rec": "B"},
                {"image_id": 3, "polys": shifted, "score": 0.7, "rec": "C"},
            ]},
        ]

        merged = evaluator._merge_hiertext_tiles(predictions)

        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]["instances"]), 2)
        self.assertEqual(
            [item["score"] for item in merged[0]["instances"]], [0.9, 0.7]
        )


if __name__ == "__main__":
    unittest.main()
