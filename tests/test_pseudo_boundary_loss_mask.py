import unittest

import torch

from adet.modeling.model.losses import SetAdaptiveO2MCriterionSemi


class _BoundaryLossHarness:
    pseudo_confidence_weighting = False
    pseudo_confidence_weight_min = 1.0
    pseudo_confidence_full_score = 1.0
    det_threshold = 0.6
    _get_src_permutation_idx = staticmethod(SetAdaptiveO2MCriterionSemi._get_src_permutation_idx)
    _matched_boundary_validity = staticmethod(SetAdaptiveO2MCriterionSemi._matched_boundary_validity)
    _valid_boundary_count = staticmethod(SetAdaptiveO2MCriterionSemi._valid_boundary_count)


class PseudoBoundaryLossMaskTest(unittest.TestCase):
    def test_invalid_pseudo_boundary_has_no_loss_or_gradient(self):
        prediction = torch.tensor(
            [[[[0.0, 0.0, 0.0, 0.0]], [[10.0, 10.0, 10.0, 10.0]]]],
            requires_grad=True,
        )
        outputs = {"pred_bd_points": prediction}
        targets = [{
            "bd_points": torch.tensor(
                [[[1.0, 1.0, 1.0, 1.0]], [[2.0, 2.0, 2.0, 2.0]]]
            ),
            "bd_valid": torch.tensor([True, False]),
        }]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]

        losses = SetAdaptiveO2MCriterionSemi.loss_bd_points(
            _BoundaryLossHarness(), outputs, targets, indices,
            extra_info={"num_inst": 2.0},
        )
        losses["loss_bd_points"].backward()

        # Invalid pseudo-boundaries contribute zero, while normalization stays
        # on all matches so masking cannot amplify the remaining boundaries.
        self.assertEqual(losses["loss_bd_points"].item(), 2.0)
        self.assertTrue(torch.equal(prediction.grad[0, 1], torch.zeros_like(prediction.grad[0, 1])))

    def test_supervised_targets_without_mask_remain_fully_supervised(self):
        prediction = torch.tensor(
            [[[[0.0, 0.0, 0.0, 0.0]], [[10.0, 10.0, 10.0, 10.0]]]]
        )
        outputs = {"pred_bd_points": prediction}
        targets = [{
            "bd_points": torch.tensor(
                [[[1.0, 1.0, 1.0, 1.0]], [[2.0, 2.0, 2.0, 2.0]]]
            ),
        }]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]

        losses = SetAdaptiveO2MCriterionSemi.loss_bd_points(
            _BoundaryLossHarness(), outputs, targets, indices,
            extra_info={"num_inst": 2.0},
        )

        self.assertEqual(losses["loss_bd_points"].item(), 18.0)

    def test_unmatched_pseudo_queries_can_be_downweighted(self):
        class LabelHarness:
            num_classes = 1
            focal_alpha = 0.25
            focal_gamma = 2.0
            pseudo_no_object_weight = 0.1
            skip_empty_pseudo_batch = False
            pseudo_confidence_weighting = False
            pseudo_confidence_weight_min = 1.0
            pseudo_confidence_full_score = 1.0
            det_threshold = 0.6
            _get_src_permutation_idx = staticmethod(
                SetAdaptiveO2MCriterionSemi._get_src_permutation_idx
            )

        outputs = {"pred_logits": torch.zeros((1, 2, 1, 1))}
        targets = [{"labels": torch.tensor([0])}]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        downweighted = SetAdaptiveO2MCriterionSemi.loss_labels(
            LabelHarness(), outputs, targets, indices,
            extra_info={"num_inst": 1.0},
        )["loss_ce"]
        LabelHarness.pseudo_no_object_weight = 1.0
        full = SetAdaptiveO2MCriterionSemi.loss_labels(
            LabelHarness(), outputs, targets, indices,
            extra_info={"num_inst": 1.0},
        )["loss_ce"]

        self.assertLess(downweighted.item(), full.item())

    def test_empty_pseudo_tile_has_no_background_loss_when_enabled(self):
        class LabelHarness:
            num_classes = 1
            focal_alpha = 0.25
            focal_gamma = 2.0
            pseudo_no_object_weight = 0.1
            skip_empty_pseudo_batch = True
            pseudo_confidence_weighting = False
            pseudo_confidence_weight_min = 1.0
            pseudo_confidence_full_score = 1.0
            det_threshold = 0.6
            _get_src_permutation_idx = staticmethod(
                SetAdaptiveO2MCriterionSemi._get_src_permutation_idx
            )

        outputs = {"pred_logits": torch.zeros((1, 2, 1, 1))}
        targets = [{"labels": torch.empty(0, dtype=torch.long)}]
        indices = [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]
        loss = SetAdaptiveO2MCriterionSemi.loss_labels(
            LabelHarness(), outputs, targets, indices,
            extra_info={"num_inst": 1.0},
        )["loss_ce"]

        self.assertEqual(loss.item(), 0.0)

    def test_matched_positive_uses_detection_confidence_weight(self):
        class LabelHarness:
            num_classes = 1
            focal_alpha = 0.25
            focal_gamma = 2.0
            pseudo_no_object_weight = 0.1
            skip_empty_pseudo_batch = True
            pseudo_confidence_weighting = True
            pseudo_confidence_weight_min = 0.5
            pseudo_confidence_full_score = 0.7
            det_threshold = 0.6
            _get_src_permutation_idx = staticmethod(
                SetAdaptiveO2MCriterionSemi._get_src_permutation_idx
            )

        outputs = {"pred_logits": torch.zeros((1, 1, 1, 1))}
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        low = SetAdaptiveO2MCriterionSemi.loss_labels(
            LabelHarness(), outputs,
            [{"labels": torch.tensor([0]), "scores": torch.tensor([0.6])}],
            indices, extra_info={"num_inst": 1.0},
        )["loss_ce"]
        high = SetAdaptiveO2MCriterionSemi.loss_labels(
            LabelHarness(), outputs,
            [{"labels": torch.tensor([0]), "scores": torch.tensor([0.7])}],
            indices, extra_info={"num_inst": 1.0},
        )["loss_ce"]

        self.assertAlmostEqual(low.item() * 2.0, high.item(), places=6)

    def test_o2m_geometry_uses_detection_confidence_weight(self):
        class GeometryHarness:
            pseudo_confidence_weighting = True
            pseudo_confidence_weight_min = 0.5
            pseudo_confidence_full_score = 0.7
            det_threshold = 0.6
            _get_src_permutation_idx = staticmethod(
                SetAdaptiveO2MCriterionSemi._get_src_permutation_idx
            )

            @staticmethod
            def adaptive_weight_logger(weights, name):
                return None

        outputs = {"pred_ctrl_points": torch.zeros((1, 1, 1, 2))}
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        low = SetAdaptiveO2MCriterionSemi.loss_ctrl_points(
            GeometryHarness(), outputs,
            [{"ctrl_points": torch.ones((1, 1, 2)), "scores": torch.tensor([0.6])}],
            indices, extra_info={"num_inst": 1.0},
        )["loss_ctrl_points"]
        high = SetAdaptiveO2MCriterionSemi.loss_ctrl_points(
            GeometryHarness(), outputs,
            [{"ctrl_points": torch.ones((1, 1, 2)), "scores": torch.tensor([0.7])}],
            indices, extra_info={"num_inst": 1.0},
        )["loss_ctrl_points"]

        self.assertAlmostEqual(low.item() * 2.0, high.item(), places=6)

    def test_o2m_text_uses_ctc_confidence_weight(self):
        class TextHarness:
            voc_size = 2
            rec_threshold = 0.5
            det_threshold = 0.6
            use_combined_thr = False
            precise_teacher = False
            decoder_matcher = object()
            pseudo_confidence_weighting = False
            pseudo_confidence_weight_min = 1.0
            pseudo_confidence_full_score = 1.0
            pseudo_recognition_confidence_weighting = True
            pseudo_recognition_confidence_weight_min = 0.25
            pseudo_recognition_confidence_full_score = 0.9
            _get_src_permutation_idx = staticmethod(
                SetAdaptiveO2MCriterionSemi._get_src_permutation_idx
            )

            @staticmethod
            def adaptive_weight_logger(weights, name):
                return None

        outputs = {"pred_text_logits": torch.zeros((1, 1, 2, 3))}
        indices = [(torch.tensor([0]), torch.tensor([0]))]

        def text_loss(ctc_score):
            targets = [{
                "texts": torch.tensor([[0, 2]]),
                "scores": torch.tensor([0.9]),
                "ctc_scores": torch.tensor([ctc_score]),
            }]
            return SetAdaptiveO2MCriterionSemi.loss_texts_psa(
                TextHarness(), outputs, targets, indices,
                extra_info={"num_inst": 1.0},
            )["loss_texts"]

        low = text_loss(0.6)
        high = text_loss(0.9)
        self.assertAlmostEqual(low.item() / high.item(), 0.4375, places=6)


if __name__ == "__main__":
    unittest.main()
