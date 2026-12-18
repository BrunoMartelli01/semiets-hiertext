import contextlib
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from detectron2.utils.events import EventStorage, get_event_storage

_TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "train_semi.py"
_SPEC = importlib.util.spec_from_file_location("semiets_train_semi", _TRAIN_SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
SplitBackwardAMPTrainer = _MODULE.SplitBackwardAMPTrainer


class _IdentityScaler:
    def __init__(self):
        self.step_calls = 0
        self.update_calls = 0

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        self.step_calls += 1
        optimizer.step()

    def update(self):
        self.update_calls += 1


class _TwoPhaseModel(nn.Module):
    def __init__(self, curr_step=0, warmup=0):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.0))
        self.curr_step = curr_step
        self.label_warm_up = warmup
        self.phases = []

    def forward(self, _data, ssl_phase=None):
        self.phases.append(ssl_phase)
        if ssl_phase == "supervised":
            return {"sup.loss": (self.value - 1.0) ** 2}
        if ssl_phase == "unsupervised":
            return {"unsup.loss": (self.value - 2.0) ** 2}
        raise AssertionError("unexpected phase")


class SplitBackwardTrainerTest(unittest.TestCase):
    @staticmethod
    def _run(curr_step, warmup):
        model = _TwoPhaseModel(curr_step=curr_step, warmup=warmup)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = _IdentityScaler()
        trainer = SplitBackwardAMPTrainer(
            model,
            data_loader=[[{"sample": 1}]],
            optimizer=optimizer,
            grad_scaler=scaler,
        )
        with EventStorage(0), \
                patch.object(_MODULE.torch.cuda, "is_available", return_value=True), \
                patch("torch.cuda.amp.autocast", return_value=contextlib.nullcontext()):
            trainer.run_step()
        return model, scaler

    def test_accumulates_both_phases_then_steps_once(self):
        model, scaler = self._run(curr_step=1000, warmup=1000)
        self.assertEqual(model.phases, ["supervised", "unsupervised"])
        self.assertAlmostEqual(model.value.item(), 0.6, places=6)
        self.assertEqual(scaler.step_calls, 1)
        self.assertEqual(scaler.update_calls, 1)

    def test_runs_only_supervised_before_warmup(self):
        model, scaler = self._run(curr_step=999, warmup=1000)
        self.assertEqual(model.phases, ["supervised"])
        self.assertAlmostEqual(model.value.item(), 0.2, places=6)
        self.assertEqual(scaler.step_calls, 1)

    def test_splits_distinct_unlabeled_pages_and_averages_gradients(self):
        class PageModel(_TwoPhaseModel):
            def forward(self, data, ssl_phase=None):
                if ssl_phase == "supervised":
                    return super().forward(data, ssl_phase)
                self.pages.append([sample["weak"]["image_id"] for sample in data])
                page = data[0]["weak"]
                get_event_storage().put_scalar("ssl/pseudo_text_candidates", page["image_id"])
                return {"unsup.loss": (self.value - page["target"]) ** 2}

        labeled = {"semi": "sup"}
        first = {"semi": "unsup", "weak": {"image_id": 2, "target": 2.0}}
        second = {"semi": "unsup", "weak": {"image_id": 3, "target": 4.0}}
        model = PageModel()
        model.pages = []
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = _IdentityScaler()
        trainer = SplitBackwardAMPTrainer(
            model,
            data_loader=[[labeled, first, first], [labeled, first, second]],
            optimizer=optimizer,
            grad_scaler=scaler,
            split_unsupervised_tiles=True,
        )
        with EventStorage(0) as storage, \
                patch.object(_MODULE.torch.cuda, "is_available", return_value=True), \
                patch("torch.cuda.amp.autocast", return_value=contextlib.nullcontext()):
            trainer.run_step()
            self.assertEqual(storage.history("ssl/unlabeled_tiles_per_step").latest(), 2)
            self.assertEqual(storage.history("ssl/pseudo_text_candidates_per_step").latest(), 5)
            self.assertEqual(storage.history("unsup.loss").latest(), 10.0)
        self.assertEqual(model.pages, [[2], [3]])
        self.assertAlmostEqual(model.value.item(), 0.8, places=6)
        self.assertEqual(scaler.step_calls, 1)
        self.assertEqual(scaler.update_calls, 1)


if __name__ == "__main__":
    unittest.main()
