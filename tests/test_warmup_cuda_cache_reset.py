import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from detectron2.utils.events import EventStorage

from adet.modeling.SemiETS import SemiETSTextSpotter


class WarmupCudaCacheResetTest(unittest.TestCase):
    @staticmethod
    def _harness(enabled=True, curr_step=1000):
        model = object.__new__(SemiETSTextSpotter)
        model.clear_cuda_cache_at_warmup = enabled
        model._warmup_cuda_cache_cleared = False
        model.curr_step = curr_step
        model.label_warm_up = 1000
        model.device = torch.device("cuda")
        return model

    def test_reset_runs_once_at_first_ssl_step_and_records_memory(self):
        model = self._harness()
        mib = 1024 ** 2
        with EventStorage(1000) as storage, \
                patch("adet.modeling.SemiETS.torch.cuda.is_available", return_value=True), \
                patch("adet.modeling.SemiETS.torch.cuda.synchronize") as synchronize, \
                patch("adet.modeling.SemiETS.torch.cuda.memory_allocated", side_effect=[4900 * mib, 4900 * mib]), \
                patch("adet.modeling.SemiETS.torch.cuda.memory_reserved", side_effect=[5570 * mib, 4900 * mib]), \
                patch("adet.modeling.SemiETS.torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=7844 * mib)), \
                patch("adet.modeling.SemiETS.gc.collect") as collect, \
                patch("adet.modeling.SemiETS.torch.cuda.empty_cache") as empty_cache:
            self.assertTrue(model._maybe_clear_cuda_cache_at_warmup())
            self.assertFalse(model._maybe_clear_cuda_cache_at_warmup())

            synchronize.assert_called_once_with(model.device)
            collect.assert_called_once_with()
            empty_cache.assert_called_once_with()
            self.assertEqual(storage.history("cuda/warmup_cache_reset").latest(), 1.0)
            self.assertEqual(storage.history("cuda/warmup_reserved_mb_before").latest(), 5570.0)
            self.assertEqual(storage.history("cuda/warmup_reserved_mb_after").latest(), 4900.0)
            self.assertEqual(storage.history("cuda/warmup_inactive_reserved_mb_before").latest(), 670.0)
            self.assertEqual(storage.history("cuda/warmup_inactive_reserved_mb_after").latest(), 0.0)

    def test_reset_is_inactive_before_warmup_or_when_disabled(self):
        before_warmup = self._harness(curr_step=999)
        disabled = self._harness(enabled=False)
        with patch("adet.modeling.SemiETS.torch.cuda.empty_cache") as empty_cache:
            self.assertFalse(before_warmup._maybe_clear_cuda_cache_at_warmup())
            self.assertFalse(disabled._maybe_clear_cuda_cache_at_warmup())
            empty_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
