"""Check the predictions actually used for the Figure 9 transfer comparisons."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from variants import ARMS, PRETRAINED, build_source, build_target, state_signature


class PredictionInputs(unittest.TestCase):
    def test_native_heads_depend_on_the_target(self):
        expected = {"PPG2BP": 91650, "BPCRNN": 1645647, "STNN": 703208}
        self.assertEqual(len(ARMS), 12)
        self.assertEqual(len(PRETRAINED), 7)
        torch.set_num_threads(1)
        with torch.inference_mode():
            for name, count in expected.items():
                with self.subTest(name=name):
                    torch.manual_seed(20261126)
                    model = build_source("VITALDB_" + name).eval()
                    self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                    target, ref = (torch.randn(2, 1000) for _ in range(2))
                    inputs = [torch.randn(2, 2), torch.randn(2), torch.randn(2), torch.randn(2, 6)]
                    pred, features, _ = model(target, ref, *inputs)
                    # Swap all auxiliary inputs as well as the calibration waveform.
                    other, _, _ = model(target, -ref, *[-item for item in inputs])
                    self.assertTrue(torch.equal(pred, other))
                    self.assertTrue(torch.equal(model.fc(features), pred))
                    self.assertFalse(torch.equal(pred, model(ref, target, *inputs)[0]))
                    self.assertEqual(tuple(pred.shape), (2, 2))

    def test_models_cannot_borrow_weights_from_another_control(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                build_target("SCRATCH_FULL", Path(tmp) / "weights.pt")
            with self.assertRaises(ValueError):
                build_target("FULL_TCN")
            with self.assertRaises(ValueError):
                build_source("NO_DIFF")
            # A digest for another arm cannot stand in for the requested model.
            left = build_source("VITALDB_STNN")
            right = build_source("VITALDB_PPG2BP")
            self.assertNotEqual(state_signature(left), state_signature(right))
            with self.assertRaises(RuntimeError):
                left.load_state_dict(right.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
