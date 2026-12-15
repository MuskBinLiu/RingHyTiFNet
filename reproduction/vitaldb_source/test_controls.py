"""Synthetic CPU checks for the seven single-seed source controls."""

import json
import os
from tempfile import TemporaryDirectory, gettempdir
import unittest

from controls import BACKENDS, Control, SEED, replay
from isolation import external
from smoke import synthetic_cache
from train import ARCHS, SEEDS, run, weights_hash


class ControlsTest(unittest.TestCase):
    def test_replay_rejects_either_pressure_and_wrong_counts(self):
        control = Control("FULL_TCN")
        selected = {"n": 100, "MAE": [7.0, 5.0]}
        for pair in ([7.01, 5.0], [7.0, 5.01]):
            self.assertFalse(
                control.compare_validation(selected, {"n": 100, "MAE": pair})["replay_passed"]
            )
        with self.assertRaises(ValueError):
            control.compare_validation(selected, {"n": 99, "MAE": [7.0, 5.0]})
        self.assertTrue(
            control.compare_validation(selected, {"n": 100, "MAE": [7.00001, 5.0]})["replay_passed"]
        )
        self.assertFalse(
            Control("VITALDB_TCN").compare_validation(selected, {"n": 100, "MAE": [7.00001, 5.0]})[
                "replay_passed"
            ]
        )

    def test_every_control_including_target_loader(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        self.assertEqual((len(ARCHS), len(SEEDS), len(BACKENDS)), (8, 5, 7))
        with TemporaryDirectory(dir=external(gettempdir())) as td:
            root = external(td)
            cache, _ = synthetic_cache(root)
            for arm in BACKENDS:
                with self.subTest(arm=arm):
                    control = Control(arm)
                    from variants import build_target

                    out = root / arm
                    out.mkdir()
                    run(cache, arm, SEED, True, out, control=control)
                    path = out / "source_report.json"
                    report = json.loads(path.read_bytes())
                    self.assertTrue(report["replay_passed"] is True)
                    self.assertFalse(report["prepared_data_match"])
                    self.assertEqual(report["training_seed"], SEED)
                    self.assertEqual(report["architecture"], arm)
                    self.assertEqual(report["backend"], control.flags)
                    self.assertTrue(replay(cache, out, arm, "cpu", smoke=True)["replay_passed"])
                    net = build_target(arm, out / "best_ema.pt", source_report=path)
                    self.assertEqual(weights_hash(net.state_dict()), report["ema_tensor_sha256"])
                    del net
                    report["replay_passed"] = False
                    path.write_text(json.dumps(report), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        replay(cache, out, arm, "cpu", smoke=True)


if __name__ == "__main__":
    unittest.main()
