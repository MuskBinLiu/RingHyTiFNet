"""Target-stage tests on generated PPG. No participant records or pretrained weights."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import torch

from fit import _masks, _preflight, _seed, _train, fit
from variants import build_source, build_target
import train_static as st


class ControlFits(unittest.TestCase):
    def setUp(self):
        from test_static_training import StaticTrainingContracts

        self.case = StaticTrainingContracts()
        self.case.setUp()
        self.addCleanup(self.case.tearDown)

    def test_reject_paths_seed_and_unsupported_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = dict(
                cohort=root / "in",
                output=root / "out",
                link_digest=root / "link",
                arm="SCRATCH_FULL",
                fold=0,
                seed=20261126,
                device="cpu",
            )
            for change in (
                {"output": Path(__file__).parent / "fit"},
                {"seed": 42},
                {"fold": 5},
                {"checkpoint": root / "private"},
                {"source_report": root / "new"},
                {"arm": "NO_FREQ", "checkpoint": root / "ckpt", "source_report": root / "new"},
                {"arm": "FULL_TCN"},
            ):
                with self.assertRaises(ValueError):
                    fit(**{**args, **change})
            self.assertFalse(args["output"].exists())

    def test_refits_require_study_data_and_reject_smoke_before_cohort_access(self):
        from fit import _verify_refit

        reference = json.loads(
            (Path(__file__).resolve().parents[1] / "vitaldb_source" / "reference.json").read_bytes()
        )
        arm = "FULL_TCN"
        required = dict(
            protocol="vitaldb_control_v1",
            run_type="independent_refit",
            architecture=arm,
            checkpoint_key="ema",
            training_seed=20261126,
            prepared_data_match=True,
            replay_passed=True,
            data_fingerprint=reference["data_fingerprint"],
            role_pairs=reference["role_pairs"],
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = root / "report.json"
            report.write_text(json.dumps(required), encoding="utf-8")
            _verify_refit(arm, report)
            for change in (
                {"run_type": "cpu_smoke"},
                {"prepared_data_match": False},
                {"prepared_data_match": 1},
                {"replay_passed": False},
                {"architecture": "FULL_RESNET"},
                {"role_pairs": {}},
                {"data_fingerprint": "unrecognized"},
            ):
                report.write_text(json.dumps({**required, **change}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "independent source refit"):
                    fit(
                        root / "in",
                        arm,
                        0,
                        20261126,
                        root / "out",
                        link_digest=root / "link",
                        checkpoint=root / "ema",
                        source_report=report,
                        device="cpu",
                    )
            self.assertFalse((root / "out").exists())

    def test_preflight_uses_one_training_registration(self):
        c = self.case
        _, personal = _masks(c.model)
        _preflight(c.model, c.split, c.store, c.device, personal)
        self.assertEqual(set(c.store.cache), set(c.split["train"]))

    def test_zero_update_keeps_base_and_records_epoch_zero(self):
        c = self.case
        start = st.full.state_digest(c.model)
        masks = _masks(c.model)
        out = c.root / "run"
        out.mkdir()
        result = _train(
            c.model,
            c.split,
            c.store,
            c.device,
            out,
            20261126,
            lambda **kw: None,
            masks,
            dict(c.policy, lr=0.0),
        )
        self.assertEqual(result["pooled_best_epoch"], 0)
        self.assertEqual(result["personal_epoch_zero_count"], len(c.split["test"]))
        self.assertEqual(st.full.state_digest(c.model), start)
        with (out / "model_predictions.csv").open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 2)
        for row in records:
            for bp in ("sbp", "dbp"):
                self.assertEqual(row["POOLED_" + bp], row["POOLED_F_" + bp])

    def test_short_full_cnn_fit(self):
        c = self.case
        _seed(20261126, c.device)
        initial = build_target("SCRATCH_FULL")
        output = c.root / "control"
        output.mkdir()
        masks = _masks(initial)
        result = _train(
            initial,
            c.split,
            c.store,
            c.device,
            output,
            20261126,
            lambda **kw: None,
            masks,
            dict(c.policy, pooled_max_epochs=1, personal_max_epochs=1),
        )
        self.assertEqual(result["prediction_rows"], 2)
        self.assertEqual(result["test_subjects_completed"], 1)
        self.assertEqual(result["pooled_updated_parameters"], 13230902)
        self.assertEqual(result["personal_updated_parameters"], sum(masks[1].values()))
        self.assertEqual(st.sha256(output / "model_predictions.csv"), result["predictions_sha256"])
        selection = json.loads((output / "pooled" / "pooled_selection.json").read_bytes())
        self.assertTrue(selection["epoch0_eligible"])
        self.assertFalse(selection["test_labels_opened_before_selection"])
        self.assertEqual(selection["training_windows"], 2)

    def test_seed_replay_and_native_personal_mask(self):
        device = torch.device("cpu")

        def initial_digest(seed):
            _seed(seed, device)
            return st.full.state_digest(build_target("SCRATCH_TCN"))

        first = initial_digest(20261126)
        self.assertEqual(first, initial_digest(20261126))
        self.assertNotEqual(first, initial_digest(20261127))
        model = build_source("VITALDB_STNN")
        pooled, personal = _masks(model)
        self.assertTrue(any(key.startswith(model.personal_head) for key in personal))
        self.assertTrue(set(personal) <= set(pooled))


if __name__ == "__main__":
    unittest.main()
