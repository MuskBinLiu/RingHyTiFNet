"""CPU checks for the independent full-CNN path, using only temporary artificial fixtures."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from refit import check_loaded_source, score_refit, verify_receipts
from study import POLICY
from compare_methods import _fit
from test_static import build_fixture, digest
from test_compare_methods import artificial_fits
from train import run


class RefitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.report, self.replay = self.root / "source.json", self.root / "replay.json"
        self.model = torch.nn.Linear(4, 2)
        state = self.model.state_dict()
        signature = hashlib.sha256()
        for key, value in sorted(state.items()):
            signature.update(key.encode())
            signature.update(value.numpy().tobytes())
        self.checkpoint = self.root / "ema.pt"
        torch.save(
            dict(ema=state, state_sha256=signature.hexdigest(), epoch=2, validation_sbp_mae=2.5),
            self.checkpoint,
        )
        reference = json.loads(
            (Path(__file__).resolve().parents[1] / "vitaldb_source" / "reference.json").read_bytes()
        )
        shared = dict(run_type="independent_refit", architecture="T_diff_freq_extra_head")
        self.details = dict(
            **shared,
            protocol="vitaldb_source_grid_v1",
            prepared_data_match=True,
            initial_state_reconstructed=True,
            training_seed=20261126,
            reference_seed=42,
            data_fingerprint=reference["data_fingerprint"],
            role_pairs=reference["role_pairs"],
            checkpoint_key="ema",
            checkpoint_sha256=digest(self.checkpoint),
            ema_tensor_sha256=signature.hexdigest(),
            selected_epoch=2,
            best_validation_sbp_mae=2.5,
            selection="lowest_validation_sbp_mae",
        )
        self.receipt = dict(
            **shared,
            epoch=2,
            file_sha256=digest(self.checkpoint),
            tensor_sha256=signature.hexdigest(),
            validation_sbp_replay_difference=0.0,
            validation=dict(n=reference["role_pairs"]["val"], MAE=[2.5, 1.0]),
            test=dict(n=reference["role_pairs"]["test"], MAE=[3.0, 2.0]),
        )
        self.report.write_bytes(json.dumps(self.details).encode())
        self.replay.write_bytes(json.dumps(self.receipt).encode())

    def test_reject_wrong_architecture_smoke_missing_or_invalid_replay(self):
        args = dict(
            data=self.root / "unused",
            checkpoint=self.checkpoint,
            fold=0,
            seed=20261126,
            output=self.root / "out",
            link_digest=self.root / "checks",
        )
        with self.assertRaises(ValueError):
            run(**args, source_report=self.report, source_replay=self.replay)
        with self.assertRaises(ValueError):
            run(**args, source_name="refit", source_report=self.report)
        for change in (
            {"architecture": "T"},
            {"prepared_data_match": False},
            {"training_seed": 20261127},
            {"run_type": "cpu_smoke"},
        ):
            self.report.write_bytes(json.dumps({**self.details, **change}).encode())
            with self.assertRaises(ValueError):
                run(
                    **args,
                    source_name="refit",
                    source_report=self.report,
                    source_replay=self.replay,
                )
        self.report.write_bytes(json.dumps(self.details).encode())
        for change in (
            {"epoch": 3},
            {"run_type": "paper_full"},
            {"file_sha256": "other"},
            {"validation_sbp_replay_difference": 0.02},
            {"test": {"n": 3, "MAE": [1.0, 1.0]}},
        ):
            self.replay.write_bytes(json.dumps({**self.receipt, **change}).encode())
            with self.assertRaises(ValueError):
                verify_receipts(self.report, self.replay)
        self.assertFalse(args["output"].exists())

    def test_changed_tensor_rejected(self):
        binding = verify_receipts(self.report, self.replay)
        check_loaded_source(self.model, self.checkpoint, binding)
        with torch.no_grad():
            self.model.bias.add_(1)
        with self.assertRaises(ValueError):
            check_loaded_source(self.model, self.checkpoint, binding)

    def test_summary_isolated_from_study_and_other_refits(self):
        cohort, legacy, manifest, ref = build_fixture(self.root)
        artificial_fits(self.root, legacy)
        results = self.root / "archived"
        binding = verify_receipts(self.report, self.replay)
        output = self.root / "summary.json"
        with patch.dict(POLICY, manifest=digest(manifest)):
            with self.assertRaises(ValueError):
                _fit(results, "refit", 0, 20261126, False, refit=binding)
            for folder in results.iterdir():
                path = folder / "status.json"
                status = json.loads(path.read_bytes())
                status.update(
                    source="refit",
                    refit_evidence=binding,
                    checkpoint_sha256=binding["checkpoint_sha256"],
                )
                path.write_bytes(json.dumps(status).encode())
                (folder / "predictions.csv").rename(folder / "refit_predictions.csv")
            with self.assertRaises(ValueError):
                _fit(results, "fresh", 0, 20261126, False)
            with self.assertRaises(ValueError):
                _fit(
                    results,
                    "refit",
                    0,
                    20261126,
                    False,
                    refit={**binding, "source_replay_sha256": "different"},
                )
            score_refit(
                cohort,
                results,
                output,
                link_digest=ref,
                source_report=self.report,
                source_replay=self.replay,
            )
        result = json.loads(output.read_bytes())
        self.assertEqual(result["run_type"], "independent_refit")
        self.assertEqual(result["fits_per_source"], 25)
        self.assertEqual(len(result["refit"]["results"]), 6)
        self.assertEqual(len(result["refit"]["paired_differences"]), 15)
        self.assertFalse({"fresh", "archived", "cross_source_differences"} & set(result))


if __name__ == "__main__":
    unittest.main()
