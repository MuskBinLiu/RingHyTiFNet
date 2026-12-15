import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import metrics


class CompleteGridTests(unittest.TestCase):
    def make_fixture(self, root):
        data = root / "data"
        data.mkdir()
        subjects = [
            {
                "id": f"p{i}",
                "calibration_indices": list(range(5 if i < 31 else 4)),
                "evaluation_indices": list(range(24 if i < 136 else 23)),
                "npz_sha256": "fixture",
            }
            for i in range(184)
        ]
        folds = [
            {
                "fold": f,
                "test": [s["id"] for i, s in enumerate(subjects) if i % 5 == f],
                "validation": [s["id"] for i, s in enumerate(subjects) if i % 5 == (f + 1) % 5],
                "train": [s["id"] for i, s in enumerate(subjects) if i % 5 not in (f, (f + 1) % 5)],
            }
            for f in range(5)
        ]
        manifest = data / "subjects_manifest.json"
        manifest.write_text(json.dumps({"subjects": subjects, "folds": folds}))
        manifest_hash = metrics.sha(manifest)
        code = {"dummy.py": "fixture"}
        records = {s["id"]: s for s in subjects}
        for c in [*metrics.CONFIGURATIONS, "PRIOR"]:
            for fold in folds:
                f = fold["fold"]
                count = sum(len(records[p]["evaluation_indices"]) for p in fold["test"])
                for seed in metrics.SEEDS:
                    path = (
                        root / "prior/models" if c == "PRIOR" else root / "results/models" / c
                    ) / f"fold{f}_seed{seed}"
                    path.mkdir(parents=True)
                    # Deliberately not a valid numerical CSV: the completion gate
                    # must not parse test outcomes before every run is complete.
                    (path / "model_predictions.csv").write_text(
                        "NUMERICAL_SCORES_NOT_OPENED_BY_GATE\n"
                    )
                    config = {
                        "configuration": c,
                        "fold": f,
                        "seed": seed,
                        "manifest_sha256": manifest_hash,
                        "stages": list(metrics.STAGES),
                        "methods": list(metrics.STAGES),
                        "checkpoint_sha256": metrics.SOURCE,
                        "source_checkpoint_sha256": metrics.SOURCE,
                        "prior_contract_sha256": metrics.PRIOR_CONTRACT,
                        "contract_sha256": metrics.PRIOR_CONTRACT if c == "PRIOR" else "contract",
                        "normalized_code_manifest_sha256": metrics.CODE_MAP,
                        "code_sha256": code,
                        "architecture_code_sha256": code,
                        "historical_original_training_code_map_sha256": metrics.HISTORICAL_CODE_MAP,
                        "portable_export": True,
                        "manifest_npz_sha256": {p: row["npz_sha256"] for p, row in records.items()},
                        "source_weights_loaded": c in ("NO_FREQ", "NO_DIFF"),
                        "source_pretraining_repeated": False,
                        "pooled_training_repeated": True,
                        "verify_only": False,
                        "full_waveform_pair_retained": True,
                        "waveform_transform": "reverse_time",
                        "pooled_targets": "calibration_indices of train subjects only",
                        "expected_evaluation_windows": count,
                    }
                    status = {
                        "status": "complete",
                        "configuration": c,
                        "fold": f,
                        "seed": seed,
                        "test_subjects_completed": len(fold["test"]),
                        "personal_traces": 2 * len(fold["test"]),
                        "prediction_rows": count,
                        "test_predictions_generated": True,
                        "predictions_sha256": metrics.sha(path / "model_predictions.csv"),
                    }
                    for name, value in [("config.json", config), ("status.json", status)]:
                        (path / name).write_text(json.dumps(value))
        args = SimpleNamespace(
            data_dir=data, results_root=root / "results", prior_results_root=root / "prior"
        )
        return args, manifest_hash, code

    def test_complete125_and_prior25_without_parsing_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            args, manifest_hash, code = self.make_fixture(Path(directory))
            with patch.object(metrics, "MANIFEST", manifest_hash):
                _, _, _, runs, prior = metrics.gate_all(args, metrics.Evidence(), "contract", code)
            self.assertEqual(len(runs), 125)
            self.assertEqual(len(prior), 25)

    def test_original_bundle_claim_cannot_pass_as_portable_run(self):
        with tempfile.TemporaryDirectory() as directory:
            args, manifest_hash, code = self.make_fixture(Path(directory))
            path = args.results_root / "models/SCRATCH_FULL/fold0_seed20261126/config.json"
            config = json.loads(path.read_text())
            config["normalized_code_manifest_sha256"] = metrics.HISTORICAL_CODE_MAP
            path.write_text(json.dumps(config))
            with patch.object(metrics, "MANIFEST", manifest_hash):
                with self.assertRaisesRegex(ValueError, "manifest/source/contract"):
                    metrics.gate_all(args, metrics.Evidence(), "contract", code)

    def test_unfinished_run_and_changed_csv_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args, manifest_hash, code = self.make_fixture(Path(directory))
            path = args.results_root / "models/NO_DIFF/fold4_seed20261130"
            status_path = path / "status.json"
            status = json.loads(status_path.read_text())
            status["status"] = "running"
            status_path.write_text(json.dumps(status))
            with patch.object(metrics, "MANIFEST", manifest_hash):
                with self.assertRaisesRegex(ValueError, "All125"):
                    metrics.gate_all(args, metrics.Evidence(), "contract", code)
                status["status"] = "complete"
                status_path.write_text(json.dumps(status))
                (path / "model_predictions.csv").write_text("changed")
                with self.assertRaisesRegex(ValueError, "CSV changed"):
                    metrics.gate_all(args, metrics.Evidence(), "contract", code)


if __name__ == "__main__":
    unittest.main()
