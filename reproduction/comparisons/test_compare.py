"""Synthetic checks for the registration-paired control comparisons."""

import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "static"))
from compare import POLICY, _file, _source, compare_one
from test_static import build_fixture, digest


def save_control(directory, destination, arm):
    """Write artificial controlled predictions with known MAE shifts in each stage."""
    status = json.loads((directory / "status.json").read_bytes())
    destination.mkdir(parents=True)
    config = {
        "configuration": arm,
        "fold": status["fold"],
        "seed": status["seed"],
        "manifest_sha256": status["manifest_sha256"],
        "source_checkpoint_sha256": _source(arm),
        "source_weights_loaded": True,
    }
    (destination / "config.json").write_text(json.dumps(config), encoding="utf-8")
    target = destination / "model_predictions.csv"
    seed_index = POLICY["seeds"].index(status["seed"])
    with (directory / "predictions.csv").open(newline="") as original:
        with target.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(
                [
                    "subject_id",
                    "window_id",
                    "sbp",
                    "dbp",
                    "ref_sbp",
                    "ref_dbp",
                    "POOLED_sbp",
                    "POOLED_dbp",
                    "POOLED_F_sbp",
                    "POOLED_F_dbp",
                ]
            )
            for row in csv.DictReader(original):
                # The first pair is deliberately distinct, so a wrong bootstrap changes the CI.
                linked = row["id"] in ("synthetic_0", "synthetic_5")
                writer.writerow(
                    [
                        row["id"],
                        row["window"],
                        row["SBP"],
                        row["DBP"],
                        row["carry_SBP"],
                        row["carry_DBP"],
                        126 - seed_index,
                        84,
                        128 if linked else 125,
                        82,
                    ]
                )
    status.pop("checkpoint_sha256")
    status.update(predictions_sha256=digest(target))
    (destination / "status.json").write_text(json.dumps(status), encoding="utf-8")


class ComparisonChecks(unittest.TestCase):
    def test_reject_inside_project(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                compare_one(
                    root, root, "NO_FREQ", Path(__file__).parent, root / "ref", root / "out"
                )

    def test_compare_workflows_and_reject_source_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cohort, cnn, manifest, ref = build_fixture(root)
            arm = "VITALDB_STNN"
            control = root / "control"
            for directory in cnn.iterdir():
                save_control(directory, control / directory.name, arm)
            output = root / "aggregate.json"
            with patch.dict(POLICY, manifest=digest(manifest)):
                summary = compare_one(cohort, cnn, arm, control, ref, output)
                seed = POLICY["seeds"][0]
                with self.assertRaises(AssertionError):
                    _file(control, arm, 0, seed, _source("CNN"))
                # The full encoder replacements originally used the compact CNN layout.
                compact = root / "full"
                leaf = f"fold0_seed{seed}"
                shutil.copytree(cnn / leaf, compact / leaf)
                status = compact / leaf / "status.json"
                report = json.loads(status.read_bytes())
                report["checkpoint_sha256"] = _source("FULL_TCN")
                status.write_text(json.dumps(report), encoding="utf-8")
                _, compact_format = _file(compact, "FULL_TCN", 0, seed, _source("FULL_TCN"))
                self.assertTrue(compact_format)
                with self.assertRaises(AssertionError):
                    _file(compact, "FULL_TCN", 0, seed, _source("FULL_RESNET"))
            self.assertNotIn("synthetic_", output.read_text(encoding="utf-8"))
            self.assertEqual(summary["fits"], 50)
            self.assertEqual(summary["clusters"], 185)
            self.assertEqual(summary["metrics"]["pooled"]["CNN"]["mean"], [2, 1])
            pooled = summary["paired"]["pooled"][arm + "_minus_CNN"]
            np.testing.assert_allclose(pooled["seed_SD"], [np.sqrt(2.5), 0])
            for field in ("difference", "lower", "upper"):
                self.assertEqual(pooled[field], [2, -1])
            personal = summary["paired"]["personal"][arm + "_minus_CNN"]
            np.testing.assert_allclose(personal["difference"], [3 * 185 / 187 - 1, 2])
            draws = np.random.default_rng(20261127).integers(185, size=(2000, 185))
            size = 185 + (draws < 2).sum(axis=1)
            delta = 3 * (1 - 2 * (draws == 0).sum(axis=1) / size) - 1
            low, high = np.quantile(delta, [0.025, 0.975])
            np.testing.assert_allclose(personal["lower"], [low, 2])
            np.testing.assert_allclose(personal["upper"], [high, 2])


if __name__ == "__main__":
    unittest.main()
