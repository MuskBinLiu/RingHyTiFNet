import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

import static_metrics as m


def fixture_data():
    truth = np.array([[100.0, 70.0], [105.0, 75.0], [110.0, 80.0], [120.0, 90.0], [90.0, 60.0]])
    reference = np.array([[100.0, 70.0]] * 5)
    return {
        "subject_id": np.array(["A", "A", "A", "A", "B"]),
        "window_id": np.arange(5),
        "truth": truth,
        "ref": reference,
        "calmedian": reference.copy(),
        "features": np.zeros((5, 10)),
        "candidate_id": np.array(["x", "x", "x", "y", "z"]),
        "finger": np.array(["leftindex", "leftindex", "rightindex", "leftindex", "rightindex"]),
        "reference_finger": np.array(["leftindex"] * 4 + ["rightindex"]),
        "position": np.array(["sit", "sit", "lay", "stand", "sit"]),
    }


class StaticMetricsTests(unittest.TestCase):
    def test_group_then_person_weighting_and_paired_sign(self):
        data = fixture_data()
        error = np.repeat(np.array([0.0, 0.0, 0.0, 8.0, 10.0])[:, None], 2, axis=1)
        result = m.error_summary(data, {"PDAF": error, "carry": np.zeros_like(error)}, 200, 7)
        sbp = result["methods"]["PDAF"]["sbp"]
        self.assertAlmostEqual(sbp["window_weighted_mae"], 3.6)
        self.assertAlmostEqual(sbp["subject_balanced_mae"], 6.0)
        self.assertAlmostEqual(sbp["group_then_subject_balanced_mae"], 7.0)
        self.assertAlmostEqual(
            result["paired_differences"]["PDAF_minus_carry"]["sbp"]["group_then_subject_balanced"][
                "difference"
            ],
            7.0,
        )

    def test_error_averaging_not_prediction_ensembling(self):
        data = fixture_data()
        one = data["truth"] + 8.0
        two = data["truth"] - 8.0
        average_loss = (np.abs(one - data["truth"]) + np.abs(two - data["truth"])) / 2
        result = m.error_summary(data, {"PDAF": average_loss}, 50, 7)
        self.assertEqual(result["methods"]["PDAF"]["sbp"]["subject_balanced_mae"], 8.0)
        self.assertEqual(np.abs((one + two) / 2 - data["truth"]).mean(), 0.0)

    def test_zero_delta_ridge_stays_exact_carry(self):
        data = fixture_data()
        data["features"][:, 0] = np.arange(5) * 5
        data["truth"] = data["ref"].copy()
        fitted, _ = m.old.select_ridge(data, fixture_data())
        self.assertEqual(np.count_nonzero(fitted["coefficient"]), 0)
        prediction = m.baseline_predictions({"ridge_fit": fitted}, fixture_data())
        for value in prediction.values():
            np.testing.assert_array_equal(value, fixture_data()["ref"])

    def test_directions_include_zero_predictions_and_nonzero_denominator(self):
        data = fixture_data()
        result = m.direction_classes(data, data["ref"], 0)
        self.assertEqual(result["true_up_windows"], 3)
        self.assertEqual(result["true_down_windows"], 1)
        self.assertEqual(result["true_zero_windows"], 1)
        self.assertEqual(result["majority_direction_fraction"], 0.75)
        self.assertEqual(result["balanced_accuracy"], 0.0)

    def test_all_prespecified_strata_and_subgroups(self):
        data = fixture_data()
        result = m.evaluate(data, {"carry": data["ref"], "PDAF": data["truth"]}, 30, 7)
        self.assertEqual(result["windows"], 5)
        self.assertEqual(result["participants"], 2)
        self.assertEqual(result["candidate_groups"], 3)
        strata = result["methods"]["PDAF"]["sbp"]["stratified_mae"]
        self.assertEqual([s["windows"] for s in strata], [1, 3, 1])
        self.assertEqual(
            sum(result["subgroups"][s]["windows"] for s in ["same_finger", "other_finger"]), 5
        )
        self.assertEqual(
            sum(
                result["subgroups"][s]["windows"]
                for s in ["position_sit", "position_lay", "position_stand"]
            ),
            5,
        )
        self.assertEqual(result["methods"]["carry"]["sbp"]["delta_pooled_correlation"], None)

    def test_duplicate_timestamp_groups_are_valid_but_calibration_overlap_is_not(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "S.npz"
            arrays = {
                "bp": np.array([[120.0, 80.0], [120.0, 80.0], [125.0, 85.0], [126.0, 86.0]]),
                "hr": np.array([60.0, 62.0, 65.0, 66.0]),
                "di": np.ones((4, 6)),
                "window_id": np.arange(4),
                "timestamp": np.array([100, 100, 200, 200]),
                "candidate_id": np.array(["first", "first", "later", "later"]),
                "finger": np.array(["leftindex"] * 3 + ["rightindex"]),
                "position": np.array(["sit", "sit", "stand", "stand"]),
            }
            np.savez(path, **arrays)
            record = {
                "npz": "S.npz",
                "npz_sha256": m.old.digest(path),
                "calibration_indices": [0, 1],
                "evaluation_indices": [2, 3],
                "reference_index": 0,
                "calibration_finger": "leftindex",
            }
            initial = m.load_rows(root, {"S": record}, ["S"], "calibration")
            later = m.load_rows(root, {"S": record}, ["S"])
            self.assertEqual(len(later["truth"]), 2)
            arrays["bp"][2:] += 100
            np.savez(path, **arrays)
            record["npz_sha256"] = m.old.digest(path)
            changed = m.load_rows(root, {"S": record}, ["S"], "calibration")
            for name in initial:
                np.testing.assert_array_equal(initial[name], changed[name])
            arrays["candidate_id"][2] = "first"
            np.savez(path, **arrays)
            record["npz_sha256"] = m.old.digest(path)
            with self.assertRaisesRegex(ValueError, "Candidate shared"):
                m.load_rows(root, {"S": record}, ["S"])

    def test_fit_is_saved_before_test_role_opened(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            root.mkdir()
            manifest = root / "subjects_manifest.json"
            manifest.write_text("{}")
            out = Path(temp) / "fit"
            split = {"train": ["train"], "validation": ["val"], "test": ["test"]}
            called = []

            def loader(root, subjects, identifiers, role="evaluation"):
                called.append((identifiers[0], role))
                data = fixture_data()
                if identifiers == ["train"]:
                    data["truth"] = data["ref"].copy()
                if identifiers == ["test"]:
                    self.assertTrue((out / "baseline_fit.json").is_file())
                    record = json.loads((out / "baseline_fit.json").read_text())
                    self.assertTrue(record["residual_training_target_identically_zero"])
                return data

            args = argparse.Namespace(data_dir=root, fold=0, out_dir=out, bootstrap=10, seed=7)
            with (
                patch.object(m, "load_manifest", return_value=(root, manifest, {}, split)),
                patch.object(m, "load_rows", side_effect=loader),
            ):
                m.fit_command(args)
            self.assertEqual(
                called, [("train", "calibration"), ("val", "evaluation"), ("test", "evaluation")]
            )

    def test_nonfinite_error_and_missing_seed_metric_rejected_or_undefined(self):
        data = fixture_data()
        bad = np.zeros_like(data["truth"])
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid absolute error"):
            m.error_summary(data, {"PDAF": bad}, 10, 7)
        result = m.mean_sd([1.0, None])
        self.assertEqual(result, {"mean": None, "sd": None, "defined_runs": 1})


if __name__ == "__main__":
    unittest.main()
