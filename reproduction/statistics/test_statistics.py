"""Substantive numerical/aggregation tests; synthetic fixtures, no private data."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from statistics_core import (
    anova_components,
    sufficient_stats,
    repeated_loa,
    static_candidates,
    dynamic_blocks,
    analyze_units,
)
from evidence import (
    Evidence,
    read_predictions,
    gate_runs,
    SEEDS,
    STATIC_MANIFEST,
    STATIC_CONTRACT,
    SOURCE,
    sha,
)


class StatisticsTests(unittest.TestCase):
    def test_original_2007_table2_unequal_repeats(self):
        # Reconstruct sufficient stats with the exact Table2 count moments and SS.
        counts = np.array([4.0] * 6 + [6.0] * 6)
        bias = 0.6021667
        a = np.sqrt(46.2999416 / 40)
        means = bias + np.array([-a] * 6 + [2 * a / 3] * 6)
        sums = counts * means
        squares = sums**2 / counts + 8.19427323 / 12
        r = anova_components(counts, sums, squares)
        self.assertAlmostEqual(r["effective_repeat_count"], 4.9818182, places=6)
        self.assertAlmostEqual(r["within_variance"], 0.170714026, places=8)
        self.assertAlmostEqual(r["between_variance"], 0.81062203, places=7)
        self.assertAlmostEqual(r["total_sd"], 0.99062408, places=7)
        self.assertAlmostEqual(r["lower_loa"], -1.3394565, places=6)
        self.assertAlmostEqual(r["upper_loa"], 2.5437899, places=6)

    def test_vectorized_bootstrap_duplicates_are_new_clusters(self):
        e = np.array([1.0, 3.0, 7.0, 7.0, 8.0, 12.0, 14.0])
        people = np.array(["a", "a", "b", "b", "c", "c", "c"])
        stats = sufficient_stats(e, people)
        draws = np.array([[0, 0, 2], [1, 2, 2]])
        _, boot = repeated_loa(e, people, draws)
        for j, draw in enumerate(draws):
            values, labels = [], []
            for copy, person in enumerate(np.unique(people)[draw]):
                part = e[people == person]
                values.extend(part)
                labels.extend([copy] * len(part))
            direct = anova_components(*sufficient_stats(np.array(values), np.array(labels)))
            for key in direct:
                self.assertAlmostEqual(float(boot[key][j]), float(direct[key]), places=12)
        self.assertEqual(len(stats[0]), 3)

    def test_group_prediction_mean_before_absolute_error(self):
        data = {
            "subject_id": np.array(["a", "a", "b", "b"]),
            "candidate_id": np.array(["1", "1", "2", "2"]),
            "truth": np.ones((4, 2)) * 100,
            "ref": np.ones((4, 2)) * 100,
            "timestamp": np.array([1.0, 1.0, 2.0, 2.0]),
        }
        pred = {"PDAF": data["truth"] + np.array([[10.0], [-10.0], [3.0], [-3.0]])}
        unit, prediction, _ = static_candidates(data, pred)
        self.assertTrue(np.array_equal(prediction["PDAF"], unit["truth"]))
        self.assertAlmostEqual(float(np.abs(pred["PDAF"] - data["truth"]).mean()), 6.5)
        data["truth"][1, 0] += 1
        with self.assertRaisesRegex(ValueError, "conflicting BP"):
            static_candidates(data, pred)

    def test_real_intervals_exclude_cross_boundary_windows(self):
        ts = np.array([30000.0, 35000.0, 50000.0, 55000.0, 60000.0, 80000.0, 85000.0, 90000.0])
        data = {
            "subject_id": np.repeat("a", len(ts)),
            "timestamp": ts,
            "block_anchor": np.repeat(30000.0, len(ts)),
            "truth": np.column_stack((ts / 1000, ts / 1000)),
            "ref": np.ones((len(ts), 2)),
        }
        unit, pred, coverage = dynamic_blocks(data, {"PDAF": data["truth"] + 2}, 10000, 30000)
        self.assertEqual(coverage["windows_excluded_crossing_boundary"], 2)  # 55k and85k
        self.assertEqual(coverage["windows_included"], 6)
        self.assertEqual(unit["windows_per_unit"].tolist(), [3, 2, 1])
        self.assertTrue(np.all(pred["PDAF"] - unit["truth"] == 2))
        self.assertGreaterEqual(coverage["minimum_adjacent_signal_support_gap_raw_units"], 0)

    def test_no_prediction_ensemble_across_five_seeds(self):
        people = np.repeat(["a", "b", "c"], 2)
        data = {"subject_id": people, "truth": np.ones((6, 2)) * 100, "order": np.tile([0, 1], 3)}
        predictions = []
        for delta in [-10, 10, -10, 10, 0]:
            predictions.append(
                {
                    "PDAF": data["truth"] + delta,
                    "carry": data["truth"].copy(),
                    "BC": data["truth"] + delta,
                    "PDA": data["truth"] + delta,
                    "NW_PDAF": data["truth"].copy(),
                }
            )
        report, private = analyze_units(data, predictions, repetitions=40)
        self.assertEqual(report["methods"]["PDAF"]["sbp"]["participant_balanced_mae"]["mean"], 8)
        self.assertTrue(np.all(private["person_mae"]["PDAF"] == 8))
        self.assertEqual(
            report["paired_differences"]["PDAF_minus_carry"]["sbp"]["participant_balanced_mae"][
                "ci95"
            ],
            [8, 8],
        )
        self.assertTrue(np.all(np.mean([p["PDAF"] for p in predictions], axis=0) == data["truth"]))

    def test_negative_component_is_explicitly_truncated(self):
        e = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
        people = np.repeat(["a", "b", "c"], 2)
        point, _ = repeated_loa(e, people, np.array([[0, 1, 2], [0, 0, 1]]))
        self.assertTrue(point["between_variance_at_boundary"])
        self.assertLess(point["raw_between_variance"], 0)
        self.assertEqual(point["between_variance"], 0)
        self.assertAlmostEqual(point["within_variance"], 2)

    def test_singleton_clusters_cannot_estimate_within_variance(self):
        with self.assertRaisesRegex(ValueError, "require repeats"):
            anova_components(np.ones(3), np.arange(3.0), np.arange(3.0) ** 2)

    def test_participant_equal_weight_vs_unequal_units(self):
        ids = np.array(["a", "a", "b", "b", "b", "b"])
        data = {"subject_id": ids, "truth": np.zeros((6, 2)), "order": np.arange(6)}
        p = {"PDAF": np.array([[0.0, 0.0]] * 2 + [[10.0, 10.0]] * 4), "carry": np.zeros((6, 2))}
        report, _ = analyze_units(data, [p] * 5, repetitions=20)
        entry = report["methods"]["PDAF"]["sbp"]
        self.assertEqual(entry["participant_balanced_mae"]["mean"], 5)
        self.assertAlmostEqual(entry["unit_weighted_mae"]["mean"], 20 / 3)
        self.assertAlmostEqual(
            entry["seedwise_repeated_measure_loa_summary"]["bias"]["mean"], 20 / 3
        )

    def test_csv_key_truth_and_hash_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pred.csv"
            data = {
                "subject_id": np.array(["a", "a"]),
                "window_id": np.array([0, 1]),
                "truth": np.array([[120.0, 80.0], [121.0, 81.0]]),
                "ref": np.array([[120.0, 80.0], [120.0, 80.0]]),
            }
            fields = [
                "subject_id",
                "window_id",
                "sbp",
                "dbp",
                "ref_sbp",
                "ref_dbp",
                "PDAF_sbp",
                "PDAF_dbp",
            ]

            def write(rows):
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    writer.writerows(rows)

            rows = [["a", 1, 121, 81, 120, 80, 122, 82], ["a", 0, 120, 80, 120, 80, 123, 83]]
            write(rows)
            audit = Evidence()
            ix, p = read_predictions(path, data, ["a"], {"PDAF": "PDAF"}, audit)
            self.assertEqual(p["PDAF"][:, 0].tolist(), [123, 122])
            rows[0][2] = 125
            write(rows)
            with self.assertRaisesRegex(ValueError, "truth/reference"):
                read_predictions(path, data, ["a"], {"PDAF": "PDAF"}, audit)
            with self.assertRaisesRegex(ValueError, "changed"):
                audit.finish()
            rows[0] = rows[1]
            write(rows)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_predictions(path, data, ["a"], {"PDAF": "PDAF"}, Evidence())

    def test_all25_status_gate_rejects_missing_or_unfinished_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folds = {fold: {"test": [f"person{fold}"]} for fold in range(5)}
            for fold in range(5):
                for seed in SEEDS:
                    path = root / "models" / f"fold{fold}_seed{seed}"
                    path.mkdir(parents=True)
                    (path / "model_predictions.csv").write_text("not read by gate\n")
                    config = {
                        "fold": fold,
                        "seed": seed,
                        "manifest_sha256": STATIC_MANIFEST,
                        "checkpoint_sha256": SOURCE,
                        "pooled_targets": "calibration_indices of train subjects only",
                        "contract_sha256": STATIC_CONTRACT,
                    }
                    status = {
                        "status": "complete",
                        "fold": fold,
                        "seed": seed,
                        "test_subjects_completed": 1,
                        "predictions_sha256": sha(path / "model_predictions.csv"),
                    }
                    for name, value in [("config.json", config), ("status.json", status)]:
                        (path / name).write_text(json.dumps(value))
            self.assertEqual(len(gate_runs(root, "static", STATIC_MANIFEST, folds, Evidence())), 25)
            last = root / "models" / f"fold4_seed{SEEDS[-1]}" / "status.json"
            status["status"] = "running"
            last.write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                gate_runs(root, "static", STATIC_MANIFEST, folds, Evidence())
            last.parent.rename(last.parent.with_name("missing_run"))
            with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
                gate_runs(root, "static", STATIC_MANIFEST, folds, Evidence())


if __name__ == "__main__":
    unittest.main()
