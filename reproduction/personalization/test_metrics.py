"""Toy-only tests of the exploratory aggregate; no real predictions are read."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

import metrics as m


def toy_data():
    return {
        "subject_id": np.asarray(["a", "a", "b"]),
        "window_id": np.asarray([1, 2, 1]),
        "candidate_id": np.asarray([10, 10, 20]),
        "truth": np.asarray([[100.0, 80.0], [100.0, 80.0], [110.0, 85.0]]),
        "ref": np.asarray([[100.0, 80.0], [100.0, 80.0], [105.0, 80.0]]),
    }


class MetricsTest(unittest.TestCase):
    def test_pair_sign_and_participant_weighting(self):
        data = toy_data()
        errors = {method: np.asarray([[2.0, 2.0], [2.0, 2.0], [8.0, 8.0]]) for method in m.METHODS}
        errors["HO_F"] = np.asarray([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]])
        result = m.paired_summary(data, errors, repetitions=2000)
        self.assertAlmostEqual(result["methods"]["HO_F"]["sbp"]["subject_balanced_mae"], 3.0)
        self.assertAlmostEqual(result["methods"]["HO_F"]["sbp"]["window_weighted_mae"], 7.0 / 3)
        self.assertEqual(
            set(result["paired_differences"]), {"HO_F_minus_" + name for name in m.METHODS[1:]}
        )
        for pair in result["paired_differences"].values():
            value = pair["sbp"]["subject_balanced"]
            self.assertAlmostEqual(value["difference"], -2.0)
            self.assertLess(value["ci95"][1], 0.0)

    def test_candidate_mean_prediction_precedes_absolute_error(self):
        data = toy_data()
        predictions = {method: data["truth"].copy() for method in m.METHODS}
        predictions["HO_F"][:2] += np.asarray([[10.0, 10.0], [-10.0, -10.0]])
        grouped, errors = m.collapse_candidates(data, predictions)
        self.assertEqual(len(grouped["truth"]), 2)
        np.testing.assert_array_equal(errors["HO_F"], np.zeros((2, 2)))
        prior_error = np.abs(predictions["HO_F"] - data["truth"])
        window = m.paired_summary(data, {method: prior_error for method in m.METHODS}, 100)
        self.assertEqual(window["methods"]["HO_F"]["sbp"]["group_then_subject_balanced_mae"], 5.0)
        candidate = m.paired_summary(grouped, errors, 100, candidate=True)
        self.assertEqual(
            candidate["methods"]["HO_F"]["sbp"]["participant_balanced_candidate_mean_mae"], 0.0
        )

    def test_candidate_conflicting_truth_rejected(self):
        data = toy_data()
        data["truth"][1, 0] += 1
        with self.assertRaisesRegex(ValueError, "conflicting BP"):
            m.collapse_candidates(data, {name: data["truth"].copy() for name in m.METHODS})

    def test_seed_errors_cannot_cancel_as_prediction_ensemble(self):
        truth = np.asarray([[100.0, 80.0]])
        accumulator = None
        for offset in (10.0, -10.0):
            prediction = truth + offset
            errors = {method: np.abs(prediction - truth) for method in m.METHODS}
            accumulator = m.average_absolute_errors(accumulator, errors, 2)
        np.testing.assert_array_equal(accumulator["HO_F"], [[10.0, 10.0]])
        self.assertEqual(
            m.mean_sd([1.0, 3.0]), {"mean": 2.0, "sd": np.sqrt(2.0), "defined_runs": 2}
        )

    def test_all_25_runs_required_and_seed_substitution_rejected(self):
        folders = [Path(f"fold{fold}_seed{seed}") for fold in m.FOLDS for seed in m.SEEDS]
        m.check_run_directories(folders)
        with self.assertRaisesRegex(ValueError, "Exactly 25"):
            m.check_run_directories(folders[:-1])
        with self.assertRaisesRegex(ValueError, "Exactly 25"):
            m.check_run_directories(folders[:-1] + [folders[0]])
        with self.assertRaisesRegex(ValueError, "Exactly 25"):
            m.check_run_directories(folders[:-1] + [Path("fold4_seed20261131")])

    def test_same_seed_keys_truth_and_reference_required(self):
        canonical = toy_data()
        for key in ("window_id", "subject_id", "truth", "ref", "candidate_id"):
            data = {name: value.copy() for name, value in canonical.items()}
            if data[key].dtype.kind in "US":
                data[key][0] = "z"
            else:
                data[key].flat[0] += 1
            with self.assertRaisesRegex(ValueError, "differ across seeds"):
                m.check_same_data(data, canonical)
        m.check_same_data(canonical, canonical)

    def test_oof_duplicates_and_missing_participant_rejected(self):
        ids, windows, candidates = [], [], []
        for i in range(184):
            number = 24 if i < 136 else 23
            groups = 4 if i < 111 else 3
            ids.extend([f"p{i:03}"] * number)
            windows.extend(range(number))
            candidates.extend(j % groups for j in range(number))
        data = {
            "subject_id": np.asarray(ids),
            "window_id": np.asarray(windows),
            "candidate_id": np.asarray(candidates),
            "truth": np.zeros((4368, 2)),
        }
        people = set(ids)
        m.check_oof(data, people, people)
        with self.assertRaisesRegex(ValueError, "participants missing"):
            m.check_oof(data, set(sorted(people)[1:]), people)
        data["window_id"][1] = data["window_id"][0]
        with self.assertRaisesRegex(ValueError, "Duplicate OOF"):
            m.check_oof(data, people, people)

    def test_input_mutation_and_output_overwrite_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            m.write_json(path, {"a": 1})
            evidence = m.Evidence()
            self.assertEqual(evidence.read(path), {"a": 1})
            with self.assertRaises(FileExistsError):
                m.write_json(path, {"a": 2})
            path.write_text('{"a":2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "input changed"):
                evidence.verify_unchanged()


if __name__ == "__main__":
    unittest.main()
