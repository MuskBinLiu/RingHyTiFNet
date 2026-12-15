import unittest
import numpy as np
from numerical import collapse, summarize_losses, pairs, METHODS


class NumericalTests(unittest.TestCase):
    def data(self):
        return {
            "subject_id": np.repeat(["a", "b"], [2, 4]),
            "candidate_id": np.array([1, 1, 2, 2, 3, 3]),
            "truth": np.ones((6, 2)) * 100,
            "ref": np.ones((6, 2)) * 100,
        }

    def test_candidate_prediction_order_and_no_ensemble(self):
        data = self.data()
        prediction = {"A": data["truth"] + np.array([[10], [-10], [3], [-3], [4], [-4]])}
        unit, p = collapse(data, prediction)
        self.assertTrue(np.array_equal(p["A"], unit["truth"]))
        seed_preds = [
            {"A": data["truth"] + delta, "B": data["truth"]} for delta in [-10, 10, -10, 10, 0]
        ]
        result, _ = summarize_losses(data, seed_preds, [("A", "B")], repetitions=30)
        self.assertEqual(result["methods"]["A"]["sbp"]["subject_balanced_mae"], 8)
        self.assertEqual(
            result["paired_differences"]["A_minus_B"]["sbp"]["subject_balanced"]["ci95"], [8, 8]
        )

    def test_person_weighting_and_pair_sign(self):
        data = self.data()
        p = {"A": data["truth"] + np.array([[0], [0], [10], [10], [10], [10]]), "B": data["truth"]}
        result, _ = summarize_losses(data, [p] * 5, [("A", "B")], repetitions=30)
        self.assertEqual(result["methods"]["A"]["sbp"]["subject_balanced_mae"], 5)
        self.assertAlmostEqual(result["methods"]["A"]["sbp"]["window_weighted_mae"], 20 / 3)
        self.assertEqual(
            result["paired_differences"]["A_minus_B"]["sbp"]["subject_balanced"]["difference"], 5
        )

    def test_all_planned_pairs_exist_and_missing_seed_fails(self):
        self.assertEqual(len(METHODS), 31)
        self.assertTrue(all(a in METHODS and b in METHODS for a, b in pairs()))
        data = self.data()
        p = {"A": data["truth"]}
        with self.assertRaises(ValueError):
            summarize_losses(data, [p] * 4, [])

    def test_conflicting_candidate_labels_fail(self):
        data = self.data()
        data["truth"][1, 0] = 101
        with self.assertRaises(ValueError):
            collapse(data, {"A": data["truth"]})


if __name__ == "__main__":
    unittest.main()
