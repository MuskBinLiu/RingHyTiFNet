import unittest
from state_audit import replay_selection


def history(scores):
    return [{"epoch": i, "score": value} for i, value in enumerate(scores)]


class SelectionTests(unittest.TestCase):
    def test_epoch0_and_earlier_ties(self):
        value = replay_selection(history([3, 3, 4, 5]), "score", 100, 3)
        self.assertEqual(value["best_epoch"], 0)
        self.assertTrue(value["epoch0_selected"])

    def test_best_restored_after_three_stale_epochs(self):
        value = replay_selection(history([9, 8, 2, 3, 2, 4]), "score", 100, 3)
        self.assertEqual(value["best_epoch"], 2)
        self.assertEqual(value["epochs_run"], 5)

    def test_premature_end_or_continuing_past_stop_rejected(self):
        for scores in ([9, 8, 7], [2, 3, 4, 5, 1]):
            with self.assertRaises(ValueError):
                replay_selection(history(scores), "score", 100, 3)

    def test_cap_with_continuous_improvement_is_valid(self):
        value = replay_selection(history([5, 4, 3]), "score", 2, 3)
        self.assertTrue(value["at_cap"])

    def test_missing_epoch0_nonfinite_and_gap_rejected(self):
        for value in (
            [{"epoch": 1, "score": 0}, {"epoch": 2, "score": 1}],
            history([0, float("nan"), 2, 3]),
            [{"epoch": 0, "score": 0}, {"epoch": 2, "score": 1}],
        ):
            with self.assertRaises(ValueError):
                replay_selection(value, "score", 100, 3)


if __name__ == "__main__":
    unittest.main()
