import unittest
from render_tex import render, paired, method_label


class TexTests(unittest.TestCase):
    def test_incomplete_results_rejected(self):
        with self.assertRaises(ValueError):
            render({"status": "running"}, [])

    def test_reverse_pair_swaps_and_negates_interval(self):
        pair = {
            bp: {"participant_balanced_candidate_mean": {"difference": 2.0, "ci95": [1.0, 4.0]}}
            for bp in ("sbp", "dbp")
        }
        data = {"candidate_prediction_mean_analysis": {"paired_differences": {"A_minus_B": pair}}}
        text = paired(data, "B", "A")
        self.assertEqual(text.count("-2.000 (95\\% CI -4.000 to -1.000)"), 2)
        self.assertEqual(method_label("SCRATCH_TCN_POOLED_F"), "ST: pooled+F")


if __name__ == "__main__":
    unittest.main()
