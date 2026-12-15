"""Disposable scalar-only tests using artificial arrays and random network weights."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
import unittest

import numpy as np

from score import (
    SEEDS,
    baselines,
    cluster_weights,
    external,
    fit_regression,
    losses_by_registration,
    summarize_methods,
)
from fit import predict_registration, train_stages


def synthetic_store(root):
    import train_static as st

    rng = np.random.default_rng(42)
    records = []
    for i in range(5):
        name = "artificial_" + str(i)
        path = root / (name + ".npz")
        n = 6
        ids = np.arange(n)
        groups = ids // 2
        reference = np.array([105.0 + i, 70.0 + i])
        labels = reference[None, :] + groups[:, None] * np.array([5.0, -2.0])
        np.savez(
            path,
            bp=labels,
            candidate_id=groups,
            timestamp=groups,
            window_id=ids,
            finger=np.repeat("L", n),
            position=np.repeat("sit", n),
            grade=np.zeros(n),
            hr=rng.uniform(62.0, 89.0, n),
            ppg=rng.normal(size=(n, 1000)),
            di=np.tile([36.0, 170.0, 64.0, 64 / 1.7**2, 0.0, 1.0], (n, 1)),
        )
        records.append(
            dict(
                id=name,
                npz=path.name,
                npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                calibration_finger="L",
                reference_index=0,
                calibration_indices=[0, 1],
                evaluation_indices=[2, 3, 4, 5],
            )
        )
    names = [r["id"] for r in records]
    split = dict(train=names[:3], validation=names[3:4], test=names[4:])
    return st.StaticStore(root, records, "reverse_time", allowed=names[:4]), split


class ScalarTest(unittest.TestCase):
    def test_regression_and_paired_intervals(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(30, 5))
        ids = np.repeat(np.arange(10), 3)
        beta = rng.normal(size=(5, 2))
        y = x @ beta + np.array([2.0, -4.0])
        est, rank, err = fit_regression(x[:24], y[:24], ids[:24], x[24:])
        np.testing.assert_allclose(est, y[24:], atol=1e-9)
        self.assertEqual(rank, 6)
        self.assertLess(err, 1e-8)
        with self.assertRaises(ValueError):
            fit_regression(np.zeros_like(x), y, ids, x)
        forecasts = {}
        for s in SEEDS:
            for m in ("carry", "direct", "pooled", "personal", "NW_PDA", "NW_PDAF"):
                forecasts[s, m] = y + (1 if m.startswith("NW_") else 3)
        people = np.unique(ids)
        curves = losses_by_registration(dict(subject_id=ids, truth=y), forecasts, people)
        weights = cluster_weights(people, [[0, 1], [2, 3]], 100)
        result = summarize_methods(curves, weights)["paired"]["personal_minus_NW_PDAF"]
        np.testing.assert_allclose(result["paired_cluster_percentiles"], 2.0)
        np.testing.assert_allclose(result["seed_SD"], 0.0, atol=1e-10)

    def test_calibration_only_training_and_zero_residual_ridge(self):
        import torch
        import train_static as st

        torch.manual_seed(17)
        torch.set_num_threads(1)
        with TemporaryDirectory(dir=external(gettempdir())) as tmp:
            root = Path(tmp)
            store, split = synthetic_store(root)
            source = st.nw.NoWaveformModel().eval()
            policy = dict(st.POLICY, personal_max_epochs=1, pooled_max_epochs=1)
            device = torch.device("cpu")
            # Use a training registration to test independence from waveform values.
            subject = split["train"][0]
            a, b, *_ = predict_registration(source, subject, store, device, policy)
            store.get(subject)["ppg"][:] = 1234.0
            c, d, *_ = predict_registration(source, subject, store, device, policy)
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
            self.assertFalse(set(split["test"]) & set(store.cache))
            output = root / "fits"
            output.mkdir()
            result = train_stages(
                source, split, store, device, output, SEEDS[0], lambda **kw: None, policy
            )
            self.assertEqual(result["prediction_rows"], 4)
            selection = json.loads(
                (output / "no_waveform_pooled" / "pooled_selection.json").read_bytes()
            )
            self.assertFalse(selection["test_labels_opened_before_selection"])
            self.assertTrue(
                all(n.startswith("bp_fc.") for n in selection["trainable_parameter_names"])
            )
            with (output / "model_predictions.csv").open() as stream:
                rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 4)
                self.assertTrue({"NW_PDA_sbp", "NW_PDAF_dbp"} <= set(rows[0]))
            train = baselines.load_rows(root, store.records, split["train"], "calibration")
            val = baselines.load_rows(root, store.records, split["validation"])
            fit, _ = baselines.old.select_ridge(train, val)
            test = baselines.load_rows(root, store.records, split["test"])
            matched = baselines.baseline_predictions({"ridge_fit": fit}, test)
            for pred in matched.values():
                np.testing.assert_array_equal(pred, test["ref"])


if __name__ == "__main__":
    unittest.main()
