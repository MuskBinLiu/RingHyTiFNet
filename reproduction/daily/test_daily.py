"""Generated examples only. No study data or checkpoint required."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from daily_data import METHODS, ROOT, validate_record
from prepare import match_window, prepare, select_calibration
from score import read_person, score, summarize
from train import Store, personalize, pooled_batch, predict, save_predictions, train, train_pooled
import train_static as training


def fixture(folder):
    path = folder / "sample.npz"
    rng = np.random.default_rng(713)
    role = np.array([0] * 6 + [1, 2, 3, 4, -1, -1, -1])
    event = np.array([0] * 6 + [1, 2, 3, 4, 5, 5, 6])
    n = len(role)
    data = dict(
        ppg=rng.uniform(-1, 1, (n, 1000)).astype(np.float32),
        hr=np.full(n, 73.0),
        di=np.tile([34.0, 172.0, 66.0, 66 / 1.72**2, 1.0, 0.0], (n, 1)),
        grade=event.astype(float),
        role=role,
        event=event,
        day=np.maximum(event - 2, 0),
        bp=np.array([[110 + i * 2, 64 + i] for i in event], dtype=float),
    )
    np.savez(path, **data)
    return path, data


class DailyChecks(unittest.TestCase):
    def test_no_substitution(self):
        events = [(t, t + 10, 110, 71) for t in (10, 30, 50, 80, 100, 120)]
        windows = {e: {2: {j: j for j in reversed(range(7))}} for e in events}
        windows[events[3]][1] = {0: 33}
        windows[events[4]] = {1: {7: 4}}
        groups = select_calibration(events[:3], events, [], windows)
        self.assertEqual([r for r, g in groups], events[:5])
        self.assertEqual(groups[3][1], [0, 1, 2, 3, 4])
        self.assertEqual(groups[4][1], [4])
        del windows[events[3]]
        with self.assertRaises(ValueError):
            select_calibration(events[:3], events, [], windows)

    def test_match(self):
        events = [(1, 11, 110, 71), (11, 21, 112, 70)]
        times = np.arange(1000, 21000, 10)
        wave = np.sin(times)

        def matches(i, values, bp=(110, 71)):
            return match_window(events[0], events, times, wave, values, i, bp)

        self.assertTrue(matches(0, wave[:1000]))
        self.assertFalse(matches(1, wave[200:1200]))
        self.assertFalse(matches(0, wave[:1000] + 0.1))
        self.assertFalse(matches(0, wave[:1000], (110, 72)))
        times[300] = times[299]
        self.assertFalse(matches(0, wave[:1000]))

    def test_chronology_and_labels(self):
        with TemporaryDirectory() as tmp:
            path, data = fixture(Path(tmp))
            self.assertEqual([len(g) for g in validate_record(data)], [5, 1, 1, 1, 1])
            store = Store(path, True)
            self.assertTrue(np.isnan(store.data["bp"][store.test]).all())
            self.assertTrue(np.isnan(store.data["grade"][store.test]).all())
            self.assertTrue(np.array_equal(store.data["ppg"][0], data["ppg"][0, ::-1]))
            x, y = store.calibration_pairs("cpu")
            self.assertEqual(len(y), 45)
            self.assertTrue(torch.equal(y[:9], y[9:18]))
            self.assertTrue(torch.equal(x["reference_bp"][::9], y[[0, 5, 6, 7, 8]]))
            self.assertEqual(x["grade"][::9].tolist(), [0, 1, 2, 3, 4])
            data["bp"][-2, 0] += 1
            with self.assertRaises(ValueError):
                validate_record(data)
            data["bp"][-2, 0] -= 1
            data["day"][-3:-1] = data["day"][-4]
            with self.assertRaises(ValueError):
                validate_record(data)

    def test_calibration_residuals_and_csv(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path, _ = fixture(folder)
            store = Store(path, True)

            def fake_predict(model, j, indices, s, device):
                # Each anchor has a different residual.
                pred = np.tile([80 + j, 40 + j], (len(indices), 1))
                if indices == s.test:
                    pred += np.array([[1, 1], [3, 3], [8, 8]])
                return pred

            with patch.object(training, "predict", side_effect=fake_predict):
                values = predict(None, None, None, store, "cpu")
            self.assertEqual(values["carry"][0].tolist(), [118, 68])
            self.assertTrue(np.array_equal(values["bc"], [[115, 67], [117, 69], [122, 74]]))
            dest = folder / "sample.csv"
            save_predictions(dest, store, values)
            errors = read_person(path, dest)
            self.assertEqual(errors.shape, (2, 2, len(METHODS)))
            self.assertEqual(errors[:, 0, METHODS.index("bc")].tolist(), [4, 0])
            with dest.open(newline="") as f:
                rows = list(csv.reader(f))
            with dest.open("a", newline="") as f:
                csv.writer(f).writerow(rows[1])
            with self.assertRaises(ValueError):
                read_person(path, dest)

    def test_user_weight_and_fixed_stratum(self):
        def rows(err):
            x = np.zeros((len(err), 2, len(METHODS)))
            x[:, 0, METHODS.index("carry")] = err
            x[:, 0, METHODS.index("pooled")] = np.array(err) / 2
            return x

        records = [rows([20, 4, 5]), rows([22])]
        overall = summarize(records, 0, "all", 0, np.inf, 21)
        self.assertAlmostEqual(overall["mae"]["carry"], (29 / 3 + 22) / 2)
        high = summarize(records, 0, "20", 20, np.inf, 24)
        self.assertEqual((high["users"], high["readings"]), (2, 2))
        self.assertEqual(
            high["contrasts"]["pooled_minus_carry"], dict(delta=-10.5, ci=[-11.0, -10.0])
        )

    def test_isolation(self):
        for fn, args in [
            (prepare, (ROOT, ROOT)),
            (score, (ROOT, ROOT, ROOT)),
            (train, (ROOT, ROOT, ROOT)),
        ]:
            with self.assertRaises(ValueError):
                fn(*args)

    def test_cpu_updates(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path, data = fixture(folder)
            torch.manual_seed(129)
            torch.set_num_threads(1)
            policy = dict(training.POLICY, pooled_max_epochs=1, personal_max_epochs=1)
            source = training.build_model().eval()
            batch = pooled_batch([path], "cpu")
            model, selection = train_pooled(source, batch, folder / "fit", policy)
            self.assertEqual(selection["best_epoch"], 1)
            store = Store(path, True)
            personal = personalize(model, store, "cpu", policy)
            values = predict(source, model, personal, store, "cpu")
            data["bp"][data["role"] == -1] += 13
            data["grade"][data["role"] == -1] += 2
            np.savez(path, **data)
            other = Store(path, True)
            changed = personalize(model, other, "cpu", policy)
            repeated = predict(source, model, changed, other, "cpu")
            for m in METHODS:
                self.assertTrue(np.array_equal(values[m], repeated[m]))


if __name__ == "__main__":
    unittest.main()
