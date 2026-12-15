"""Generated CPU fixtures for terminal selection, matching and failure cases."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from terminal import POLICY, ROOT, inputs, sha
from head_tuning.fit import fit, heads
from head_tuning.score import compare
from test_static import build_fixture


def selected(directory, model=None):
    pooled = directory / "pooled"
    pooled.mkdir()
    state = pooled / "pooled_selected_state.pt"
    if model is None:
        state.write_bytes(directory.name.encode())
    else:
        heads.runtime().torch.save(model.state_dict(), state)
    digest = sha(state)
    (pooled / "pooled_selection.json").write_text(
        json.dumps({"selected_state_sha256": digest}), encoding="utf-8"
    )
    return digest


def build_predictions(results, root):
    for directory in results.iterdir():
        target = root / directory.name
        target.mkdir(parents=True)
        status = json.loads((directory / "status.json").read_bytes())
        source = selected(directory)
        offset = POLICY["seeds"].index(status["seed"])
        path = target / "model_predictions.csv"
        with (
            (directory / "predictions.csv").open(newline="") as src,
            path.open("w", newline="") as out,
        ):
            writer = csv.writer(out)
            writer.writerow(
                [
                    "subject_id",
                    "window_id",
                    "sbp",
                    "dbp",
                    "ref_sbp",
                    "ref_dbp",
                    "HO_F_sbp",
                    "HO_F_dbp",
                ]
            )
            for n, row in enumerate(csv.DictReader(src), 1):
                writer.writerow(
                    [
                        row["id"],
                        row["window"],
                        row["SBP"],
                        row["DBP"],
                        row["carry_SBP"],
                        row["carry_DBP"],
                        float(row["SBP"]) + offset,
                        row["DBP"],
                    ]
                )
        status.update(
            predictions_sha256=sha(path),
            checkpoint_sha256=source,
            max_pooled_replay_difference=0.0,
            prediction_rows=n,
        )
        (target / "status.json").write_text(json.dumps(status), encoding="utf-8")


class TerminalTests(unittest.TestCase):
    def test_paired_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort, results, manifest, link = build_fixture(root)
            ho = root / "heads"
            build_predictions(results, ho)
            with patch.dict(POLICY, manifest=sha(manifest)):
                result = compare(cohort, link, results, ho, root / "metrics.json")
                self.assertEqual(result["clusters"], 185)
                self.assertNotIn("synthetic_", json.dumps(result))
                for unit in ("group", "window"):
                    scores = result["analyses"]["HEADS"][unit]["HO_F"]
                    self.assertEqual(scores["absolute"]["mean"], [2.0, 0.0])
                    np.testing.assert_allclose(scores["absolute"]["seed_SD"], [np.sqrt(2.5), 0])
                    delta = scores["minus_CNN_personal"]
                    self.assertEqual(delta["paired_cluster_percentiles"], [[1, 0], [1, 0]])
                for dest in (ROOT / "out", ho / "new", results / "new", root / "metrics.json"):
                    with self.assertRaises(ValueError):
                        inputs(cohort, link, results, dest, ho)
                folder = ho / f"fold0_seed{POLICY['seeds'][0]}"
                status = json.loads((folder / "status.json").read_bytes())
                for field, value in (
                    ("max_pooled_replay_difference", 1e-4),
                    ("checkpoint_sha256", "invalid"),
                    ("prediction_rows", 0),
                ):
                    (folder / "status.json").write_text(json.dumps({**status, field: value}))
                    with self.assertRaises(AssertionError):
                        compare(cohort, link, results, ho, root / "bad.json")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for preflight")
    def test_full_cpu_preflight(self):
        rt = heads.load_runtime(ROOT / "core")
        rt.torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort, results, manifest, link = build_fixture(root)
            data = json.loads(manifest.read_bytes())
            subject = data["folds"][0]["train"][0]
            record = next(r for r in data["subjects"] if r["id"] == subject)
            path = cohort / record["npz"]
            with np.load(path, allow_pickle=False) as stored:
                arrays = dict(stored)
            n = len(arrays["bp"])
            np.savez(
                path,
                **arrays,
                timestamp=arrays["candidate_id"] + 1,
                ppg=np.random.default_rng(5).normal(size=(n, 1000)).astype("float32"),
                hr=np.full(n, 70.0),
                grade=np.ones(n),
                di=np.tile([32, 172, 64, 64 / 1.72**2, 0, 1], (n, 1)),
                position=np.full(n, "sit"),
                finger=np.full(n, "index"),
            )
            record["npz_sha256"] = sha(path)
            manifest.write_text(json.dumps(data), encoding="utf-8")
            seed = POLICY["seeds"][0]
            directory = results / f"fold0_seed{seed}"
            selected(directory, rt.st.build_model())
            status = directory / "status.json"
            state = json.loads(status.read_bytes())
            state["manifest_sha256"] = sha(manifest)
            status.write_text(json.dumps(state))
            out = root / "test"
            with patch.dict(POLICY, manifest=sha(manifest)):
                fit(cohort, link, results, out, 0, seed, verify_only=True)
            info = json.loads((out / "verification.json").read_bytes())
            self.assertEqual(info["updated_parameters"], 1110)
            self.assertFalse(info["test_subject_data_opened"])
            self.assertTrue(info["future_labels_do_not_change_selection_or_predictions"])
            self.assertFalse((out / "model_predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
