"""Generated fixtures for the six-condition analysis. No clinical inputs are needed."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from study import POLICY, source_digest
from compare_methods import METHODS, _fit, compare_methods
from test_static import build_fixture, digest
from train import predict_registration


def artificial_fits(root, legacy):
    """Represent the same generated cohort in both supported six-condition layouts."""
    for directory in legacy.iterdir():
        status = json.loads((directory / "status.json").read_bytes())
        with (directory / "predictions.csv").open(newline="") as stream:
            rows = list(csv.reader(stream))
        seed_index = POLICY["seeds"].index(status["seed"])
        for source in ("fresh", "archived"):
            out = root / source / directory.name
            out.mkdir(parents=True)
            config = dict(
                checkpoint_sha256=source_digest(source),
                checkpoint_key="ema",
                waveform_transform="reverse_time",
                manifest_sha256=status["manifest_sha256"],
                fold=status["fold"],
                seed=status["seed"],
            )
            summary = dict(status)
            if source == "fresh":
                config.update(
                    POLICY["training_policy"], methods=list(METHODS[1:]), verify_only=False
                )
                (out / "config.json").write_text(json.dumps(config), encoding="utf-8")
                target = out / "model_predictions.csv"
                headings = ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"]
                headings.extend(m + "_" + b for m in METHODS[1:] for b in ("sbp", "dbp"))
                summary = {k: status[k] for k in ("fold", "seed", "status")}
            else:
                summary.update(
                    config,
                    source=source,
                    methods=list(METHODS),
                    training_policy=POLICY["training_policy"],
                )
                target = out / "predictions.csv"
                headings = rows[0] + ["PF_SBP", "PF_DBP", "BC_SBP", "BC_DBP"]
            with target.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headings)
                for row in rows[1:]:
                    # The first linked pair has a different PF error to exercise cluster weighting.
                    pf = [128, 84] if row[0] in ("synthetic_0", "synthetic_5") else [125, 83]
                    if source == "fresh":
                        writer.writerow([*row[:2], *row[3:7], 123, 81, *row[7:9], *pf, *row[9:]])
                    else:
                        adjusted = [*row[:9], 126 - seed_index, 83, *row[11:]]
                        writer.writerow([*adjusted, *pf, 123 - seed_index, 81])
            summary.update(predictions_sha256=digest(target))
            (out / "status.json").write_text(json.dumps(summary), encoding="utf-8")


class MethodComparisonChecks(unittest.TestCase):
    def test_sources_and_directories_are_distinct(self):
        self.assertNotEqual(source_digest("fresh"), source_digest("archived"))
        with self.assertRaises(ValueError):
            source_digest("arbitrary")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for first, other in ((root, root), (Path(__file__).parent, root)):
                with self.assertRaises(ValueError):
                    compare_methods(
                        root, first, other, root.parent / "unused", link_digest=root / "digest"
                    )

    def test_two_formats_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, legacy, mf, ref = build_fixture(root)
            artificial_fits(root, legacy)
            output = root / "method_comparison.json"
            with patch.dict(POLICY, manifest=digest(mf)):
                compare_methods(
                    data, root / "fresh", root / "archived", output, link_digest=ref, legacy=legacy
                )
                with self.assertRaises(AssertionError):
                    _fit(root / "fresh", "archived", 0, POLICY["seeds"][0], False)
            result = json.loads(output.read_bytes())
            self.assertNotIn("synthetic_", output.read_text(encoding="utf-8"))
            self.assertTrue(result["four_condition_replay_verified"])
            self.assertEqual(result["fits_per_source"], 25)
            self.assertEqual(result["resampling_clusters"], 185)
            self.assertEqual(len(result["cross_source_differences"]), 36)
            for source in ("fresh", "archived"):
                self.assertEqual(tuple(result[source]["results"]), METHODS)
                self.assertEqual(len(result[source]["paired_differences"]), 15)
                self.assertEqual(result[source]["results"]["carry"]["mean_SBP_DBP"], [8, 4])
            self.assertEqual(result["fresh"]["results"]["BC"]["mean_SBP_DBP"], [5, 3])
            delta = result["cross_source_differences"]["fresh BC minus archived BC"]
            np.testing.assert_allclose(delta["seed_SD_SBP_DBP"], [np.sqrt(2.5), 0])
            for key in ("mean_SBP_DBP", "CI95_low_SBP_DBP", "CI95_high_SBP_DBP"):
                self.assertEqual(delta[key], [-2, 0])
            contrast = result["fresh"]["paired_differences"]["PF minus carry"]
            estimate = np.array([3, 1]) * 185 / 187 - [8, 4]
            np.testing.assert_allclose(contrast["mean_SBP_DBP"], estimate)
            # The first cluster contributes two zero-PF-error registrations per draw.
            draws = np.random.default_rng(20261127).integers(185, size=(2000, 185))
            denom = 185 + (draws < 2).sum(axis=1)
            proportion = 1 - 2 * (draws == 0).sum(axis=1) / denom
            expected = np.quantile(proportion[:, None] * [3, 1] - [8, 4], [0.025, 0.975], axis=0)
            np.testing.assert_allclose(contrast["CI95_low_SBP_DBP"], expected[0])
            np.testing.assert_allclose(contrast["CI95_high_SBP_DBP"], expected[1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for model updates")
    def test_personal_branches_start_separately_and_bc_uses_pooled_reference(self):
        import torch
        import train_static as st
        from test_static_training import StaticTrainingContracts

        # Reuse the same generated waveforms and small CPU model as the core tests.
        test = StaticTrainingContracts()
        test.setUp()
        self.addCleanup(test.tearDown)
        source = test.model
        pooled, _ = st.train_pooled(
            source,
            test.split,
            test.store,
            test.device,
            test.root / "fit",
            1,
            lambda **fields: None,
            policy=test.policy,
        )
        person = test.split["test"][0]
        test.store.allowed.add(person)
        with torch.no_grad():
            pooled.bp_fc.bias.add_(1.0)  # Ensure the two starting states differ.
        source_before, pooled_before = map(st.full.state_digest, (source, pooled))
        estimates, states, _ = predict_registration(
            source, pooled, person, test.store, test.device, settings=test.policy
        )
        record = test.store.records[person]
        idx, ref = record["evaluation_indices"], record["reference_index"]
        at_ref = st.predict(pooled, person, [ref], test.store, test.device)[0]
        np.testing.assert_array_equal(
            estimates["BC"], estimates["pooled"] + estimates["carry"] - at_ref
        )
        for key, start in (("PF", source), ("personal", pooled)):
            fit, _ = st.personalized(start, person, test.store, test.device, test.policy)
            expected = st.predict(fit, person, idx, test.store, test.device)
            np.testing.assert_array_equal(estimates[key], expected)
            self.assertTrue(states[key])
        self.assertEqual(st.full.state_digest(source), source_before)
        self.assertEqual(st.full.state_digest(pooled), pooled_before)
        test.store.get(person)["bp"][idx] += 1000
        repeated, _, _ = predict_registration(
            source, pooled, person, test.store, test.device, settings=test.policy
        )
        for key in estimates:
            np.testing.assert_array_equal(estimates[key], repeated[key])


if __name__ == "__main__":
    unittest.main()
