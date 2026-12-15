"""Generated fixtures. No observation, checkpoint or study alias is distributed."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

import dynamic_bp as dynamic
import static_bp as static
from tracking_common import SEEDS, change_stats, evidence, publish_local
from paired_tracking import metrics, moments
from statistics_core import anova_components, sufficient_stats, dynamic_blocks


class TrackingTests(unittest.TestCase):
    def test_separate_scalar_and_combined_control_layouts(self):
        """Identical control inputs in both layouts must give the same tracking arrays."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results, controls, scalar = (root / k for k in ("cnn", "controls", "scalar"))
            manifest = {"folds": [{"fold": 0, "test": ["toy"]}]}
            data = dict(
                subject_id=np.array(["toy"]),
                window_id=np.array([1]),
                candidate_id=np.array(["g"]),
                truth=np.array([[117.0, 70.0]]),
                ref=np.array([[110.0, 67.0]]),
            )

            def write(folder, seed, methods, primary=False):
                run = folder / f"fold0_seed{seed}"
                run.mkdir(parents=True)
                config = dict(
                    fold=0,
                    seed=seed,
                    manifest_sha256=static.POLICY["manifest"],
                    checkpoint_sha256=static.POLICY["checkpoint"],
                    checkpoint_key="ema",
                    waveform_transform="reverse_time",
                    training_policy=static.POLICY["training_policy"],
                    methods=methods,
                    verify_only=False,
                )
                if primary:
                    path = run / "predictions.csv"
                    fields = ["id", "window", "group", "SBP", "DBP", "carry_SBP", "carry_DBP"]
                    values = ["toy", 1, "g", 117, 70, 110, 67]
                    bps = ("SBP", "DBP")
                else:
                    path = run / "model_predictions.csv"
                    fields = ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"]
                    values = ["toy", 1, 117, 70, 110, 67]
                    bps = ("sbp", "dbp")
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields + [m + "_" + b for m in methods for b in bps])
                    writer.writerow(values + [115.0, 69.0] * len(methods))
                (run / "config.json").write_text(json.dumps(config))
                config.update(status="complete", predictions_sha256=evidence.sha(path))
                (run / "status.json").write_text(json.dumps(config))

            for seed in SEEDS:
                write(results, seed, ["direct", "pooled", "personal", "BC"], True)
                write(scalar, seed, ["NW_PDA", "NW_PDAF"])
                for arm, columns in static.CONTROLS.items():
                    write(controls / arm, seed, list(columns.values()))
            inputs = static.StudyInputs(results, controls, scalar)
            combined = static.read_fits(data, manifest, results, controls, inputs)
            separate = static.read_fits(data, manifest, results, controls, inputs, scalar)
            for first, second in zip(combined, separate):
                self.assertEqual(set(first), set(second))
                for method in first:
                    np.testing.assert_array_equal(first[method], second[method])
            inputs.finish()
            cfg = scalar / f"fold0_seed{SEEDS[0]}" / "config.json"
            bad = json.loads(cfg.read_bytes())
            bad["checkpoint_sha256"] = "wrong"
            cfg.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                static.read_fits(data, manifest, results, controls, inputs, scalar)
            legacy = controls / "FRESH" / f"fold0_seed{SEEDS[0]}" / "model_predictions.csv"
            legacy.write_text("changed")
            with self.assertRaises(ValueError):
                static.read_fits(
                    data, manifest, results, controls, static.StudyInputs(results, controls)
                )

    def test_identical_link_multiplicity_and_repeated_loa(self):
        people = list("ABCD")
        weights = static.cluster_weights(people, [["B", "D"]], 120)
        np.testing.assert_array_equal(weights[:, 1], weights[:, 3])
        ids = np.repeat(people, [2, 3, 4, 5])
        errors = np.arange(len(ids)) ** 2 / 8
        output = static.agreement(errors, ids, weights)
        n, s, q = sufficient_stats(errors, ids)
        views = [np.repeat(np.arange(len(people)), w) for w in weights]
        for k in ("bias", "lower_loa", "upper_loa"):
            values = [anova_components(n[i], s[i], q[i])[k] for i in views]
            self.assertAlmostEqual(output[k], values[0])
            np.testing.assert_allclose(output["ci95"][k], np.percentile(values[1:], [2.5, 97.5]))

    def test_strata_and_moments(self):
        x = np.array([0, 5, -10, 20, -4, 11])
        y = np.array([1, 6, 8, -12, -1, 3])
        idx = np.repeat([0, 1], 3)
        data = dict(truth=x[:, None], ref=np.zeros((6, 1)), subject_id=idx)
        out = change_stats(data, y[:, None], 0)
        self.assertEqual([out[k]["n"] for k in ("lt5", "5to10", "gt10")], [2, 2, 2])
        self.assertEqual(out["eligible_nonzero"], 5)
        self.assertEqual(out["nonzero_direction_agreement"], 0.6)
        answer = metrics(np.ones((1, 2)), moments(idx, x, y))
        np.testing.assert_allclose(answer[0], [out["pooled_r"], out["centered_r"], 60])
        self.assertIsNone(change_stats(data, data["ref"], 0)["pooled_r"])

    def test_dynamic_seeds_independent_and_no_activity_filter(self):
        t = np.tile([30000, 40000, 50000, 75000], 100)
        measured = np.tile([1.0, 2.0, 3.0, 4.0], 100)
        data = dict(
            timestamp=t,
            subject_id=np.repeat(np.arange(100), 4),
            truth=np.stack([measured, measured], axis=1),
        )
        # Four rising fits and one falling fit. The gap to the last point is not a step.
        pred = [{"PDAF": data["truth"] * factor} for factor in (1, 1, 1, 1, -1)]
        result = dynamic.all_activity(data, pred)
        for k in ("sbp", "dbp"):
            self.assertAlmostEqual(result[k]["within_person_pearson_r"]["mean"], 0.6)
            self.assertAlmostEqual(result[k]["predicted_high_minus_low_mmHg"]["mean"], 1.2)
            self.assertAlmostEqual(result[k]["direction_agreement_10s"]["mean"], 0.8)
            self.assertEqual(result[k]["nonzero_10s_changes"], 200)

    def test_boundary_window_and_order_of_averaging(self):
        truth = np.array([[1, 8], [3, 10], [700, 800], [7, 11]], dtype=float)
        pred = truth + np.array([[2, 1], [-2, -1], [100, 100], [1, 1]])
        raw = dict(
            truth=truth,
            subject_id=np.zeros(4),
            timestamp=np.array([30000, 40000, 55000, 60000]),
            ref=np.zeros_like(truth),
            block_anchor=np.full(4, 30000),
        )
        blocks, predictions, coverage = dynamic_blocks(raw, {"PDAF": pred}, 10000, 30000)
        self.assertEqual(coverage["windows_excluded_crossing_boundary"], 1)
        np.testing.assert_array_equal(blocks["truth"], [[2, 9], [7, 11]])
        np.testing.assert_array_equal(predictions["PDAF"], [[2, 9], [8, 12]])

    def test_reject_internal_paths(self):
        inside = Path(__file__).resolve().parent
        with self.assertRaises(ValueError):
            dynamic.analyze(inside, inside)
        with self.assertRaises(ValueError):
            static.analyze(inside, inside, inside)
        with self.assertRaises(ValueError):
            publish_local(inside / "output.json", {})

    def test_full_static_shape_and_no_row_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort = root / "cohort"
            cohort.mkdir()
            results = root / "results"
            ids = [f"toy_{i}" for i in range(187)]
            links = [[ids[0], ids[5]], [ids[1], ids[6]]]
            linked = cohort / "linked_ids_private.json"
            linked.write_text(json.dumps(links), encoding="ascii")
            check = root / "check"
            check.write_text(evidence.sha(linked), encoding="ascii")
            records = []
            rows = {}
            for i, person in enumerate(ids):
                nc, nt, ng = 4 + (i < 31), 24 + (i < 93), 3 + (i < 134)
                groups = np.r_[np.zeros(nc, int), np.arange(nt) % ng + 1]
                windows = np.arange(nc + nt)
                bp = np.column_stack((120 + groups * 4, 80 + groups * 2))
                path = cohort / (person + ".npz")
                np.savez(
                    path, window_id=windows, candidate_id=groups, timestamp=windows * 5000, bp=bp
                )
                records.append(
                    dict(
                        id=person,
                        npz=path.name,
                        npz_sha256=evidence.sha(path),
                        evaluation_indices=windows[nc:].tolist(),
                        calibration_indices=windows[:nc].tolist(),
                        reference_index=0,
                    )
                )
                rows[person] = [
                    [person, w, groups[w], *bp[w], *bp[0], *bp[w], *bp[w], *(bp[w] + 2)]
                    for w in windows[nc:]
                ]
            folds = []
            for fold in range(5):
                fold_data = dict(fold=fold, train=[], validation=[], test=[])
                for i, person in enumerate(ids):
                    role = (
                        "test"
                        if i % 5 == fold
                        else "validation"
                        if i % 5 == (fold + 1) % 5
                        else "train"
                    )
                    fold_data[role].append(person)
                folds.append(fold_data)
            path = cohort / "subjects_manifest.json"
            path.write_text(json.dumps(dict(folds=folds, subjects=records)), encoding="ascii")
            digest = evidence.sha(path)
            header = ["id", "window", "group", "SBP", "DBP"]
            header += [m + "_" + bp for m in static.PRIMARY.values() for bp in ("SBP", "DBP")]
            for seed in SEEDS:
                for split in folds:
                    folder = results / f"fold{split['fold']}_seed{seed}"
                    folder.mkdir(parents=True)
                    path = folder / "predictions.csv"
                    with path.open("w", newline="", encoding="ascii") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(header)
                        for s in split["test"]:
                            writer.writerows(rows[s])
                    state = dict(
                        fold=split["fold"],
                        seed=seed,
                        status="complete",
                        manifest_sha256=digest,
                        checkpoint_sha256=static.POLICY["checkpoint"],
                        predictions_sha256=evidence.sha(path),
                    )
                    (folder / "status.json").write_text(json.dumps(state), encoding="ascii")
            with patch.dict(static.POLICY, manifest=digest):
                report = static.analyze(cohort, results, check)
                self.assertEqual(report["bootstrap_clusters"], 185)
                self.assertEqual(report["seed_agreement"][SEEDS[0]]["PDAF"]["sbp"]["bias"], 2)
                self.assertNotIn("toy_", json.dumps(report, allow_nan=False))
                path.write_text("changed", encoding="ascii")
                with self.assertRaises(ValueError):
                    static.analyze(cohort, results, check)


if __name__ == "__main__":
    unittest.main()
