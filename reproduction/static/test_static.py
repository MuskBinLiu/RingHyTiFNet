"""Local checks on generated arrays only. No study inputs, aliases or weights."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from prepare import prepare
from score import score
from study import POLICY, check_cohort, contained, expected_link_digest, safe_alias, validate_roles
from train import run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture():
    # Test names and assignments are synthetic. Never read a study mapping.
    people = [f"synthetic_{i}" for i in range(187)]
    links = [[people[0], people[5]], [people[1], people[6]]]
    folds = []
    for f in range(5):
        split = {"fold": f, "train": [], "validation": [], "test": []}
        for i, name in enumerate(people):
            role = "test" if i % 5 == f else "validation" if i % 5 == (f + 1) % 5 else "train"
            split[role].append(name)
        folds.append(split)
    return {"folds": folds, "subjects": [{"id": name} for name in people]}, links


def build_fixture(root):
    """Create an artificial cohort and its original four outputs for every fit."""
    data, results = root / "data", root / "results"
    data.mkdir()
    results.mkdir()
    manifest, links = fixture()
    rows = {}
    for i, record in enumerate(manifest["subjects"]):
        ncal, ntest, ng = 4 + (i < 31), 24 + (i < 93), 3 + (i < 134)
        name = record["id"]
        path = data / (name + ".npz")
        windows = np.arange(ncal + ntest)
        group = np.where(windows < ncal, 0, 1 + (windows - ncal) % ng)
        bp = np.tile([120.0, 80.0], (len(windows), 1))
        bp[ncal:] += [8.0, 4.0]
        np.savez(path, bp=bp, candidate_id=group, window_id=windows)
        record.update(
            npz=path.name,
            npz_sha256=digest(path),
            reference_index=0,
            evaluation_indices=windows[ncal:].tolist(),
            calibration_indices=windows[:ncal].tolist(),
        )
        rows[name] = [
            [name, j, group[j], *bp[j], *bp[0], 124, 82, 126, 83, 127, 84] for j in windows[ncal:]
        ]
    mf = data / "subjects_manifest.json"
    mf.write_bytes(json.dumps(manifest).encode())
    pairs = data / "linked_ids_private.json"
    pairs.write_bytes(json.dumps(links).encode())
    ref = root / "checksum"
    ref.write_text(digest(pairs), encoding="ascii")
    columns = ["id", "window", "group", "SBP", "DBP"]
    columns += [m + "_" + b for m in POLICY["methods"] for b in ("SBP", "DBP")]
    for seed in POLICY["seeds"]:
        for fold in manifest["folds"]:
            directory = results / f"fold{fold['fold']}_seed{seed}"
            directory.mkdir()
            path = directory / "predictions.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                for name in fold["test"]:
                    writer.writerows(rows[name])
            status = dict(
                status="complete",
                fold=fold["fold"],
                seed=seed,
                checkpoint_sha256=POLICY["checkpoint"],
                manifest_sha256=digest(mf),
                predictions_sha256=digest(path),
            )
            (directory / "status.json").write_bytes(json.dumps(status).encode())

    return data, results, mf, ref


class StudyChecks(unittest.TestCase):
    def test_reject_internal_paths(self):
        inside = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as folder:
            outside = Path(folder)
            for fn in (
                lambda: prepare(outside, outside, inside, link_digest=outside),
                lambda: run(outside, outside, 0, 0, inside, link_digest=outside),
                lambda: score(outside, outside, inside, link_digest=outside),
                lambda: score(inside, outside, outside, link_digest=outside),
                lambda: expected_link_digest(inside / "checksum", outside),
                lambda: expected_link_digest(outside / "checksum", outside),
                lambda: contained(outside, "../sibling"),
                lambda: safe_alias("../sibling"),
            ):
                with self.assertRaises(ValueError):
                    fn()

    def test_two_disjoint_pairs_and_five_folds(self):
        manifest, links = fixture()
        validate_roles(manifest, links)
        with self.assertRaises(ValueError):
            validate_roles(manifest, [links[0], links[0]])
        with self.assertRaises(ValueError):
            validate_roles(manifest, [links[0], [links[1][0], "absent"]])
        with self.assertRaises(ValueError):
            validate_roles(manifest, [list(pair) for pair in zip(*links)])
        manifest["folds"][0]["test"].pop()
        with self.assertRaises(ValueError):
            validate_roles(manifest, links)

    def test_score_synthetic_predictions(self):
        # Preserve the published dimensions while using artificial inputs.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, results, mf, ref = build_fixture(root)
            output = root / "summary.json"
            with self.assertRaises(ValueError):
                check_cohort(data, ref)  # Original study manifest must reject artificial records.
            with patch.dict(POLICY, manifest=digest(mf)):
                score(data, results, output, link_digest=ref)
                summary = json.loads(output.read_bytes())
                self.assertNotIn("synthetic_", output.read_text(encoding="utf-8"))
                self.assertEqual(summary["n_fits"], 25)
                self.assertEqual(summary["resampling_clusters"], 185)
                self.assertEqual(summary["results"]["carry"]["mean_SBP_DBP"], [8, 4])
                self.assertEqual(summary["results"]["personal"]["seed_SD_SBP_DBP"], [0, 0])
                contrast = summary["paired_differences"]["personal minus pooled"]
                for key in ("mean_SBP_DBP", "CI95_low_SBP_DBP", "CI95_high_SBP_DBP"):
                    self.assertEqual(contrast[key], [-1, -1])
                ref.write_text("0" * 64, encoding="ascii")
                with self.assertRaises(ValueError):
                    check_cohort(data, ref)
                ref.write_text("not a digest", encoding="ascii")
                with self.assertRaises(ValueError):
                    check_cohort(data, ref)


if __name__ == "__main__":
    unittest.main()
