"""Score archived or newly fitted HO_F predictions on identical Static windows."""

import csv
import json

import numpy as np

from terminal import POLICY, cli, contained, external, inputs, pooled_state, sha
from comparisons.compare import _estimator
from static.score import read_targets
from compare_methods import _read_fold


def read_heads(heads, results, split, seed, expected, baseline):
    fold = split["fold"]
    folder = contained(heads, f"fold{fold}_seed{seed}")
    status = json.loads(contained(folder, "status.json").read_bytes())
    assert status["status"] == "complete" and (status["fold"], status["seed"]) == (fold, seed)
    assert status["manifest_sha256"] == POLICY["manifest"]
    assert status["checkpoint_sha256"] == pooled_state(results, fold, seed)[1]
    assert 0 <= status["max_pooled_replay_difference"] <= 1e-5
    path = contained(folder, "model_predictions.csv")
    assert sha(path) == status["predictions_sha256"]
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
        for row in reader:
            key = (row["subject_id"], int(row["window_id"]))
            assert key in baseline and key not in values
            _, target, ref = expected[key]
            assert np.array_equal(target, [float(row["sbp"]), float(row["dbp"])])
            assert np.array_equal(ref, [float(row["ref_sbp"]), float(row["ref_dbp"])])
            values[key] = [float(row["HO_F_sbp"]), float(row["HO_F_dbp"])]
            assert np.isfinite(values[key]).all()
    assert values.keys() == baseline.keys() and len(values) == status["prediction_rows"]
    return values


def seed_losses(results, heads, folds, seed, ids, expected):
    groups, seen = {}, set()
    windows = {s: [] for s in ids}
    for split in folds:
        cnn = _read_fold(results, "fresh", split, seed, expected, legacy=True)
        ho = read_heads(heads, results, split, seed, expected, cnn)
        for key, prediction in cnn.items():
            assert key not in seen
            seen.add(key)
            group, target, _ = expected[key]
            label, rows = groups.setdefault((key[0], group), (target, []))
            assert np.array_equal(label, target)
            errors = np.vstack([prediction, ho[key]]) - target
            rows.append(errors)
            windows[key[0]].append(abs(errors))
    assert seen == expected.keys() and len(groups) == POLICY["population"][3]
    grouped = {s: [] for s in ids}
    for (s, _), (_, rows) in groups.items():
        grouped[s].append(abs(np.mean(rows, axis=0)))
    return [[np.mean(data[s], axis=0) for s in ids] for data in (grouped, windows)]


def compare(cohort, link_digest, results, heads, output):
    """Compare terminal-only personalization with four CNN conditions."""
    manifest, links = inputs(cohort, link_digest, results, output, heads)
    ids, expected = read_targets(cohort, manifest)
    estimate = _estimator(ids, links)
    losses = np.array(
        [
            seed_losses(results, heads, manifest["folds"], seed, ids, expected)
            for seed in POLICY["seeds"]
        ]
    )
    assert losses.shape == (5, 2, 187, 5, 2) and np.isfinite(losses).all()
    data = {"HEADS": {}, "CNN": {}}
    for i, unit in enumerate(("group", "window")):
        terminal = losses[:, i, :, -1]
        metrics = {"absolute": estimate(terminal)}
        data["HEADS"][unit] = {"HO_F": metrics}
        data["CNN"][unit] = {}
        for j, method in enumerate(POLICY["methods"]):
            cnn = losses[:, i, :, j]
            data["CNN"][unit][method] = {"absolute": estimate(cnn)}
            metrics["minus_CNN_" + method] = estimate(terminal - cnn)
    result = dict(
        cohort=POLICY["population"],
        units="mmHg",
        order=["SBP", "DBP"],
        clusters=len(ids) - len(links),
        interval=POLICY["interval"],
        fits_per_arm=25,
        seeds=POLICY["seeds"],
        trainable_parameters=1110,
        analyses=data,
    )
    with external(output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


if __name__ == "__main__":
    cli(compare, scoring=True)
