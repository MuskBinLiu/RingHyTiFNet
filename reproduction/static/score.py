"""Audit every held-out row against frozen labels, then form participant-paired contrasts."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import external, guard_cli, require_safe_runtime
from study import POLICY as policy, check_cohort, contained, run_private


def sha(path):
    return hashlib.sha256(external(path).read_bytes()).hexdigest()


def read_targets(cohort, data):
    """Read verified reference labels once for both Static scoring entry points."""
    cohort = external(cohort)
    ids = sorted(p["id"] for p in data["subjects"])
    expected = {}
    counts = 0
    for p in data["subjects"]:
        subject = p["id"]
        subject_file = contained(cohort, p["npz"])
        assert sha(subject_file) == p["npz_sha256"]
        with np.load(subject_file, allow_pickle=False) as a:
            ref = a["bp"][p["reference_index"]]
            for i in p["evaluation_indices"]:
                key = (subject, int(a["window_id"][i]))
                assert key not in expected
                expected[key] = (str(a["candidate_id"][i]), a["bp"][i].copy(), ref.copy())
            counts += len(p["calibration_indices"])
    assert [
        len(ids),
        counts,
        len(expected),
        len({(s, r[0]) for (s, _), r in expected.items()}),
    ] == policy["population"]
    return ids, expected


def score(cohort, results, output, *, link_digest):
    require_safe_runtime()
    cohort, results = external(cohort), external(results)
    output, link_digest = external(output), external(link_digest)
    if cohort in output.parents or results in output.parents:
        raise ValueError("Use an aggregate file outside the controlled inputs")
    if output.exists():
        raise FileExistsError("Aggregate output already exists")
    os.umask(0o077)
    data, links = check_cohort(cohort, link_digest)
    ids, expected = read_targets(cohort, data)
    assert len(links) == 2 and len({v for a in links for v in a}) == 4
    methods = policy["methods"]
    loss = np.full((len(policy["seeds"]), len(ids), len(methods), 2), np.nan)
    for si, seed in enumerate(policy["seeds"]):
        visited = set()
        for fold in data["folds"]:
            f = fold["fold"]
            out = contained(results, f"fold{f}_seed{seed}")
            status = json.loads(contained(out, "status.json").read_bytes())
            assert status["status"] == "complete" and (status["fold"], status["seed"]) == (f, seed)
            assert (
                status["manifest_sha256"] == policy["manifest"]
                and status["checkpoint_sha256"] == policy["checkpoint"]
            )
            predictions = contained(out, "predictions.csv")
            assert sha(predictions) == status["predictions_sha256"]
            groups = {}
            people = set(fold["test"])
            with predictions.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    s = row["id"]
                    key = s, int(row["window"])
                    assert s in people and key not in visited
                    visited.add(key)
                    g, bp, ref = expected[key]
                    assert row["group"] == g and np.array_equal(
                        bp, [float(row[b]) for b in ("SBP", "DBP")]
                    )
                    values = np.array(
                        [[float(row[m + "_" + b]) for b in ("SBP", "DBP")] for m in methods]
                    )
                    assert np.isfinite(values).all() and np.array_equal(
                        values[methods.index("carry")], ref
                    )
                    groups.setdefault((s, g), []).append((values, bp))
            for s in people:
                errors = []
                for (subject, g), pairs in groups.items():
                    if subject != s:
                        continue
                    preds, labels = zip(*pairs)
                    assert np.all(np.asarray(labels) == labels[0])
                    errors.append(abs(np.mean(preds, axis=0) - labels[0]))
                assert errors
                loss[si, ids.index(s)] = np.mean(errors, axis=0)
        assert visited == set(expected)
    assert np.isfinite(loss).all()
    clusters = [list(pair) for pair in links] + [
        [s] for s in ids if all(s not in pair for pair in links)
    ]
    assert len(clusters) == 185
    rng = np.random.default_rng(20261127)
    draw = rng.integers(len(clusters), size=(2000, len(clusters)))
    sizes = np.array([len(c) for c in clusters])
    denom = sizes[draw].sum(axis=1)
    byseed = loss.mean(axis=1)
    mean = byseed.mean(axis=0)
    result = {
        "dataset": policy["population"],
        "units": "mmHg",
        "n_fits": 25,
        "resampling_clusters": len(clusters),
        "interval": policy["interval"],
        "metric": policy["metric"],
        "results": {},
        "paired_differences": {},
    }
    for i, m in enumerate(methods):
        result["results"][m] = {
            "mean_SBP_DBP": mean[i].tolist(),
            "seed_SD_SBP_DBP": byseed[:, i].std(axis=0, ddof=1).tolist(),
            "per_seed_SBP_DBP": byseed[:, i].tolist(),
        }
    for a, b in policy["contrasts"]:
        delta = (loss[:, :, methods.index(a)] - loss[:, :, methods.index(b)]).mean(axis=0)
        sums = np.array([delta[[ids.index(s) for s in c]].sum(axis=0) for c in clusters])
        boot = sums[draw].sum(axis=1) / denom[:, None]
        point = delta.mean(axis=0)
        assert np.allclose(point, mean[methods.index(a)] - mean[methods.index(b)])
        result["paired_differences"][a + " minus " + b] = dict(
            mean_SBP_DBP=point.tolist(),
            CI95_low_SBP_DBP=np.quantile(boot, 0.025, axis=0).tolist(),
            CI95_high_SBP_DBP=np.quantile(boot, 0.975, axis=0).tolist(),
        )
    path = output
    with path.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "results", "output", "link-digest"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    guard_cli(args)
    run_private(score, args.cohort, args.results, args.output, link_digest=args.link_digest)
