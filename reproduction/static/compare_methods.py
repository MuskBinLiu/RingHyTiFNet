"""Verify and score the two source initializations in the held-out panel of Table 3."""

import argparse
import csv
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import external, guard_cli, require_safe_runtime
from static.score import read_targets, sha
from study import POLICY, check_cohort, contained, run_private, source_digest

METHODS = tuple(POLICY["evaluation_methods"])
# Study control files use short method codes. The portable CSV extends the original
# four-condition layout with two columns per additional condition.
PORTABLE = dict(carry="carry", BC="BC", P="direct", PF="PF", PDA="pooled", PDAF="personal")
LEGACY = ("carry", "P", "PDA", "PDAF")
SOURCES = ("fresh", "archived")


def _fit(root, source, fold, seed, legacy, *, refit=None):
    """Bind predictions to an exact fold, seed, input cohort and initialization."""
    folder = contained(root, f"fold{fold}_seed{seed}")
    status = json.loads(contained(folder, "status.json").read_bytes())
    assert status["status"] == "complete" and (status["fold"], status["seed"]) == (fold, seed)
    portable = contained(folder, "predictions.csv")
    original = contained(folder, "model_predictions.csv")
    independent = contained(folder, "refit_predictions.csv")
    if refit is not None:
        if (
            source != "refit"
            or legacy
            or status.get("refit_evidence") != refit
            or portable.exists()
            or original.exists()
        ):
            raise ValueError("Refits require one shared replay and separate target outputs")
        portable = independent
        expected_source = refit["checkpoint_sha256"]
    else:
        if "refit_evidence" in status or independent.exists():
            raise ValueError("Refits are scored separately")
        expected_source = source_digest(source)
    if portable.is_file() == original.is_file():
        raise ValueError("Need exactly one supported prediction file per fit")
    if original.is_file():
        if legacy:
            raise ValueError("The optional replay check requires the four-condition layout")
        config = json.loads(contained(folder, "config.json").read_bytes())
        assert (config["fold"], config["seed"]) == (fold, seed)
        assert config["verify_only"] is False
        assert all(config[k] == v for k, v in POLICY["training_policy"].items())
        assert {"BC", "P", "PF", "PDA", "PDAF"} <= set(config["methods"])
        path = original
    else:
        config = status
        if not legacy:
            assert (
                status["source"] == source
                and status["training_policy"] == POLICY["training_policy"]
            )
            assert tuple(status["methods"]) == METHODS
        path = portable
    assert config["manifest_sha256"] == POLICY["manifest"]
    assert config["checkpoint_sha256"] == expected_source
    if not legacy:
        assert config["checkpoint_key"] == "ema" and config["waveform_transform"] == "reverse_time"
    if sha(path) != status["predictions_sha256"]:
        raise ValueError("Predictions differ from the completed fit")
    return path, path == portable


def _read_fold(root, source, split, seed, expected, *, legacy=False, refit=None):
    path, portable = _fit(root, source, split["fold"], seed, legacy, refit=refit)
    methods = LEGACY if legacy else METHODS
    people = set(split["test"])
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
        for row in reader:
            key = (
                row["id" if portable else "subject_id"],
                int(row["window" if portable else "window_id"]),
            )
            assert key[0] in people and key not in result and key in expected
            group, truth, ref = expected[key]
            if portable:
                assert group == row["group"]

            def values(method):
                if portable:
                    prefix = PORTABLE[method] + "_" if method else ""
                    names = ("SBP", "DBP")
                else:
                    prefix = "ref_" if method == "carry" else method + "_" if method else ""
                    names = ("sbp", "dbp")
                return [float(row[prefix + bp]) for bp in names]

            assert np.array_equal(truth, values("")) and np.array_equal(ref, values("carry"))
            estimates = np.asarray([values(m) for m in methods])
            assert np.isfinite(estimates).all()
            result[key] = estimates
    return result


def _losses(root, source, manifest, ids, expected, legacy, *, refit=None):
    """Cluster windows by the frozen measurement group before taking absolute errors."""
    losses = []
    idx = {m: METHODS.index(m) for m in METHODS}
    for seed in POLICY["seeds"]:
        seen, errors, offsets = set(), {}, {}
        for split in manifest["folds"]:
            estimates = _read_fold(root, source, split, seed, expected, refit=refit)
            if legacy is not None:
                original = _read_fold(legacy, source, split, seed, expected, legacy=True)
                assert estimates.keys() == original.keys()
                order = [idx[m] for m in LEGACY]
                for key in estimates:
                    if not np.array_equal(original[key], estimates[key][order]):
                        raise ValueError("Four-condition replay differs from the study predictions")
            for key, pred in estimates.items():
                assert key not in seen
                seen.add(key)
                person = key[0]
                group, bp, _ = expected[key]
                # The correction is estimated once at the reference window.
                offset = pred[idx["BC"]] - pred[idx["PDA"]]
                assert np.allclose(offset, offsets.setdefault(person, offset), atol=1e-6, rtol=0)
                label, deltas = errors.setdefault((person, group), (bp, []))
                assert np.array_equal(label, bp)
                deltas.append(pred - bp)
        assert seen == expected.keys() and len(errors) == POLICY["population"][3]
        registration = {s: [] for s in ids}
        for (person, _), (_, deltas) in errors.items():
            registration[person].append(np.abs(np.mean(deltas, axis=0)))
        losses.append([np.mean(registration[s], axis=0) for s in ids])
    result = np.asarray(losses)
    assert result.shape == (5, 187, 6, 2) and np.isfinite(result).all()
    for m in ("carry", "P", "PF"):
        assert np.allclose(result[:, :, idx[m]], result[0, :, idx[m]], atol=1e-6, rtol=0)
    return result


def summarize(losses, ids, links, *, independent=False):
    """Compute registration-weighted means and paired cluster percentile intervals."""
    index = {name: i for i, name in enumerate(ids)}
    paired = {name for pair in links for name in pair}
    clusters = [[index[name] for name in pair] for pair in links]
    clusters.extend([index[name]] for name in ids if name not in paired)
    assert len(clusters) == 185 and sorted(i for c in clusters for i in c) == list(range(187))
    draws = np.random.default_rng(20261127).integers(185, size=(2000, 185))
    denom = np.asarray([len(c) for c in clusters])[draws].sum(axis=1)

    def estimate(values):
        per_seed = values.mean(axis=1)
        subject = values.mean(axis=0)
        sums = np.asarray([subject[c].sum(axis=0) for c in clusters])
        boot = sums[draws].sum(axis=1) / denom[:, None]
        lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
        return {
            "mean_SBP_DBP": subject.mean(axis=0).tolist(),
            "seed_SD_SBP_DBP": per_seed.std(axis=0, ddof=1).tolist(),
            "per_seed_SBP_DBP": per_seed.tolist(),
            "CI95_low_SBP_DBP": lower.tolist(),
            "CI95_high_SBP_DBP": upper.tolist(),
        }

    output = {
        "dataset": POLICY["population"],
        "units": "mmHg",
        "fits_per_source": 25,
        "seeds": POLICY["seeds"],
        "resampling_clusters": len(clusters),
        "metric": POLICY["metric"],
        "interval": POLICY["interval"],
    }
    sources = ("refit",) if independent else SOURCES
    assert set(losses) == set(sources)
    for source in sources:
        values = losses[source]
        output[source] = {
            "results": {m: estimate(values[:, :, i]) for i, m in enumerate(METHODS)},
            "paired_differences": {
                f"{METHODS[j]} minus {METHODS[i]}": estimate(values[:, :, j] - values[:, :, i])
                for i, j in combinations(range(len(METHODS)), 2)
            },
        }
    if independent:
        return output
    assert np.array_equal(losses["fresh"][:, :, 0], losses["archived"][:, :, 0])
    output["cross_source_differences"] = {
        f"fresh {METHODS[i]} minus archived {METHODS[j]}": estimate(
            losses["fresh"][:, :, i] - losses["archived"][:, :, j]
        )
        for i, j in product(range(len(METHODS)), repeat=2)
    }
    return output


def compare_methods(cohort, fresh, archived, output, *, link_digest, legacy=None):
    require_safe_runtime()
    cohort, fresh, archived, output, link_digest = map(
        external, (cohort, fresh, archived, output, link_digest)
    )
    if legacy is not None:
        legacy = external(legacy)
    if (
        fresh == archived
        or output.exists()
        or any(p in output.parents for p in (cohort, fresh, archived, legacy))
    ):
        raise ValueError("Use separate source inputs and a new external summary file")
    manifest, links = check_cohort(cohort, link_digest)
    ids, expected = read_targets(cohort, manifest)
    losses = {
        "fresh": _losses(fresh, "fresh", manifest, ids, expected, legacy),
        "archived": _losses(archived, "archived", manifest, ids, expected, None),
    }
    result = summarize(losses, ids, links)
    result["four_condition_replay_verified"] = legacy is not None
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort", "fresh", "archived", "output", "link-digest"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--legacy", type=Path, help="Optional four-condition VitalDB-only replay")
    args = guard_cli(parser.parse_args())
    run_private(compare_methods, **vars(args))
