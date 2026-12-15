"""Group-level tracking and repeated-measure agreement for 187 Static registrations."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from tracking_common import (
    PRESSURES,
    PUBLIC,
    SEEDS,
    StudyInputs,
    changes_by_seed,
    command,
    external,
)
from statistics_core import require, static_candidates, sufficient_stats

sys.path.insert(0, str(PUBLIC / "static"))
from study import POLICY, check_cohort, contained

# First entry is the primary, four-stage CNN file. Optional controls have the
# original multi-method layout and their own full-model run for paired contrasts.
PRIMARY = {"carry": "carry", "P": "direct", "PDA": "pooled", "PDAF": "personal"}
CONTROLS = {
    "FRESH": {"FRESH_PDAF": "PDAF", "FRESH_NW_PDAF": "NW_PDAF", "BC": "BC"},
    "NO_FREQ": {"NO_FREQ_POOLED_F": "POOLED_F"},
    "NO_DIFF": {"NO_DIFF_POOLED_F": "POOLED_F"},
}


def metadata(directory, manifest, inputs):
    columns = {
        k: [] for k in ("subject_id", "window_id", "candidate_id", "truth", "ref", "timestamp")
    }
    total_cal = 0
    for person in manifest["subjects"]:
        path = contained(directory, person["npz"])
        require(inputs.record(path) == person["npz_sha256"], "Study file mismatch")
        with np.load(path, allow_pickle=False) as z:
            cal = np.asarray(person["calibration_indices"], dtype=int)
            ix = np.asarray(person["evaluation_indices"], dtype=int)
            ref = int(person["reference_index"])
            bp, windows, group, time = (
                z["bp"],
                z["window_id"],
                z["candidate_id"].astype(str),
                z["timestamp"],
            )
            require(
                ref in cal
                and len(cal)
                and len(ix)
                and set(group[cal]).isdisjoint(group[ix])
                and np.all(bp[cal] == bp[ref])
                and np.all(time[ix] > time[ref])
                and np.isfinite(bp).all(),
                "Invalid calibration or later labels",
            )
            total_cal += len(cal)
            values = (
                np.repeat(person["id"], len(ix)),
                windows[ix],
                group[ix],
                bp[ix].astype(float),
                np.repeat(bp[ref][None], len(ix), axis=0).astype(float),
                time[ix],
            )
            for key, values_for_key in zip(columns, values):
                columns[key].append(values_for_key)
    data = {k: np.concatenate(v) for k, v in columns.items()}
    require(
        len(set(zip(data["subject_id"], data["window_id"]))) == len(data["truth"]),
        "Duplicate expected window",
    )
    counts = [
        len(manifest["subjects"]),
        total_cal,
        len(data["truth"]),
        len(set(zip(data["subject_id"], data["candidate_id"]))),
    ]
    require(counts == POLICY["population"], "Unexpected study coverage")
    return data


def pending_files(directory, manifest, inputs, primary):
    files = {}
    for fold in manifest["folds"]:
        f = fold["fold"]
        for seed in SEEDS:
            run = contained(directory, f"fold{f}_seed{seed}")
            status = inputs.read_json(contained(run, "status.json"))
            if primary:
                config = status
                require(config["checkpoint_sha256"] == POLICY["checkpoint"], "Unexpected source")
            else:
                config = inputs.read_json(contained(run, "config.json"))
            require(
                config["manifest_sha256"] == POLICY["manifest"]
                and (config["fold"], config["seed"]) == (f, seed)
                and status["status"] == "complete",
                "Unverified fit",
            )
            path = contained(run, "predictions.csv" if primary else "model_predictions.csv")
            require(inputs.record(path) == status["predictions_sha256"], "Prediction file mismatch")
            files[f, seed] = path
    return files


def read_fold(path, test_ids, data, lookup, methods, primary):
    """Match each held-out row to its reference, label, fold and (if stored) group."""
    expected = set(np.flatnonzero(np.isin(data["subject_id"], test_ids)))
    rows = {k: [] for k in methods}
    order = []
    key_names = ("id", "window") if primary else ("subject_id", "window_id")
    bps = ("SBP", "DBP") if primary else PRESSURES
    ref_name = "carry_" if primary else "ref_"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            index = lookup[row[key_names[0]], int(row[key_names[1]])]
            require(index in expected, "Duplicate or unexpected prediction")
            expected.remove(index)
            order.append(index)
            if primary:
                require(row["group"] == data["candidate_id"][index], "Group changed")
            require(
                np.array_equal(data["truth"][index], [float(row[b]) for b in bps])
                and np.array_equal(data["ref"][index], [float(row[ref_name + b]) for b in bps]),
                "Mismatch in measured or calibration pressure",
            )
            for method, prefix in methods.items():
                rows[method].append([float(row[prefix + "_" + b]) for b in bps])
    require(
        not expected and all(np.isfinite(v).all() for v in rows.values()),
        "Incomplete or nonfinite predictions",
    )
    return order, rows


def scalar_files(directory, manifest, inputs):
    """Accept only the separate two-method scalar fits from the Static workflow."""
    files = pending_files(directory, manifest, inputs, False)
    for f, seed in files:
        run = contained(directory, f"fold{f}_seed{seed}")
        config = inputs.read_json(contained(run, "config.json"))
        require(
            config["methods"] == ["NW_PDA", "NW_PDAF"]
            and config["checkpoint_sha256"] == POLICY["checkpoint"]
            and config["checkpoint_key"] == "ema"
            and config["waveform_transform"] == "reverse_time"
            and config["training_policy"] == POLICY["training_policy"]
            and config["verify_only"] is False,
            "Unexpected separate scalar fit",
        )
    return files


def read_fits(data, manifest, results, controls, inputs, scalar_results=None):
    primary = PRIMARY if scalar_results is None else {**PRIMARY, "BC": "BC"}
    streams = [(pending_files(results, manifest, inputs, True), primary, True)]
    if scalar_results is not None:
        require(controls is not None, "Separate scalar results require both ablation directories")
        streams.append(
            (scalar_files(scalar_results, manifest, inputs), {"FRESH_NW_PDAF": "NW_PDAF"}, False)
        )
    if controls is not None:
        for arm, columns in CONTROLS.items():
            if arm == "FRESH" and scalar_results is not None:
                continue
            files = pending_files(contained(controls, arm), manifest, inputs, False)
            streams.append((files, columns, False))
    lookup = {key: i for i, key in enumerate(zip(data["subject_id"], data["window_id"]))}
    forecasts = []
    for seed in SEEDS:
        predictions = {}
        for files, columns, primary in streams:
            values = {k: np.full_like(data["truth"], np.nan) for k in columns}
            for fold in manifest["folds"]:
                ix, rows = read_fold(
                    files[fold["fold"], seed], fold["test"], data, lookup, columns, primary
                )
                for method in columns:
                    values[method][ix] = rows[method]
            require(all(np.isfinite(v).all() for v in values.values()), "Incomplete test coverage")
            predictions.update(values)
        if scalar_results is not None:
            # Use the paired full-model prediction already checked against the cohort.
            predictions["FRESH_PDAF"] = predictions["PDAF"]
        forecasts.append(predictions)
    return forecasts


def cluster_weights(people, links, repetitions):
    """Columns are registrations. Linked IDs receive the same multiplicity."""
    clusters = list(links) + [[p] for p in people if all(p not in pair for pair in links)]
    owner = {s: n for n, pair in enumerate(clusters) for s in pair}
    require(set(people) == set(owner), "Unrecognized linkage")
    nc = len(clusters)
    draws = np.random.default_rng(20261127).integers(nc, size=(repetitions, nc))
    counts = np.zeros((repetitions, nc), dtype=np.int32)
    np.add.at(counts, (np.arange(repetitions)[:, None], draws), 1)
    return np.vstack((np.ones(len(people), dtype=np.int32), counts[:, [owner[p] for p in people]]))


def agreement(errors, ids, weights):
    """Unbalanced random-intercept ANOVA. Each resampled registration is a fresh copy."""
    n, total, squares = sufficient_stats(errors, ids)
    k = weights.sum(axis=1)
    N = weights @ n
    require(np.all(N > k) and np.all(k > 1), "Repeated observations required")
    bias = weights @ total / N
    within = (weights @ np.maximum(0, squares - total**2 / n)) / (N - k)
    between_ms = (weights @ (total**2 / n) - N * bias**2) / (k - 1)
    n0 = (N - (weights @ (n**2)) / N) / (k - 1)
    between = np.maximum((between_ms - within) / n0, 0)
    width = 1.96 * np.sqrt(within + between)
    vectors = {"bias": bias, "lower_loa": bias - width, "upper_loa": bias + width}
    report = {k: float(v[0]) for k, v in vectors.items()}
    report["ci95"] = {k: np.quantile(v[1:], [0.025, 0.975]).tolist() for k, v in vectors.items()}
    report["fraction_outside"] = float(
        np.mean((errors < report["lower_loa"]) | (errors > report["upper_loa"]))
    )
    return report


def summarize(data, forecasts, links):
    people = np.unique(data["subject_id"])
    weights = cluster_weights(people, links, 2000)
    packed = {(i, k): v for i, pred in enumerate(forecasts) for k, v in pred.items()}
    groups, collapsed, _ = static_candidates(data, packed)
    require(len(groups["truth"]) == 695 and len(people) == 187, "Invalid group coverage")
    grouped = [{k: collapsed[i, k] for k in p} for i, p in enumerate(forecasts)]
    result = dict(
        bootstrap_clusters=len(people) - len(links), resamples=2000, display_seed=SEEDS[0]
    )
    result["seed_agreement"] = {
        seed: {
            method: {
                bp: agreement(
                    pred[method][:, j] - groups["truth"][:, j], groups["subject_id"], weights
                )
                for j, bp in enumerate(PRESSURES)
            }
            for method in ("PDAF", "carry")
        }
        for seed, pred in zip(SEEDS, grouped)
    }
    windows, measures = changes_by_seed(data, forecasts), changes_by_seed(groups, grouped)
    result["seed_tracking"] = {s: {"window": windows[s], "group": measures[s]} for s in SEEDS}
    if "FRESH_PDAF" in grouped[0]:
        from paired_tracking import compare

        result["group_tracking"] = compare(groups, grouped, cluster_weights(people, links, 30000))
    return result


def analyze(cohort, results, link_digest, controls=None, scalar_results=None):
    cohort, results, link_digest = external(cohort), external(results), external(link_digest)
    if controls is not None:
        controls = external(controls)
    if scalar_results is not None:
        scalar_results = external(scalar_results)
        require(controls is not None, "Separate scalar results require both ablation directories")
    inputs = StudyInputs(cohort, results, controls, scalar_results)
    for name in ("subjects_manifest.json", "linked_ids_private.json"):
        inputs.record(contained(cohort, name))
    manifest, links = check_cohort(cohort, link_digest)
    data = metadata(cohort, manifest, inputs)
    forecasts = read_fits(data, manifest, results, controls, inputs, scalar_results)
    result = summarize(data, forecasts, links)
    if scalar_results is not None:
        result["control_sources"] = dict(
            FRESH_PDAF="primary personal", BC="primary BC", FRESH_NW_PDAF="separate NW_PDAF"
        )
    result["verified_inputs"] = inputs.finish()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cohort", "results", "link-digest", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument(
        "--scalar-results",
        type=Path,
        help="Separate two-method Static scalar fits. Requires --controls.",
    )
    command(parser, analyze)
