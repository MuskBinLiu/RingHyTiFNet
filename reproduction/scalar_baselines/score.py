"""Compare the Static scalar control with matched CNN stages, carry-forward and regression."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tracking"), str(ROOT / "core")]
from tracking_common import SEEDS, StudyInputs, command, external
from static_bp import cluster_weights, metadata, pending_files, read_fold
from statistics_core import require, static_candidates
from study import POLICY, check_cohort, contained
import static_metrics as baselines

CNN = {m: m for m in ("carry", "direct", "pooled", "personal")}
SCALAR = {m: m for m in ("NW_PDA", "NW_PDAF")}
FULL = ("P", "PF", "PDA", "PDAF", "BC")


def load_predictions(manifest, data, results, fresh, inputs):
    """Accept complete FRESH files or new scalar-only files with companion CNN outputs."""
    full_files = pending_files(results, manifest, inputs, True)
    scalar_files = pending_files(fresh, manifest, inputs, False)
    recorded = None
    for fold, seed in scalar_files:
        folder = contained(fresh, f"fold{fold}_seed{seed}")
        cfg = inputs.read_json(contained(folder, "config.json"))
        methods = set(cfg["methods"])
        require(
            cfg["checkpoint_sha256"] == POLICY["checkpoint"]
            and cfg["checkpoint_key"] == "ema"
            and cfg["waveform_transform"] == "reverse_time"
            and not cfg["verify_only"]
            and methods in (set(SCALAR), set(SCALAR).union(FULL)),
            "Unexpected scalar configuration",
        )
        if recorded is None:
            recorded = methods
        require(methods == recorded, "Mixed prediction formats")
    combined = "PDAF" in recorded
    primary = CNN if combined else {**CNN, "PF": "PF", "BC": "BC"}
    controls = {method: method for method in recorded}
    lookup = {k: i for i, k in enumerate(zip(data["subject_id"], data["window_id"]))}
    forecasts = {}
    for seed in SEEDS:
        for files, columns, is_primary in (
            (full_files, primary, True),
            (scalar_files, controls, False),
        ):
            for method in columns:
                forecasts[seed, method] = np.full_like(data["truth"], np.nan)
            for fold in manifest["folds"]:
                ix, rows = read_fold(
                    files[fold["fold"], seed], fold["test"], data, lookup, columns, is_primary
                )
                for method in columns:
                    forecasts[seed, method][ix] = rows[method]
    require(all(np.isfinite(v).all() for v in forecasts.values()), "Incomplete held-out forecasts")
    return forecasts


def matched_ridge(cohort, manifest):
    """Only the calibration group of each training registration supplies labels."""
    subjects = {s["id"]: s for s in manifest["subjects"]}
    checks = []
    total = 0
    for fold in manifest["folds"]:
        train = baselines.load_rows(cohort, subjects, fold["train"], "calibration")
        val = baselines.load_rows(cohort, subjects, fold["validation"])
        require(np.array_equal(train["truth"], train["ref"]), "Calibration labels differ")
        fit, candidates = baselines.old.select_ridge(train, val)
        require(
            not np.count_nonzero(fit["coefficient"])
            and not np.count_nonzero(fit["intercept_delta"]),
            "Nonzero matched-label regression",
        )
        test = baselines.load_rows(cohort, subjects, fold["test"])
        # Recompute both controls before checking exact agreement.
        predictions = baselines.baseline_predictions({"ridge_fit": fit}, test)
        require(
            all(np.array_equal(v, test["ref"]) for v in predictions.values()),
            "Ridge or median differs from carry",
        )
        total += len(test["truth"])
        checks.append(
            dict(
                fold=fold["fold"],
                train_calibration_windows=len(train["truth"]),
                test_windows=len(test["truth"]),
                alpha=fit["alpha"],
                candidates=len(candidates),
                zero_coefficients=True,
                all_test_rows_equal_carry=True,
            )
        )
    require(total == POLICY["population"][2], "Unmatched test coverage")
    return dict(
        ridge_and_calibration_median_equal_carry=True, held_out_folds=checks, test_windows=total
    )


def regression_features(cohort, manifest, groups):
    """Use registration-level reference BP, mean change in HR and group posture."""
    rows = {}
    for person in manifest["subjects"]:
        with np.load(contained(cohort, person["npz"]), allow_pickle=False) as z:
            ix = np.asarray(person["evaluation_indices"])
            ref = int(person["reference_index"])
            labels = z["candidate_id"][ix].astype(str)
            position = z["position"][ix].astype(str)
            hr = z["hr"].astype(float)
            delta = hr[ix] - hr[ref]
            for g in np.unique(labels):
                mask = labels == g
                values = np.unique(position[mask])
                require(
                    len(values) == 1 and values[0] in ("stand", "lay", "sit"), "Unmatched posture"
                )
                rows[person["id"], g] = (
                    delta[mask].mean(),
                    values[0] == "stand",
                    values[0] == "lay",
                )
    keys = list(zip(groups["subject_id"], groups["unit_id"]))
    require(set(keys) == set(rows), "Unmatched reconstructed groups")
    x = np.column_stack([groups["ref"], np.asarray([rows[k] for k in keys], dtype=float)])
    require(np.isfinite(x).all(), "Missing regression features")
    return x


def fit_regression(train_x, train_delta, registrations, test_x):
    """Give each registration equal total weight and independently check the solution."""
    _, inverse, counts = np.unique(registrations, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    center = np.zeros(train_x.shape[1])
    center[:3] = np.average(train_x[:, :3], axis=0, weights=w)

    def design(x):
        return np.column_stack((np.ones(len(x)), x - center))

    root = np.sqrt(w)[:, None]
    coeff, _, rank, _ = np.linalg.lstsq(design(train_x) * root, train_delta * root, rcond=None)
    require(rank == 6 and np.isfinite(coeff).all(), "Invalid regression design or coefficients")
    predicted_delta = design(test_x) @ coeff
    raw = np.column_stack((np.ones(len(train_x)), train_x))
    beta = np.linalg.solve(raw.T @ (w[:, None] * raw), raw.T @ (w[:, None] * train_delta))
    difference = float(
        np.abs(predicted_delta - np.column_stack((np.ones(len(test_x)), test_x)) @ beta).max()
    )
    require(difference < 1e-8, "Regression solutions disagree")
    return predicted_delta, int(rank), difference


def secondary_regression(manifest, groups, x):
    people = groups["subject_id"]
    ref = groups["ref"]
    pred = np.full_like(ref, np.nan)
    checks = []
    for fold in manifest["folds"]:
        tr = np.isin(people, fold["train"])
        te = np.isin(people, fold["test"])
        require(not (tr & te).any() and np.isnan(pred[te]).all(), "Regression fold conflict")
        shift, rank, error = fit_regression(x[tr], groups["truth"][tr] - ref[tr], people[tr], x[te])
        pred[te] = ref[te] + shift
        checks.append(
            dict(
                fold=fold["fold"],
                training_groups=int(tr.sum()),
                training_registrations=len(fold["train"]),
                test_groups=int(te.sum()),
                rank=rank,
                normal_equation_difference=error,
            )
        )
    require(np.isfinite(pred).all(), "Incomplete held-out regression")
    return pred, checks


def summarize(values, weights):
    """values has shape (seed, registration, pressure). Paired contrasts use signed loss differences."""
    means = values.mean(axis=0)
    boot = (weights[1:] @ means) / weights[1:].sum(axis=1, keepdims=True)
    return dict(
        mean=means.mean(axis=0).tolist(),
        seed_SD=values.mean(axis=1).std(axis=0, ddof=1).tolist(),
        paired_cluster_percentiles=np.quantile(boot, [0.025, 0.975], axis=0).tolist(),
    )


def losses_by_registration(data, forecasts, people):
    indices = [np.flatnonzero(data["subject_id"] == person) for person in people]
    require(all(len(i) for i in indices), "Missing registration")
    curves = {}
    for method in sorted({m for _, m in forecasts}):
        ae = np.abs(np.stack([forecasts[s, method] for s in SEEDS]) - data["truth"])
        curves[method] = np.stack([ae[:, i].mean(axis=1) for i in indices], axis=1)
    return curves


def summarize_methods(curves, weights):
    results = {}
    for method, v in curves.items():
        summary = {"absolute": summarize(v, weights)}
        for base in CNN:
            summary["minus_CNN_" + base] = summarize(v - curves[base], weights)
        results[method] = summary
    contrasts = {}
    for full, scalar in (
        ("PDA", "NW_PDA"),
        ("PDAF", "NW_PDAF"),
        ("NW_PDAF", "NW_PDA"),
        ("personal", "BC"),
    ):
        if full in curves and scalar in curves:
            contrasts[full + "_minus_" + scalar] = summarize(curves[full] - curves[scalar], weights)
    for full, scalar in (("pooled", "NW_PDA"), ("personal", "NW_PDAF")):
        contrasts[full + "_minus_" + scalar] = summarize(curves[full] - curves[scalar], weights)
    return dict(methods=results, paired=contrasts)


def analyze(cohort, results, fresh, link_digest):
    cohort, results, fresh, link_digest = map(external, (cohort, results, fresh, link_digest))
    inputs = StudyInputs(cohort, results, fresh)
    for name in ("subjects_manifest.json", "linked_ids_private.json"):
        inputs.record(contained(cohort, name))
    manifest, links = check_cohort(cohort, link_digest)
    data = metadata(cohort, manifest, inputs)
    people = np.unique(data["subject_id"])
    weights = cluster_weights(people, links, 2000)
    forecasts = load_predictions(manifest, data, results, fresh, inputs)
    groups, grouped, _ = static_candidates(data, forecasts)
    require(
        len(groups["truth"]) == 695 and len(people) - len(links) == 185, "Unexpected group coverage"
    )
    group_loss = losses_by_registration(groups, grouped, people)
    window_loss = losses_by_registration(data, forecasts, people)
    features = regression_features(cohort, manifest, groups)
    pred, checks = secondary_regression(manifest, groups, features)
    regression = losses_by_registration(groups, {(s, "regression"): pred for s in SEEDS}, people)[
        "regression"
    ]
    full, carry = group_loss["personal"], group_loss["carry"]
    secondary = {}
    for method, values in (
        ("regression", regression),
        ("full", full),
        ("carry", carry),
        ("full_minus_regression", full - regression),
        ("regression_minus_carry", regression - carry),
        ("full_minus_carry", full - carry),
    ):
        summary = summarize(values, weights)
        secondary[method] = dict(mean=summary["mean"], CI95=summary["paired_cluster_percentiles"])
    return dict(
        cohort=POLICY["population"],
        clusters=185,
        resamples=2000,
        pressure_order=["SBP", "DBP"],
        seeds=list(SEEDS),
        group=summarize_methods(group_loss, weights),
        window=summarize_methods(window_loss, weights),
        matched_budget=matched_ridge(cohort, manifest),
        secondary_regression=dict(
            extra_training_labels=True,
            test_posture_available_to_regression=True,
            folds=checks,
            results=secondary,
        ),
        verified_inputs=inputs.finish(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cohort", "results", "fresh", "link-digest", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    command(parser, analyze)
