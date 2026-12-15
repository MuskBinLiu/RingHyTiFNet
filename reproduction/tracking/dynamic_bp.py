"""Analyze all Dynamic records. No activity annotation or exercise filter is required."""

import argparse
from pathlib import Path
import numpy as np

from tracking_common import (
    PRESSURES,
    SEEDS,
    StudyInputs,
    changes_by_seed,
    command,
    evidence,
    external,
)
from statistics_core import analyze_units, dynamic_blocks, require


def all_activity(data, predictions):
    """Within-person tracking on every test window, including windows crossing block boundaries."""
    people, counts = np.unique(data["subject_id"], return_counts=True)
    require(len(predictions) == len(SEEDS), "Expected five seed predictions")
    result = dict(
        participants=len(people),
        test_windows=int(counts.sum()),
        test_windows_per_participant_range=[int(counts.min()), int(counts.max())],
        target_seeds=list(SEEDS),
        bootstrap_draws=10000,
        bootstrap_seed=20261211,
    )
    draws = np.random.default_rng(20261211).integers(len(people), size=(10000, len(people)))

    def summarize(values, indices):
        return {
            "mean": float(values.mean()),
            "paired_subject_bootstrap_ci95": np.percentile(
                values[indices].mean(axis=1), [2.5, 97.5]
            ).tolist(),
        }

    for j, bp in enumerate(PRESSURES):
        outcomes, changes = [], []
        for person in people:
            ix = np.flatnonzero(data["subject_id"] == person)
            ix = ix[np.argsort(data["timestamp"][ix])]
            t = data["timestamp"][ix].astype(float)
            y = data["truth"][ix, j]
            p = np.column_stack([s["PDAF"][ix, j] for s in predictions])
            require(
                np.isfinite(y).all() and np.isfinite(p).all() and np.all(np.diff(t) > 0),
                "Non-finite values or repeated time",
            )
            high = y > np.median(y)
            require(
                high.any() and (~high).any() and np.all(p.std(axis=0) > 0),
                "Tracking requires varying labels and predictions",
            )
            observed = y[high].mean() - y[~high].mean()
            predicted = p[high].mean(axis=0) - p[~high].mean(axis=0)
            r = np.mean([np.corrcoef(y, estimate)[0, 1] for estimate in p.T])
            outcomes.append([observed, predicted.mean(), observed - predicted.mean(), r])
            dy = np.diff(y)
            keep = (np.diff(t) == 10000) & (dy != 0)
            if keep.any():
                concordant = np.sign(np.diff(p, axis=0)[keep]) == np.sign(dy[keep, None])
                changes.append((keep.sum(), concordant.mean()))
        values = np.asarray(outcomes)
        keys = (
            "observed_high_minus_low_mmHg",
            "predicted_high_minus_low_mmHg",
            "observed_minus_predicted_mmHg",
            "within_person_pearson_r",
        )
        out = {k: summarize(values[:, i], draws) for i, k in enumerate(keys)}
        out["within_person_r_median_and_iqr"] = np.percentile(values[:, 3], [50, 25, 75]).tolist()
        out["participants_with_nonzero_10s_changes"] = len(changes)
        out["nonzero_10s_changes"] = int(sum(n for n, _ in changes))
        if changes:
            rates = np.array([rate for _, rate in changes])
            step_draws = (
                draws
                if len(changes) == len(people)
                else np.random.default_rng(20261211).integers(
                    len(changes), size=(10000, len(changes))
                )
            )
            out["direction_agreement_10s"] = summarize(rates, step_draws)
        result[bp] = out
    return result


def read_fits(data, runs, folds, columns, inputs):
    for seed in SEEDS:
        values = {m: np.full_like(data["truth"], np.nan) for m in columns}
        seen = np.zeros(len(data["truth"]), dtype=int)
        for fold in sorted(folds):
            run, _, status = runs[(fold, seed)]
            ix, pred = evidence.read_predictions(
                run / "model_predictions.csv", data, folds[fold]["test"], columns, inputs
            )
            require(len(ix) == status["prediction_rows"], "Inconsistent run size")
            for method, rows in pred.items():
                values[method][ix] = rows
            seen[ix] += 1
        require(np.all(seen == 1), "Each held-out window must occur exactly once")
        yield values


def analyze(cohort, results, scalar_results=None):
    cohort, results = external(cohort), external(results)
    if scalar_results is not None:
        scalar_results = external(scalar_results)
    inputs = StudyInputs(cohort, results, scalar_results)
    meta, people, folds = evidence.manifest(cohort, "dynamic", inputs)
    for directory in (results, scalar_results):
        if directory is not None:
            require(
                directory in external(directory / "models").parents, "Unexpected model directory"
            )
    fitted = evidence.gate_runs(results, "dynamic", evidence.DYNAMIC_MANIFEST, folds, inputs)
    if scalar_results is not None:
        scalar = evidence.gate_runs(scalar_results, "nw", evidence.DYNAMIC_MANIFEST, folds, inputs)
    data = evidence.metadata(cohort, meta, people, "dynamic", inputs)
    columns = {m: m for m in ("PDAF", "PDA", "BC", "P", "PF")}
    predictions = list(read_fits(data, fitted, folds, columns, inputs))
    if scalar_results is not None:
        for seed_pred, extra in zip(
            predictions, read_fits(data, scalar, folds, {"NW_PDAF": "PDAF"}, inputs)
        ):
            seed_pred.update(extra)

    # Collapse all five runs on identical keys in one pass. Keep seed values separate.
    packed = {}
    for i, pred in enumerate(predictions):
        pred["carry"] = data["ref"]
        for name, v in pred.items():
            packed[i, name] = v
    units, averages, coverage = dynamic_blocks(data, packed, 10000, 30000)
    require(
        len(units["truth"]) == 6521 and len(np.unique(units["subject_id"])) == 100,
        "Unexpected 30-second block coverage",
    )
    blocks = [{m: averages[i, m] for m in predictions[i]} for i in range(len(SEEDS))]
    block_summary, _ = analyze_units(units, blocks, 2000, 20261127)
    result = {
        "seed_order": list(SEEDS),
        "coverage": coverage,
        "blocks": block_summary,
        "all_activity": all_activity(data, predictions),
        "window_change": changes_by_seed(data, predictions),
    }
    result["verified_inputs"] = inputs.finish()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cohort", "results", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--scalar-results", type=Path)
    command(parser, analyze)
