"""Fixed-split calibration baselines and participant-clustered pilot evaluation.

NumPy weighted standardization equals population-variance StandardScaler with
sample weights. Ridge minimizes sum(w * squared residual) + alpha * ||coef||^2;
each training participant's weights sum to one, and the intercept is unpenalized.
No test labels are read until training/validation-only alpha selection is finished.
Private row CSVs contain pseudonymous IDs; summaries contain aggregate counts only.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

ALPHAS = (0.1, 1.0, 10.0, 100.0)
FEATURES = [
    "reference_sbp",
    "reference_dbp",
    "target_hr",
    "delta_hr",
    "age",
    "height",
    "weight",
    "stored_bmi",
    "male",
    "female",
]
BASE_METHODS = ("carry", "calmedian", "ridge")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def manifest_at(data_dir, fold):
    root = Path(data_dir).resolve(strict=True)
    path = root / "subjects_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    subjects = {s["id"]: s for s in manifest["subjects"]}
    if len(subjects) != len(manifest["subjects"]):
        raise ValueError("duplicate subject identifiers")
    folds = [f for f in manifest["folds"] if f["fold"] == fold]
    if len(folds) != 1:
        raise ValueError("fold missing or duplicated")
    selected = folds[0]
    roles = [set(selected[r]) for r in ("train", "validation", "test")]
    if any(not r for r in roles) or set.union(*roles) != set(subjects):
        raise ValueError("incomplete fold partition")
    if any(roles[a] & roles[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("participant leakage between roles")
    return root, path, subjects, selected


def load_role(root, subjects, identifiers):
    parts = {k: [] for k in ("subject_id", "window_id", "truth", "ref", "calmedian", "features")}
    for identifier in identifiers:
        subject = subjects[identifier]
        path = (root / subject["npz"]).resolve(strict=True)
        if root not in path.parents or path.suffix != ".npz":
            raise ValueError("NPZ path outside dataset")
        if subject.get("npz_sha256") and digest(path) != subject["npz_sha256"]:
            raise ValueError("NPZ hash mismatch")
        cal = np.asarray(subject["calibration_indices"], dtype=int)
        ev = np.asarray(subject["evaluation_indices"], dtype=int)
        ref_index = int(subject["reference_index"])
        if not len(cal) or not len(ev) or set(cal) & set(ev) or ref_index not in cal:
            raise ValueError("invalid calibration/evaluation partition")
        if len(set(cal)) != len(cal) or len(set(ev)) != len(ev):
            raise ValueError("duplicate calibration/evaluation index")
        with np.load(path, allow_pickle=False) as arrays:
            bp = np.asarray(arrays["bp"], dtype=float)
            hr = np.asarray(arrays["hr"], dtype=float)
            di = np.asarray(arrays["di"], dtype=float)
            windows = np.asarray(arrays["window_id"], dtype=np.int64)
            if bp.shape != (len(hr), 2) or di.shape != (len(hr), 6):
                raise ValueError("invalid BP or demographic shape")
            if np.any(cal < 0) or np.any(ev < 0) or max(cal.max(), ev.max()) >= len(bp):
                raise ValueError("invalid index bounds")
            reference = np.repeat(bp[ref_index][None, :], len(ev), axis=0)
            features = np.column_stack((reference, hr[ev], hr[ev] - hr[ref_index], di[ev]))
            truth = bp[ev]
            median = np.repeat(np.median(bp[cal], axis=0)[None, :], len(ev), axis=0)
            if not all(np.isfinite(a).all() for a in (features, truth, median)):
                raise ValueError("nonfinite model input or label; no silent row filtering")
            parts["subject_id"].append(np.repeat(identifier, len(ev)))
            parts["window_id"].append(windows[ev])
            parts["truth"].append(truth)
            parts["ref"].append(reference)
            parts["calmedian"].append(median)
            parts["features"].append(features)
    result = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    keys = list(zip(result["subject_id"], result["window_id"]))
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate prediction keys")
    return result


def subject_weights(ids):
    _, inverse, sizes = np.unique(ids, return_inverse=True, return_counts=True)
    return 1.0 / sizes[inverse]


def fit_ridge(features, delta, ids, alpha):
    weights = subject_weights(ids)
    mean = np.average(features, axis=0, weights=weights)
    variance = np.average((features - mean) ** 2, axis=0, weights=weights)
    scale = np.sqrt(variance)
    scale[scale < 1e-12] = 1.0
    x = (features - mean) / scale
    intercept = np.average(delta, axis=0, weights=weights)
    coef = np.linalg.solve(
        x.T @ (x * weights[:, None]) + alpha * np.eye(x.shape[1]),
        x.T @ ((delta - intercept) * weights[:, None]),
    )
    return {
        "alpha": float(alpha),
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "coefficient": coef.tolist(),
        "intercept_delta": intercept.tolist(),
    }


def predict_ridge(fitted, features, reference):
    return (
        ((features - np.asarray(fitted["feature_mean"])) / np.asarray(fitted["feature_scale"]))
        @ np.asarray(fitted["coefficient"])
        + np.asarray(fitted["intercept_delta"])
        + reference
    )


def subject_balanced_mae(truth, prediction, ids):
    return np.average(np.abs(prediction - truth), axis=0, weights=subject_weights(ids))


def select_ridge(train, validation):
    candidates = []
    models = []
    for alpha in ALPHAS:
        fitted = fit_ridge(
            train["features"], train["truth"] - train["ref"], train["subject_id"], alpha
        )
        prediction = predict_ridge(fitted, validation["features"], validation["ref"])
        per_bp = subject_balanced_mae(validation["truth"], prediction, validation["subject_id"])
        candidates.append(
            {
                "alpha": alpha,
                "validation_subject_balanced_mae": per_bp.tolist(),
                "selection_score_mean_sbp_dbp": float(per_bp.mean()),
            }
        )
        models.append(fitted)
    # Exact score ties choose the first (smallest) alpha in the predeclared grid.
    index = min(range(len(candidates)), key=lambda i: candidates[i]["selection_score_mean_sbp_dbp"])
    return models[index], candidates


def correlation(a, b):
    a = np.asarray(a, dtype=float) - np.mean(a)
    b = np.asarray(b, dtype=float) - np.mean(b)
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else None


def repeated_measures_correlation(a, b, groups):
    aa = []
    bb = []
    used = 0
    for indices in groups:
        if len(indices) < 2:
            continue
        aa.extend(a[indices] - a[indices].mean())
        bb.extend(b[indices] - b[indices].mean())
        used += 1
    return {
        "r": correlation(aa, bb) if aa else None,
        "participants_with_two_or_more_windows": used,
        "windows": len(aa),
        "method": "Pearson correlation after separate within-participant centering",
    }


def evaluate_predictions(data, predictions, bootstrap=2000, seed=20261126):
    if bootstrap < 1:
        raise ValueError("bootstrap repetitions must be positive")
    ids = data["subject_id"]
    truth = data["truth"]
    reference = data["ref"]
    people = np.unique(ids)
    groups = [np.flatnonzero(ids == person) for person in people]
    sizes = np.array([len(g) for g in groups])
    draws = np.random.default_rng(seed).integers(0, len(groups), size=(bootstrap, len(groups)))
    samples = {}
    output = {
        "participants": len(groups),
        "windows": len(ids),
        "methods": {},
        "uncertainty": {
            "method": "paired participant-cluster percentile bootstrap",
            "repetitions": bootstrap,
            "seed": seed,
            "scope": "Conditional on fixed predictions; does not include training-seed uncertainty.",
        },
        "interpretation": "Window strata use true absolute BP change and are descriptive; carry-forward error equals that change. No subgroup result alone establishes tracking.",
    }
    delta = truth - reference
    for method, prediction in predictions.items():
        prediction = np.asarray(prediction, dtype=float)
        if prediction.shape != truth.shape or not np.isfinite(prediction).all():
            raise ValueError("prediction shape or finiteness failure")
        error = np.abs(prediction - truth)
        sums = np.array([error[g].sum(axis=0) for g in groups])
        means = sums / sizes[:, None]
        window_samples = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None]
        subject_samples = means[draws].mean(axis=1)
        samples[method] = (window_samples, subject_samples)
        result = {}
        for bp, column in (("sbp", 0), ("dbp", 1)):
            actual_delta = delta[:, column]
            predicted_delta = prediction[:, column] - reference[:, column]
            nonzero = actual_delta != 0
            signed_correct = (np.sign(predicted_delta) == np.sign(actual_delta)) & nonzero
            strata = []
            absolute = np.abs(actual_delta)
            masks = (
                ("<5", absolute < 5),
                ("5-10", (absolute >= 5) & (absolute <= 10)),
                (">10", absolute > 10),
            )
            for label, mask in masks:
                strata.append(
                    {
                        "absolute_delta_mmhg": label,
                        "windows": int(mask.sum()),
                        "participants": int(len(np.unique(ids[mask]))),
                        "mae": float(error[mask, column].mean()) if mask.any() else None,
                    }
                )
            result[bp] = {
                "window_weighted_mae": float(error[:, column].mean()),
                "subject_balanced_mae": float(means[:, column].mean()),
                "window_weighted_mae_ci95": np.quantile(
                    window_samples[:, column], [0.025, 0.975]
                ).tolist(),
                "subject_balanced_mae_ci95": np.quantile(
                    subject_samples[:, column], [0.025, 0.975]
                ).tolist(),
                "delta_mae": float(np.abs(predicted_delta - actual_delta).mean()),
                "delta_mae_note": "Same reference subtraction makes this algebraically equal to absolute-BP prediction MAE.",
                "delta_pooled_correlation": correlation(actual_delta, predicted_delta),
                "delta_repeated_measures_correlation": repeated_measures_correlation(
                    actual_delta, predicted_delta, groups
                ),
                "directional_concordance": {
                    "proportion": float(signed_correct.sum() / nonzero.sum())
                    if nonzero.any()
                    else None,
                    "correct_windows": int(signed_correct.sum()),
                    "eligible_windows_true_delta_nonzero": int(nonzero.sum()),
                    "excluded_windows_true_delta_zero": int((~nonzero).sum()),
                    "predicted_zero_among_eligible": int(((predicted_delta == 0) & nonzero).sum()),
                },
                "stratified_mae": strata,
            }
        output["methods"][method] = result
    if "model" in predictions:
        output["paired_model_improvement"] = {}
        for comparator in predictions:
            if comparator == "model":
                continue
            entry = {"sign": "comparator MAE minus model MAE; positive favors model"}
            for bp, column in (("sbp", 0), ("dbp", 1)):
                entry[bp] = {}
                for weighting, index in (("window_weighted", 0), ("subject_balanced", 1)):
                    differences = (
                        samples[comparator][index][:, column] - samples["model"][index][:, column]
                    )
                    estimate = (
                        output["methods"][comparator][bp][weighting + "_mae"]
                        - output["methods"]["model"][bp][weighting + "_mae"]
                    )
                    entry[bp][weighting] = {
                        "difference": estimate,
                        "ci95": np.quantile(differences, [0.025, 0.975]).tolist(),
                    }
            output["paired_model_improvement"][comparator] = entry
    return output


def write_predictions(path, data, predictions):
    fields = ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"]
    fields += [method + "_" + bp for method in predictions for bp in ("sbp", "dbp")]
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (subject, window) in enumerate(zip(data["subject_id"], data["window_id"])):
            row = {
                "subject_id": str(subject),
                "window_id": int(window),
                "sbp": data["truth"][index, 0],
                "dbp": data["truth"][index, 1],
                "ref_sbp": data["ref"][index, 0],
                "ref_dbp": data["ref"][index, 1],
            }
            for method, prediction in predictions.items():
                row[method + "_sbp"], row[method + "_dbp"] = map(float, prediction[index])
            writer.writerow(row)


def read_predictions(path, data, methods, model=False, column_pairs=None):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    bykey = {(row["subject_id"], int(row["window_id"])): row for row in rows}
    expected = list(zip(map(str, data["subject_id"]), map(int, data["window_id"])))
    if len(bykey) != len(rows) or set(bykey) != set(expected):
        raise ValueError("prediction key coverage mismatch or duplicates")
    ordered = [bykey[key] for key in expected]
    for name, values in [
        ("sbp", data["truth"][:, 0]),
        ("dbp", data["truth"][:, 1]),
        ("ref_sbp", data["ref"][:, 0]),
        ("ref_dbp", data["ref"][:, 1]),
    ]:
        if name in ordered[0]:
            if not np.allclose([float(row[name]) for row in ordered], values, atol=1e-4, rtol=0):
                raise ValueError("prediction target/reference mismatch")
        elif not model:
            raise ValueError("baseline CSV lacks target/reference values")
    if column_pairs is None:
        column_pairs = {
            method: tuple(bp + "_pred" if model else method + "_" + bp for bp in ("sbp", "dbp"))
            for method in methods
        }
    return {
        method: np.asarray(
            [[float(row[column]) for column in column_pairs[method]] for row in ordered]
        )
        for method in methods
    }


def read_model_predictions(path, data):
    """Include prespecified pooled/bias-corrected comparators when supplied."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        fields = set(csv.DictReader(stream).fieldnames or [])
    pairs = {"model": ("sbp_pred", "dbp_pred")}
    for method in ("pooled", "biascorrected"):
        pair = (method + "_sbp", method + "_dbp")
        present = [column in fields for column in pair]
        if any(present) and not all(present):
            raise ValueError("partial optional prediction pair: " + method)
        if all(present):
            pairs[method] = pair
    return read_predictions(path, data, list(pairs), model=True, column_pairs=pairs)


def fit_command(args):
    root, manifest_path, subjects, fold = manifest_at(args.data_dir, args.fold)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    train = load_role(root, subjects, fold["train"])
    validation = load_role(root, subjects, fold["validation"])
    fitted, candidates = select_ridge(train, validation)
    fit_record = {
        "fold": args.fold,
        "manifest_sha256": digest(manifest_path),
        "features": FEATURES,
        "ridge_fit": fitted,
        "validation_alpha_candidates": candidates,
        "alpha_selection_uses_test": False,
        "standardization": "Training-only participant-weighted mean and population SD; zero SD replaced by one.",
        "ridge_objective": "sum of weighted squared delta-BP residuals + alpha*sum(coef^2); each training participant weight sums to1; unpenalized intercept",
        "training_windows": len(train["truth"]),
        "training_participants": len(fold["train"]),
        "validation_windows": len(validation["truth"]),
        "validation_participants": len(fold["validation"]),
    }
    # Persist the frozen fit before opening the test-role labels.
    write_json(out / "baseline_fit.json", fit_record)
    test = load_role(root, subjects, fold["test"])
    predictions = {
        "carry": test["ref"],
        "calmedian": test["calmedian"],
        "ridge": predict_ridge(fitted, test["features"], test["ref"]),
    }
    write_predictions(out / "baseline_predictions.csv", test, predictions)
    summary = evaluate_predictions(test, predictions, args.bootstrap, args.seed)
    summary.update(
        {
            "fold": args.fold,
            "status": "exploratory_fixed_split_baselines",
            "manifest_sha256": digest(manifest_path),
            "selected_alpha": fitted["alpha"],
            "prediction_sha256": digest(out / "baseline_predictions.csv"),
            "model_evaluated": False,
        }
    )
    write_json(out / "baseline_summary.json", summary)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "participants": summary["participants"],
                "windows": summary["windows"],
                "selected_alpha": fitted["alpha"],
            }
        )
    )


def evaluate_command(args):
    root, manifest_path, subjects, fold = manifest_at(args.data_dir, args.fold)
    baseline_dir = Path(args.baseline_dir)
    fit = json.loads((baseline_dir / "baseline_fit.json").read_text(encoding="utf-8"))
    if fit["fold"] != args.fold or fit["manifest_sha256"] != digest(manifest_path):
        raise ValueError("baseline fit provenance mismatch")
    test = load_role(root, subjects, fold["test"])
    predictions = read_predictions(baseline_dir / "baseline_predictions.csv", test, BASE_METHODS)
    expected = {
        "carry": test["ref"],
        "calmedian": test["calmedian"],
        "ridge": predict_ridge(fit["ridge_fit"], test["features"], test["ref"]),
    }
    if any(not np.allclose(predictions[k], expected[k], rtol=0, atol=1e-6) for k in BASE_METHODS):
        raise ValueError("baseline predictions do not match frozen fit")
    predictions.update(read_model_predictions(args.model_csv, test))
    summary = evaluate_predictions(test, predictions, args.bootstrap, args.seed)
    summary.update(
        {
            "fold": args.fold,
            "status": "exploratory_fixed_split_paired_comparison",
            "manifest_sha256": digest(manifest_path),
            "model_prediction_sha256": digest(args.model_csv),
            "baseline_prediction_sha256": digest(baseline_dir / "baseline_predictions.csv"),
        }
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "comparison_summary.json", summary)
    write_predictions(out / "paired_predictions.csv", test, predictions)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "participants": summary["participants"],
                "windows": summary["windows"],
            }
        )
    )


def self_test():
    # Independent-window replication of one participant must not alter a
    # participant-weighted fit. This catches accidentally window-weighted scaling.
    x = np.array([[0.0, 3.0], [2.0, 5.0], [10.0, 2.0]])
    y = np.column_stack((2 * x[:, 0] + 3, -x[:, 0] + 8))
    ids = np.array(["A", "A", "B"])
    first = fit_ridge(x, y, ids, 1.0)
    ix = np.array([0, 1, 2, 2, 2, 2])
    repeated = fit_ridge(x[ix], y[ix], ids[ix], 1.0)
    assert np.allclose(first["feature_mean"], repeated["feature_mean"])
    assert np.allclose(first["coefficient"], repeated["coefficient"])
    assert np.allclose(first["intercept_delta"], [14.0, 2.5])
    # Two subjects with different numbers of windows: window MAE and subject
    # MAE are intentionally different. Constant carry-forward has no delta r.
    data = {
        "subject_id": np.array(["A", "A", "A", "B"]),
        "window_id": np.arange(4),
        "truth": np.array([[100.0, 80.0], [102.0, 82.0], [104.0, 84.0], [120.0, 100.0]]),
        "ref": np.array([[100.0, 80.0]] * 4),
    }
    result = evaluate_predictions(data, {"carry": data["ref"], "model": data["truth"]}, 200, 7)
    assert np.isclose(result["methods"]["carry"]["sbp"]["window_weighted_mae"], 6.5)
    assert np.isclose(result["methods"]["carry"]["sbp"]["subject_balanced_mae"], 11.0)
    assert result["methods"]["carry"]["sbp"]["delta_pooled_correlation"] is None
    assert result["methods"]["model"]["sbp"]["delta_repeated_measures_correlation"]["r"] == 1.0
    assert (
        result["methods"]["model"]["sbp"]["directional_concordance"][
            "eligible_windows_true_delta_nonzero"
        ]
        == 3
    )
    assert result["methods"]["model"]["sbp"]["directional_concordance"]["proportion"] == 1.0
    assert (
        result["paired_model_improvement"]["carry"]["sbp"]["window_weighted"]["difference"] == 6.5
    )
    # Optional comparators must survive exact-key CSV matching, and a partial
    # pair must fail rather than silently dropping one pressure outcome.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="dynamic_optional_predictions_") as temp:
        path = Path(temp) / "predictions.csv"
        fields = [
            "subject_id",
            "window_id",
            "sbp_pred",
            "dbp_pred",
            "pooled_sbp",
            "pooled_dbp",
            "biascorrected_sbp",
            "biascorrected_dbp",
        ]
        rows = []
        for i in range(len(data["truth"])):
            rows.append(
                dict(
                    zip(
                        fields,
                        [
                            str(data["subject_id"][i]),
                            int(data["window_id"][i]),
                            *data["truth"][i],
                            *(data["truth"][i] + 2),
                            *(data["truth"][i] + 1),
                        ],
                    )
                )
            )
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(reversed(rows))
        optional = read_model_predictions(path, data)
        assert set(optional) == {"model", "pooled", "biascorrected"}
        checked = evaluate_predictions(data, {"carry": data["ref"], **optional}, 20, 7)
        assert (
            checked["paired_model_improvement"]["pooled"]["sbp"]["window_weighted"]["difference"]
            == 2.0
        )
        assert (
            checked["paired_model_improvement"]["biascorrected"]["dbp"]["window_weighted"][
                "difference"
            ]
            == 1.0
        )
        with path.open("w", newline="", encoding="utf-8") as stream:
            fields = fields[:-1]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        try:
            read_model_predictions(path, data)
        except ValueError as exc:
            assert "partial optional" in str(exc)
        else:
            raise AssertionError("partial comparator accepted")
    print(
        "self-test passed: participant weighting, intercept, unequal-window MAE, undefined correlation, direction denominator, paired sign"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    for command in ("fit", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--data-dir", type=Path, required=True)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--fold", type=int, default=0)
        p.add_argument("--seed", type=int, default=20261126)
        p.add_argument("--bootstrap", type=int, default=2000)
        if command == "evaluate":
            p.add_argument("--baseline-dir", type=Path, required=True)
            p.add_argument("--model-csv", type=Path, required=True)
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    if args.command == "self-test":
        self_test()
    elif args.command == "fit":
        fit_command(args)
    else:
        evaluate_command(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Study command stopped ({type(exc).__name__}). Check the protected paths and protocol inputs."
        ) from None
