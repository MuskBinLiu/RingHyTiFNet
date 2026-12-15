"""Matched-budget Static baselines and participant-clustered OOF evaluation.

Reconstructed timestamp groups are not verified cuff events. This module never
interprets timestamp differences as seconds. Row-level outputs stay private.
"""

from pathlib import Path
import argparse
import json
import numpy as np

import metrics_baselines as old

MANIFEST = "5450fbddab187bebcc493862a3483cad4d56636904d62cb70d0e28ef65d897ce"
CHECKPOINT = "26f4637dec60b1f68066e1ecb923bc5071da1472614bd31ce875418a79f02c7a"
SEEDS = list(range(20261126, 20261131))
BASES = ("carry", "calmedian", "ridge")
STAGES = ("P", "PF", "PDA", "PDAF", "BC", "NW_PDA", "NW_PDAF")
METHODS = BASES + STAGES
CONTRACT = Path(__file__).with_name("static_training_protocol.json")
PAIRS = [
    ("PDAF", "carry"),
    ("PDAF", "ridge"),
    ("PDAF", "calmedian"),
    ("PDAF", "BC"),
    ("PDAF", "PDA"),
    ("PDA", "P"),
    ("PF", "P"),
    ("PDAF", "NW_PDAF"),
    ("PDA", "NW_PDA"),
    ("NW_PDAF", "carry"),
    ("NW_PDAF", "NW_PDA"),
]
WEIGHTINGS = ("window_weighted", "subject_balanced", "group_then_subject_balanced")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_manifest(data_dir, fold):
    root, path, subjects, split = old.manifest_at(data_dir, fold)
    check(old.digest(path) == MANIFEST, "Static manifest differs from frozen preparation")
    check(len(subjects) == 184, "Static prepared participant count differs")
    for role in ("train", "validation", "test"):
        check(len(split[role]) == len(set(split[role])), "Duplicate role participant")
    return root, path, subjects, split


def load_rows(root, subjects, identifiers, role="evaluation"):
    check(role in ("evaluation", "calibration"), "Invalid row role")
    check(
        identifiers and len(identifiers) == len(set(identifiers)), "Empty or repeated participants"
    )
    parts = {
        k: []
        for k in (
            "subject_id",
            "window_id",
            "truth",
            "ref",
            "calmedian",
            "features",
            "candidate_id",
            "finger",
            "reference_finger",
            "position",
        )
    }
    root = Path(root).resolve(strict=True)
    for identifier in identifiers:
        record = subjects[identifier]
        path = (root / record["npz"]).resolve(strict=True)
        check(root in path.parents and path.suffix == ".npz", "NPZ outside data root")
        check(old.digest(path) == record["npz_sha256"], "NPZ hash mismatch")
        cal = np.asarray(record["calibration_indices"], dtype=np.int64)
        ev = np.asarray(record["evaluation_indices"], dtype=np.int64)
        ref = int(record["reference_index"])
        check(
            len(cal) > 0 and len(ev) > 0 and len(cal) <= 5 and ref in cal,
            "Empty/invalid calibration or evaluation",
        )
        check(
            len(set(cal)) == len(cal) and len(set(ev)) == len(ev) and not set(cal) & set(ev),
            "Role index overlap or duplication",
        )
        with np.load(path, allow_pickle=False) as a:
            fields = {
                k: np.asarray(a[k])
                for k in (
                    "bp",
                    "hr",
                    "di",
                    "window_id",
                    "timestamp",
                    "candidate_id",
                    "finger",
                    "position",
                )
            }
        bp = fields["bp"].astype(float)
        n = len(bp)
        check(bp.shape == (n, 2) and fields["di"].shape == (n, 6), "Invalid BP/DI shape")
        check(
            all(
                fields[k].shape == (n,)
                for k in ("hr", "window_id", "timestamp", "candidate_id", "finger", "position")
            ),
            "Invalid metadata shape",
        )
        check(
            min(cal.min(), ev.min()) >= 0 and max(cal.max(), ev.max()) < n,
            "Role index out of bounds",
        )
        check(len(set(fields["window_id"])) == n, "Duplicate stored window ID")
        check(
            set(fields["candidate_id"][cal]).isdisjoint(fields["candidate_id"][ev]),
            "Candidate shared across calibration and evaluation",
        )
        check(
            len(set(fields["candidate_id"][cal])) == 1 and len(set(fields["timestamp"][cal])) == 1,
            "Calibration spans candidate groups",
        )
        check(
            np.all(fields["timestamp"][ev] > fields["timestamp"][ref]),
            "Later-group timestamp ordering failure",
        )
        check(np.all(bp[cal] == bp[ref]), "Calibration BP is not a single paired label")
        check(
            np.all(fields["finger"][cal] == record["calibration_finger"])
            and fields["finger"][ref] == record["calibration_finger"],
            "Calibration finger mismatch",
        )
        ix = cal if role == "calibration" else ev
        reference = np.repeat(bp[ref][None, :], len(ix), axis=0)
        features = np.column_stack(
            (reference, fields["hr"][ix], fields["hr"][ix] - fields["hr"][ref], fields["di"][ix])
        )
        median = np.repeat(np.median(bp[cal], axis=0)[None, :], len(ix), axis=0)
        check(
            all(np.isfinite(a).all() for a in (bp[ix], features, median)),
            "Nonfinite selected labels or features",
        )
        values = (
            np.repeat(identifier, len(ix)),
            fields["window_id"][ix],
            bp[ix],
            reference,
            median,
            features,
            fields["candidate_id"][ix],
            fields["finger"][ix],
            np.repeat(fields["finger"][ref], len(ix)),
            fields["position"][ix],
        )
        for key, value in zip(parts, values):
            parts[key].append(value)
    data = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    check(
        len(set(zip(data["subject_id"], data["window_id"]))) == len(data["truth"]),
        "Duplicate selected window key",
    )
    return data


def output_dir(path, root):
    out = Path(path).resolve()
    root = Path(root).resolve()
    check(out != root and root not in out.parents, "Output cannot be inside prepared data")
    out.mkdir(parents=True, exist_ok=False)
    return out


def baseline_predictions(record, data):
    predictions = {
        "carry": data["ref"],
        "calmedian": data["calmedian"],
        "ridge": old.predict_ridge(record["ridge_fit"], data["features"], data["ref"]),
    }
    for value in predictions.values():
        check(np.array_equal(value, data["ref"]), "Single-label residual baseline must equal carry")
    return predictions


def fit_command(args):
    root, path, subjects, split = load_manifest(args.data_dir, args.fold)
    out = output_dir(args.out_dir, root)
    train = load_rows(root, subjects, split["train"], "calibration")
    validation = load_rows(root, subjects, split["validation"])
    check(
        np.array_equal(train["truth"], train["ref"]),
        "Residual Ridge target must be zero under frozen single-label calibration",
    )
    fitted, candidates = old.select_ridge(train, validation)
    check(
        np.count_nonzero(fitted["coefficient"]) == 0
        and np.count_nonzero(fitted["intercept_delta"]) == 0,
        "Unexpected nonzero residual fit",
    )
    record = {
        "fold": args.fold,
        "manifest_sha256": old.digest(path),
        "contract_sha256": old.digest(CONTRACT),
        "features": old.FEATURES,
        "ridge_fit": fitted,
        "validation_alpha_candidates": candidates,
        "training_role": "calibration_indices_only",
        "training_participants": len(split["train"]),
        "training_windows": len(train["truth"]),
        "validation_participants": len(split["validation"]),
        "validation_windows": len(validation["truth"]),
        "alpha_selection_uses_test": False,
        "fit_written_before_test_read": True,
        "residual_training_target_identically_zero": True,
        "interpretation": "All selected calibration windows share one BP pair; residual Ridge and calibration median equal carry-forward exactly. This is a degenerate matched-budget comparator, not evidence of learned change tracking.",
        "standardization": "Training-only participant-weighted population mean/SD; zero SD replaced by one.",
        "ridge_objective": "Training participant weights sum to one per person; squared residual error + alpha times squared coefficient norm; unpenalized intercept.",
    }
    old.write_json(out / "baseline_fit.json", record)
    test = load_rows(root, subjects, split["test"])
    predictions = baseline_predictions(record, test)
    old.write_predictions(out / "baseline_predictions.csv", test, predictions)
    summary = evaluate(test, predictions, args.bootstrap, args.seed)
    summary.update(
        status="static_calibration_budget_baselines_complete",
        fold=args.fold,
        manifest_sha256=old.digest(path),
        prediction_sha256=old.digest(out / "baseline_predictions.csv"),
        residual_ridge_degenerate=True,
        training_windows=len(train["truth"]),
    )
    old.write_json(out / "baseline_summary.json", summary)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "fold": args.fold,
                "participants": summary["participants"],
                "windows": summary["windows"],
                "residual_ridge_degenerate": True,
            }
        ),
        flush=True,
    )


def read_baselines(path, data, fold, manifest_hash):
    path = Path(path)
    fit = json.loads((path.parent / "baseline_fit.json").read_text(encoding="utf-8"))
    summary = json.loads((path.parent / "baseline_summary.json").read_text(encoding="utf-8"))
    check(
        fit["fold"] == fold and fit["manifest_sha256"] == manifest_hash,
        "Baseline provenance differs",
    )
    check(fit["contract_sha256"] == old.digest(CONTRACT), "Baseline training contract differs")
    check(
        fit["training_role"] == "calibration_indices_only"
        and fit["residual_training_target_identically_zero"],
        "Baseline label budget differs",
    )
    check(summary["prediction_sha256"] == old.digest(path), "Baseline predictions changed")
    actual = old.read_predictions(path, data, BASES)
    expected = baseline_predictions(fit, data)
    for key in BASES:
        check(np.array_equal(actual[key], expected[key]), "Baseline CSV differs from frozen fit")
    return actual, fit


def read_models(path, data, fold, seed, manifest_hash):
    path = Path(path)
    config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    status = json.loads((path.parent / "status.json").read_text(encoding="utf-8"))
    check(
        config["fold"] == fold
        and config["seed"] == seed
        and config["manifest_sha256"] == manifest_hash,
        "Model run provenance differs",
    )
    check(config["contract_sha256"] == old.digest(CONTRACT), "Model training contract differs")
    check(
        config["checkpoint_sha256"] == CHECKPOINT
        and config["pooled_targets"] == "calibration_indices of train subjects only",
        "Model source or label budget differs",
    )
    check(
        status["status"] == "complete" and status["predictions_sha256"] == old.digest(path),
        "Model run incomplete or predictions changed",
    )
    predictions = old.read_predictions(path, data, STAGES)
    check(all(np.isfinite(v).all() for v in predictions.values()), "Nonfinite model prediction")
    return predictions, config


def participant_error_arrays(data, errors):
    ids = data["subject_id"]
    people = np.unique(ids)
    groups = [np.flatnonzero(ids == p) for p in people]
    sizes = np.asarray([len(g) for g in groups])
    sums = np.asarray([errors[g].sum(axis=0) for g in groups])
    means = sums / sizes[:, None]
    balanced = np.asarray(
        [
            np.mean(
                [
                    errors[g][data["candidate_id"][g] == event].mean(axis=0)
                    for event in np.unique(data["candidate_id"][g])
                ],
                axis=0,
            )
            for g in groups
        ]
    )
    return sizes, sums, means, balanced


def error_summary(data, errors, bootstrap, seed):
    check(
        bootstrap > 0 and len(data["truth"]) > 0 and errors,
        "Empty errors or invalid bootstrap count",
    )
    people = np.unique(data["subject_id"])
    draws = np.random.default_rng(seed).integers(len(people), size=(bootstrap, len(people)))
    result = {"methods": {}, "paired_differences": {}}
    samples = {}
    for method, error in errors.items():
        error = np.asarray(error, dtype=float)
        check(
            error.shape == (len(data["truth"]), 2)
            and np.isfinite(error).all()
            and (error >= 0).all(),
            "Invalid absolute error array",
        )
        sizes, sums, means, balanced = participant_error_arrays(data, error)
        values = {
            "window_weighted": error.mean(axis=0),
            "subject_balanced": means.mean(axis=0),
            "group_then_subject_balanced": balanced.mean(axis=0),
        }
        samples[method] = {
            "window_weighted": sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None],
            "subject_balanced": means[draws].mean(axis=1),
            "group_then_subject_balanced": balanced[draws].mean(axis=1),
        }
        result["methods"][method] = {}
        for j, bp in enumerate(("sbp", "dbp")):
            entry = {}
            for weighting in WEIGHTINGS:
                entry[weighting + "_mae"] = float(values[weighting][j])
                entry[weighting + "_mae_ci95"] = np.quantile(
                    samples[method][weighting][:, j], [0.025, 0.975]
                ).tolist()
            result["methods"][method][bp] = entry
    for left, right in PAIRS:
        if left not in errors or right not in errors:
            continue
        entry = {
            "left": left,
            "right": right,
            "sign": "left MAE minus right MAE; negative favors left",
        }
        for j, bp in enumerate(("sbp", "dbp")):
            entry[bp] = {}
            for weighting in WEIGHTINGS:
                diff = samples[left][weighting][:, j] - samples[right][weighting][:, j]
                entry[bp][weighting] = {
                    "difference": result["methods"][left][bp][weighting + "_mae"]
                    - result["methods"][right][bp][weighting + "_mae"],
                    "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
                }
        result["paired_differences"][left + "_minus_" + right] = entry
    result["uncertainty"] = {
        "method": "Paired participant-cluster percentile bootstrap",
        "repetitions": bootstrap,
        "seed": seed,
        "scope": "Conditional on fitted models/seeds; no unconditional retraining uncertainty; unadjusted descriptive intervals.",
        "group_weighting": "Average windows within each reconstructed candidate, then candidates within each participant, then participants equally.",
    }
    return result


def subgroup_masks(data):
    return {
        "same_finger": data["finger"] == data["reference_finger"],
        "other_finger": data["finger"] != data["reference_finger"],
        **{"position_" + p: data["position"] == p for p in ("sit", "lay", "stand")},
    }


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def direction_classes(data, prediction, column):
    actual = data["truth"][:, column] - data["ref"][:, column]
    predicted = prediction[:, column] - data["ref"][:, column]
    nonzero = actual != 0
    up = actual > 0
    down = actual < 0
    correct = np.sign(actual) == np.sign(predicted)
    uprec = float(correct[up].mean()) if up.any() else None
    downrec = float(correct[down].mean()) if down.any() else None
    return {
        "true_up_windows": int(up.sum()),
        "true_down_windows": int(down.sum()),
        "true_zero_windows": int((~nonzero).sum()),
        "majority_direction_fraction": float(max(up.sum(), down.sum()) / nonzero.sum())
        if nonzero.any()
        else None,
        "up_recall": uprec,
        "down_recall": downrec,
        "balanced_accuracy": float((uprec + downrec) / 2)
        if uprec is not None and downrec is not None
        else None,
        "interpretation": "Predicted zero is discordant when truth changes; 50 percent is not assumed to be a chance benchmark.",
    }


def evaluate(data, predictions, bootstrap, seed):
    result = old.evaluate_predictions(data, predictions, bootstrap, seed)
    errors = {k: np.abs(v - data["truth"]) for k, v in predictions.items()}
    primary = error_summary(data, errors, bootstrap, seed)
    for method in predictions:
        for j, bp in enumerate(("sbp", "dbp")):
            result["methods"][method][bp].update(primary["methods"][method][bp])
            result["methods"][method][bp]["direction_classes"] = direction_classes(
                data, predictions[method], j
            )
    result["paired_differences"] = primary["paired_differences"]
    result["uncertainty"] = primary["uncertainty"]
    result["primary_metric"] = "Participant-balanced window MAE, SBP and DBP separately"
    result["candidate_groups"] = len(set(zip(data["subject_id"], data["candidate_id"])))
    result["subgroups"] = {}
    for label, mask in subgroup_masks(data).items():
        if not mask.any():
            result["subgroups"][label] = {"participants": 0, "windows": 0}
            continue
        sub = subset(data, mask)
        preds = {k: v[mask] for k, v in predictions.items()}
        # No significance tests; per-subset people can overlap other subsets.
        info = old.evaluate_predictions(sub, preds, bootstrap, seed)
        serr = error_summary(
            sub, {k: np.abs(v - sub["truth"]) for k, v in preds.items()}, bootstrap, seed
        )
        for key in preds:
            for j, bp in enumerate(("sbp", "dbp")):
                info["methods"][key][bp].update(serr["methods"][key][bp])
                info["methods"][key][bp]["direction_classes"] = direction_classes(
                    sub, preds[key], j
                )
        info["paired_differences"] = serr["paired_differences"]
        result["subgroups"][label] = info
    result["scope"] = (
        "Reconstructed timestamp-group evaluation; not verified original cuff identities or physical chronology."
    )
    result["subgroup_caution"] = (
        "All prespecified hand and target-posture subsets reported; participants may appear in multiple subsets; no causal posture-effect claim."
    )
    return result


def compare_command(args):
    root, path, subjects, split = load_manifest(args.data_dir, args.fold)
    mh = old.digest(path)
    data = load_rows(root, subjects, split["test"])
    predictions, fit = read_baselines(args.baseline_file, data, args.fold, mh)
    models, config = read_models(args.model_file, data, args.fold, args.seed, mh)
    predictions.update(models)
    expected = sum(len(subjects[s]["calibration_indices"]) for s in split["train"])
    check(
        fit["training_windows"] == expected and config["training_windows"] == expected,
        "Training label counts differ",
    )
    result = evaluate(data, predictions, args.bootstrap, args.seed)
    result.update(
        status="static_fold_comparison_complete",
        fold=args.fold,
        seed=args.seed,
        manifest_sha256=mh,
        baseline_prediction_sha256=old.digest(args.baseline_file),
        model_prediction_sha256=old.digest(args.model_file),
        checkpoint_sha256=config["checkpoint_sha256"],
        contract_sha256=config["contract_sha256"],
    )
    out = output_dir(args.out_dir, root)
    old.write_json(out / "comparison_summary.json", result)
    old.write_predictions(out / "paired_predictions.csv", data, predictions)
    print(
        json.dumps(
            {
                "status": result["status"],
                "participants": result["participants"],
                "windows": result["windows"],
            }
        ),
        flush=True,
    )


def mean_sd(values):
    if any(v is None for v in values):
        return {"mean": None, "sd": None, "defined_runs": sum(v is not None for v in values)}
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "defined_runs": len(values),
    }


def add_seed_metrics(summary, per_seed):
    for method in summary["methods"]:
        for bp in ("sbp", "dbp"):
            target = summary["methods"][method][bp]
            entries = [s["methods"][method][bp] for s in per_seed]
            for weighting in WEIGHTINGS:
                key = weighting + "_mae"
                target[key + "_across_seeds"] = mean_sd([e[key] for e in entries])
            target["delta_pooled_correlation_across_seeds"] = mean_sd(
                [e["delta_pooled_correlation"] for e in entries]
            )
            target["within_person_demeaned_r_across_seeds"] = mean_sd(
                [e["delta_repeated_measures_correlation"]["r"] for e in entries]
            )
            target["direction_concordance_across_seeds"] = mean_sd(
                [e["directional_concordance"]["proportion"] for e in entries]
            )
            target["direction_balanced_accuracy_across_seeds"] = mean_sd(
                [e["direction_classes"]["balanced_accuracy"] for e in entries]
            )


def aggregate_command(args):
    check(
        args.seeds == SEEDS,
        "Aggregate requires exactly the five frozen target-training seeds in order",
    )
    root = Path(args.data_dir).resolve(strict=True)
    mh = old.digest(root / "subjects_manifest.json")
    check(mh == MANIFEST, "Manifest hash differs")
    manifest = json.loads((root / "subjects_manifest.json").read_text(encoding="utf-8"))
    folds = sorted(f["fold"] for f in manifest["folds"])
    check(folds == list(range(5)), "Five distinct folds required")
    expected_people = {s["id"] for s in manifest["subjects"]}
    results = Path(args.results_root).resolve(strict=True)
    out = output_dir(args.out_dir, root)
    canonical = None
    average_errors = None
    first_predictions = None
    contract = None
    per_seed = []
    inputs = []
    max_changes = {m: 0.0 for m in METHODS}
    for seed in args.seeds:
        parts = []
        predictions_by_method = {m: [] for m in METHODS}
        seen = set()
        for fold in folds:
            _, _, subjects, split = load_manifest(root, fold)
            check(not seen & set(split["test"]), "Participant in multiple test folds")
            seen.update(split["test"])
            data = load_rows(root, subjects, split["test"])
            basefile = results / "baselines" / f"fold{fold}" / "baseline_predictions.csv"
            modelfile = results / "models" / f"fold{fold}_seed{seed}" / "model_predictions.csv"
            preds, fit = read_baselines(basefile, data, fold, mh)
            models, config = read_models(modelfile, data, fold, seed, mh)
            if contract is None:
                contract = config["contract_sha256"]
            check(config["contract_sha256"] == contract, "Training contract differs across runs")
            count = sum(len(subjects[s]["calibration_indices"]) for s in split["train"])
            check(
                fit["training_windows"] == count and config["training_windows"] == count,
                "Train label budget mismatch",
            )
            preds.update(models)
            parts.append(data)
            for method in METHODS:
                predictions_by_method[method].append(preds[method])
            inputs.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "model_prediction_sha256": old.digest(modelfile),
                    "baseline_prediction_sha256": old.digest(basefile),
                    "model_config_sha256": old.digest(modelfile.parent / "config.json"),
                    "baseline_fit_sha256": old.digest(basefile.parent / "baseline_fit.json"),
                }
            )
        check(seen == expected_people, "Incomplete OOF participant coverage")
        data = {k: np.concatenate([part[k] for part in parts], axis=0) for k in parts[0]}
        check(
            len(data["truth"]) == 4368 and len(np.unique(data["subject_id"])) == 184,
            "OOF size mismatch",
        )
        check(len(set(zip(data["subject_id"], data["window_id"]))) == 4368, "OOF duplicate keys")
        predictions = {m: np.concatenate(v, axis=0) for m, v in predictions_by_method.items()}
        if canonical is None:
            canonical = data
            first_predictions = predictions
        else:
            check(
                all(np.array_equal(data[k], canonical[k]) for k in data),
                "OOF labels/metadata differ across seeds",
            )
        errors = {m: np.abs(predictions[m] - data["truth"]) for m in METHODS}
        if average_errors is None:
            average_errors = {m: v / len(SEEDS) for m, v in errors.items()}
        else:
            for m in METHODS:
                average_errors[m] += errors[m] / len(SEEDS)
        for m in METHODS:
            max_changes[m] = max(
                max_changes[m], float(np.max(np.abs(predictions[m] - first_predictions[m])))
            )
        summary = evaluate(data, predictions, args.bootstrap, seed)
        summary.update(seed=seed, status="five_fold_oof_complete")
        per_seed.append(summary)
        old.write_json(out / f"seed_{seed}_summary.json", summary)
    aggregate = error_summary(canonical, average_errors, args.bootstrap, args.bootstrap_seed)
    add_seed_metrics(aggregate, per_seed)
    aggregate["subgroups"] = {}
    for name, mask in subgroup_masks(canonical).items():
        if not mask.any():
            aggregate["subgroups"][name] = {"participants": 0, "windows": 0}
            continue
        sub = subset(canonical, mask)
        errors = {m: e[mask] for m, e in average_errors.items()}
        info = error_summary(sub, errors, args.bootstrap, args.bootstrap_seed)
        add_seed_metrics(info, [s["subgroups"][name] for s in per_seed])
        info.update(participants=len(np.unique(sub["subject_id"])), windows=len(sub["truth"]))
        aggregate["subgroups"][name] = info
    aggregate.update(
        status="complete_five_fold_five_seed_static_comparison",
        participants=184,
        windows=4368,
        folds=folds,
        seeds=SEEDS,
        manifest_sha256=mh,
        contract_sha256=contract,
        checkpoint_sha256=CHECKPOINT,
        source_pretraining_repeated=False,
        aggregation="Average absolute losses across seeds, then participant-bootstrap the resulting paired losses; no prediction ensemble.",
        primary_metric="Participant-balanced SBP and DBP MAE, separately",
        inputs=inputs,
        max_prediction_difference_from_first_seed_mmhg=max_changes,
        residual_ridge="Identically zero calibration residual targets make Ridge equal carry-forward; not learned change tracking.",
        scope="Held-out analysis of 184 of the 187 Static registrations using reconstructed groups. First-cuff chronology was not verified.",
        secondary_metrics="Per-seed files report every magnitude stratum, direction counts and posture/hand subset; no stratum selected by outcome.",
        delta_mae_note="Subtracting a common calibration BP makes delta MAE equal absolute-BP MAE.",
    )
    old.write_json(out / "aggregate_summary.json", aggregate)
    print(
        json.dumps(
            {
                "status": aggregate["status"],
                "participants": 184,
                "windows": 4368,
                "folds": 5,
                "seeds": 5,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "compare", "aggregate"):
        p = sub.add_parser(command)
        p.add_argument("--data-dir", type=Path, required=True)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--bootstrap", type=int, default=2000)
        if command == "aggregate":
            p.add_argument("--results-root", type=Path, required=True)
            p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
            p.add_argument("--bootstrap-seed", type=int, default=20261126)
        else:
            p.add_argument("--fold", type=int, required=True)
            p.add_argument("--seed", type=int, default=20261126)
        if command == "compare":
            p.add_argument("--model-file", type=Path, required=True)
            p.add_argument("--baseline-file", type=Path, required=True)
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    check(args.bootstrap > 0, "Bootstrap must be positive")
    {"fit": fit_command, "compare": compare_command, "aggregate": aggregate_command}[args.command](
        args
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Study command stopped ({type(exc).__name__}). Check the protected paths and protocol inputs."
        ) from None
