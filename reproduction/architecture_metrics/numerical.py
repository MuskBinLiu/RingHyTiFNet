"""Shared-subject comparisons of all architecture stages; no file/model access."""

import numpy as np

CONFIGURATIONS = ("SCRATCH_FULL", "SCRATCH_RESNET", "SCRATCH_TCN", "NO_FREQ", "NO_DIFF")
STAGES = ("INITIAL", "INITIAL_F", "POOLED", "POOLED_F", "BC")
FULL_MAP = dict(zip(STAGES, ("P", "PF", "PDA", "PDAF", "BC")))
METHODS = (
    tuple("FULL_" + m for m in FULL_MAP.values())
    + tuple(c + "_" + s for c in CONFIGURATIONS for s in STAGES)
    + ("carry",)
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def mean_sd(values):
    if any(v is None for v in values):
        return {"mean": None, "sd": None, "defined_runs": sum(v is not None for v in values)}
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "defined_runs": len(values),
    }


def pairs():
    values = [(c + "_" + s, "FULL_" + FULL_MAP[s]) for c in CONFIGURATIONS for s in STAGES]
    for s in ("POOLED", "POOLED_F"):
        values += [
            (a + "_" + s, b + "_" + s)
            for a, b in (
                ("SCRATCH_FULL", "SCRATCH_RESNET"),
                ("SCRATCH_FULL", "SCRATCH_TCN"),
                ("SCRATCH_RESNET", "SCRATCH_TCN"),
            )
        ]
    for c in CONFIGURATIONS:
        values += [
            (c + "_INITIAL_F", c + "_INITIAL"),
            (c + "_POOLED_F", c + "_POOLED"),
            (c + "_POOLED", c + "_INITIAL"),
            (c + "_POOLED_F", "carry"),
            (c + "_POOLED_F", c + "_BC"),
        ]
    values += [
        ("FULL_PF", "FULL_P"),
        ("FULL_PDAF", "FULL_PDA"),
        ("FULL_PDA", "FULL_P"),
        ("FULL_PDAF", "carry"),
        ("FULL_PDAF", "FULL_BC"),
    ]
    need(len(values) == len(set(values)), "Repeated planned pair")
    return tuple(values)


def collapse(data, predictions):
    keys = sorted(set(zip(data["subject_id"], data["candidate_id"])))
    ix = [np.flatnonzero((data["subject_id"] == p) & (data["candidate_id"] == c)) for p, c in keys]
    for indices in ix:
        need(
            np.all(data["truth"][indices] == data["truth"][indices[0]])
            and np.all(data["ref"][indices] == data["ref"][indices[0]]),
            "Candidate has conflicting truth/reference",
        )
    grouped = {
        "subject_id": np.asarray([p for p, c in keys]),
        "candidate_id": np.asarray([c for p, c in keys]),
        "truth": np.asarray([data["truth"][i[0]] for i in ix]),
        "ref": np.asarray([data["ref"][i[0]] for i in ix]),
    }
    return grouped, {m: np.asarray([a[i].mean(axis=0) for i in ix]) for m, a in predictions.items()}


def summarize_losses(
    data, seed_predictions, planned_pairs, repetitions=2000, seed=20261127, candidate=False
):
    need(len(seed_predictions) == 5, "Exactly five complete seeds required")
    methods = tuple(seed_predictions[0])
    need(all(tuple(p) == methods for p in seed_predictions), "Methods differ across seeds")
    people = np.unique(data["subject_id"])
    groups = [np.flatnonzero(data["subject_id"] == p) for p in people]
    counts = np.asarray([len(i) for i in groups])
    draws = np.random.default_rng(seed).integers(len(people), size=(repetitions, len(people)))
    weights = (
        ("candidate_group_weighted", "participant_balanced_candidate_mean")
        if candidate
        else ("window_weighted", "subject_balanced", "group_then_subject_balanced")
    )
    report = {
        "participants": len(people),
        "units": len(data["truth"]),
        "methods": {},
        "paired_differences": {},
        "uncertainty": {
            "method": "Paired whole-participant percentile bootstrap",
            "repetitions": repetitions,
            "seed": seed,
            "seed_handling": "Average absolute errors across seeds before resampling; no prediction ensemble",
            "scope": "Conditional on fitted target models and retained cohort; no multiplicity correction or repeated source pretraining",
        },
    }
    per_seed = [{"methods": {}, "paired_differences": {}} for _ in range(5)]
    samples, points = {}, {}
    for m in methods:
        loss = np.asarray([np.abs(p[m] - data["truth"]) for p in seed_predictions])
        need(
            loss.shape == (5, len(data["truth"]), 2) and np.isfinite(loss).all(),
            "Malformed stage predictions",
        )
        person = np.asarray([[a[i].mean(axis=0) for i in groups] for a in loss])
        means = person.mean(axis=0)
        sums = means * counts[:, None]
        point = [loss.mean(axis=1), person.mean(axis=1)]
        sample = [
            sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None],
            means[draws].mean(axis=1),
        ]
        if not candidate:
            person_groups = np.asarray(
                [
                    [
                        np.mean(
                            [
                                a[ix][data["candidate_id"][ix] == c].mean(axis=0)
                                for c in np.unique(data["candidate_id"][ix])
                            ],
                            axis=0,
                        )
                        for ix in groups
                    ]
                    for a in loss
                ]
            )
            point.append(person_groups.mean(axis=1))
            sample.append(person_groups.mean(axis=0)[draws].mean(axis=1))
        samples[m] = dict(zip(weights, sample))
        points[m] = dict(zip(weights, point))
        report["methods"][m] = {}
        for j, bp in enumerate(("sbp", "dbp")):
            report["methods"][m][bp] = {}
            for weight, value, boot in zip(weights, point, sample):
                report["methods"][m][bp][weight + "_mae"] = float(value[:, j].mean())
                report["methods"][m][bp][weight + "_mae_across_seeds"] = mean_sd(value[:, j])
                report["methods"][m][bp][weight + "_mae_ci95"] = np.quantile(
                    boot[:, j], [0.025, 0.975]
                ).tolist()
                for s in range(5):
                    per_seed[s]["methods"].setdefault(m, {}).setdefault(bp, {})[weight + "_mae"] = (
                        float(value[s, j])
                    )
    for left, right in planned_pairs:
        need(left in samples and right in samples, "Planned pair method missing")
        name = left + "_minus_" + right
        entry = {
            "left": left,
            "right": right,
            "sign": "left MAE minus right MAE; negative favors left",
        }
        for j, bp in enumerate(("sbp", "dbp")):
            entry[bp] = {}
            for weight in weights:
                values = points[left][weight][:, j] - points[right][weight][:, j]
                boot = samples[left][weight][:, j] - samples[right][weight][:, j]
                entry[bp][weight] = {
                    "difference": float(values.mean()),
                    "across_seeds": mean_sd(values),
                    "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
                }
                for s in range(5):
                    per_seed[s]["paired_differences"].setdefault(
                        name, {"left": left, "right": right}
                    ).setdefault(bp, {})[weight] = float(values[s])
        report["paired_differences"][name] = entry
    return report, per_seed


def add_tracking(data, seed_predictions, summary, per_seed, old, static):
    """Use the frozen correlation/direction definitions on each seed separately."""
    ids = data["subject_id"]
    people = np.unique(ids)
    groups = [np.flatnonzero(ids == p) for p in people]
    delta = data["truth"] - data["ref"]
    for m in seed_predictions[0]:
        for j, bp in enumerate(("sbp", "dbp")):
            for s, prediction in enumerate(seed_predictions):
                predicted = prediction[m][:, j] - data["ref"][:, j]
                actual = delta[:, j]
                nonzero = actual != 0
                error = np.abs(prediction[m][:, j] - data["truth"][:, j])
                repeated = old.repeated_measures_correlation(actual, predicted, groups)
                direction = static.direction_classes(data, prediction[m], j)
                values = {
                    "delta_pooled_correlation": old.correlation(actual, predicted),
                    "delta_repeated_measures_correlation": repeated,
                    "direction_classes": direction,
                    "directional_concordance": {
                        "proportion": float(
                            (np.sign(actual[nonzero]) == np.sign(predicted[nonzero])).mean()
                        )
                        if nonzero.any()
                        else None,
                        "eligible_windows_true_delta_nonzero": int(nonzero.sum()),
                        "excluded_windows_true_delta_zero": int((~nonzero).sum()),
                        "predicted_zero_among_eligible": int(((predicted == 0) & nonzero).sum()),
                    },
                }
                absolute = np.abs(actual)
                values["stratified_mae"] = [
                    {
                        "absolute_delta_mmhg": name,
                        "windows": int(mask.sum()),
                        "participants": int(len(np.unique(ids[mask]))),
                        "mae": float(error[mask].mean()) if mask.any() else None,
                    }
                    for name, mask in (
                        ("<5", absolute < 5),
                        ("5-10", (absolute >= 5) & (absolute <= 10)),
                        (">10", absolute > 10),
                    )
                ]
                per_seed[s]["methods"][m][bp].update(values)
            entries = [item["methods"][m][bp] for item in per_seed]
            target = summary["methods"][m][bp]
            target["delta_pooled_correlation_across_seeds"] = mean_sd(
                [v["delta_pooled_correlation"] for v in entries]
            )
            target["within_person_demeaned_r_across_seeds"] = mean_sd(
                [v["delta_repeated_measures_correlation"]["r"] for v in entries]
            )
            target["direction_concordance_across_seeds"] = mean_sd(
                [v["directional_concordance"]["proportion"] for v in entries]
            )
            target["direction_balanced_accuracy_across_seeds"] = mean_sd(
                [v["direction_classes"]["balanced_accuracy"] for v in entries]
            )
            target["stratified_mae_across_seeds"] = [
                {
                    **{
                        key: entries[0]["stratified_mae"][i][key]
                        for key in ("absolute_delta_mmhg", "windows", "participants")
                    },
                    "mae": mean_sd([v["stratified_mae"][i]["mae"] for v in entries]),
                }
                for i in range(3)
            ]
