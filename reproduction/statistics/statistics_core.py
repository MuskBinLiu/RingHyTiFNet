"""Post-results repeated-measure statistics; no model fitting or file access.

Bland & Altman (2007), section 3, unequal repeat-count one-way ANOVA.
Analysis units must be aggregated BEFORE passing their signed errors here.
"""

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distribution(values):
    a = np.asarray(values, dtype=float)
    require(a.ndim == 1 and np.isfinite(a).all(), "Invalid distribution")
    if not len(a):
        return {"n": 0, "mean": None, "sd": None, "quantiles": None}
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
        "quantiles": dict(
            zip(
                ("min", "p05", "p25", "median", "p75", "p95", "max"),
                np.quantile(a, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
            )
        ),
    }


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    require(len(a) == 5 and np.isfinite(a).all(), "Exactly five finite seed estimates required")
    return {"mean": float(a.mean()), "sample_sd": float(a.std(ddof=1))}


def sufficient_stats(errors, people):
    errors = np.asarray(errors, dtype=float)
    require(errors.ndim == 1 and np.isfinite(errors).all(), "Invalid signed differences")
    unique = np.unique(people)
    ix = [np.flatnonzero(people == person) for person in unique]
    return (
        np.asarray([len(i) for i in ix], dtype=float),
        np.asarray([errors[i].sum() for i in ix]),
        np.asarray([np.square(errors[i]).sum() for i in ix]),
    )


def anova_components(counts, sums, squares):
    """Last axis is participants, including distinct copies in cluster resamples.

    Negative between-person method-of-moments estimates are truncated at zero;
    the raw value is retained and the boundary is disclosed. These are NOT the
    standard deviation of all rows treated as independent measurements.
    """
    n, s, q = (np.asarray(x, dtype=float) for x in (counts, sums, squares))
    require(n.shape == s.shape == q.shape and n.ndim >= 1, "Sufficient-stat shape mismatch")
    require(
        np.all(n > 0) and np.isfinite(s).all() and np.isfinite(q).all(),
        "Invalid sufficient statistics",
    )
    k = n.shape[-1]
    total = n.sum(axis=-1)
    require(
        k >= 2 and np.all(total > k), "Variance components require repeats and at least two people"
    )
    grand = s.sum(axis=-1) / total
    ss_within = np.maximum((q - s * s / n).sum(axis=-1), 0.0)
    ss_between = np.maximum((s * s / n).sum(axis=-1) - total * grand * grand, 0.0)
    ms_within = ss_within / (total - k)
    ms_between = ss_between / (k - 1)
    n0 = (total - np.square(n).sum(axis=-1) / total) / (k - 1)
    raw_between = (ms_between - ms_within) / n0
    between = np.maximum(raw_between, 0.0)
    total_sd = np.sqrt(ms_within + between)
    return {
        "bias": grand,
        "lower_loa": grand - 1.96 * total_sd,
        "upper_loa": grand + 1.96 * total_sd,
        "total_sd": total_sd,
        "within_variance": ms_within,
        "between_variance": between,
        "raw_between_variance": raw_between,
        "effective_repeat_count": n0,
        "within_ss": ss_within,
        "between_ss": ss_between,
    }


def repeated_loa(errors, people, draws):
    n, s, q = sufficient_stats(errors, people)
    point = anova_components(n, s, q)
    samples = anova_components(n[draws], s[draws], q[draws])
    result = {key: float(value) for key, value in point.items()}
    result["ci95"] = {
        key: np.quantile(samples[key], [0.025, 0.975]).tolist()
        for key in ("bias", "lower_loa", "upper_loa")
    }
    result["between_variance_at_boundary"] = bool(point["raw_between_variance"] < 0)
    result["bootstrap_between_variance_boundary_fraction"] = float(
        np.mean(samples["raw_between_variance"] < 0)
    )
    result["observed_fraction_outside_loa"] = float(
        np.mean((errors < point["lower_loa"]) | (errors > point["upper_loa"]))
    )
    result["empirical_signed_error_quantiles"] = np.quantile(errors, [0.025, 0.5, 0.975]).tolist()
    return result, samples


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def diagnostics(errors, pair_means, people, order):
    lag, within_sd, levels, pooled_left, pooled_right = [], [], [], [], []
    for person in np.unique(people):
        ix = np.flatnonzero(people == person)
        ix = ix[np.argsort(order[ix], kind="stable")]
        e = errors[ix]
        if len(ix) >= 2:
            within_sd.append(float(e.std(ddof=1)))
            levels.append(float(pair_means[ix].mean()))
        if len(ix) >= 3:
            r = correlation(e[:-1], e[1:])
            if r is not None:
                lag.append(r)
            # Center once by participant mean; no between-person bias covariance.
            centered = e - e.mean()
            pooled_left.extend(centered[:-1])
            pooled_right.extend(centered[1:])
    centered = errors - errors.mean()
    variance = np.mean(centered**2)
    return {
        "lag1_correlation_per_person": distribution(lag),
        "pooled_within_person_centered_adjacent_r": correlation(pooled_left, pooled_right),
        "adjacent_pairs_used": len(pooled_left),
        "within_sd_vs_person_mean_measurement_r": correlation(levels, within_sd),
        "participants_with_within_sd": len(within_sd),
        "signed_error_vs_pair_mean_r": correlation(errors, pair_means),
        "skewness_descriptive": float(np.mean(centered**3) / variance**1.5) if variance else None,
        "excess_kurtosis_descriptive": float(np.mean(centered**4) / variance**2 - 3)
        if variance
        else None,
        "scope": "Descriptive diagnostics only; ordering is retained units, not proof of independent physiological events. No unclustered significance tests.",
    }


def collapse_units(data, predictions, indices, keys, constant_truth):
    """Average predictions and continuous labels within each provided unit."""
    require(
        len(indices) == len(keys) and len(keys) == len(set(keys)), "Duplicate/invalid unit keys"
    )
    values = {k: [] for k in ("subject_id", "unit_id", "truth", "ref", "order", "windows_per_unit")}
    output = {method: [] for method in predictions}
    used = []
    for key, ix in zip(keys, indices):
        ix = np.asarray(ix, dtype=int)
        require(len(ix) and np.all(data["subject_id"][ix] == key[0]), "Unit crosses participants")
        truth = data["truth"][ix]
        if constant_truth:
            require(np.all(truth == truth[0]), "Candidate contains conflicting BP pairs")
        require(np.all(data["ref"][ix] == data["ref"][ix[0]]), "Reference changes within unit")
        values["subject_id"].append(key[0])
        values["unit_id"].append(str(key[1]))
        values["truth"].append(truth.mean(axis=0))
        values["ref"].append(data["ref"][ix[0]])
        values["order"].append(float(data["timestamp"][ix].min()))
        values["windows_per_unit"].append(len(ix))
        used.extend(ix)
        for method, prediction in predictions.items():
            output[method].append(prediction[ix].mean(axis=0))
    require(len(used) == len(set(used)), "A window belongs to multiple analysis units")
    return {k: np.asarray(v) for k, v in values.items()}, {
        k: np.asarray(v) for k, v in output.items()
    }


def static_candidates(data, predictions):
    keys = sorted(set(zip(data["subject_id"], data["candidate_id"])))
    indices = [
        np.flatnonzero((data["subject_id"] == p) & (data["candidate_id"] == c)) for p, c in keys
    ]
    unit, pred = collapse_units(data, predictions, indices, keys, True)
    return (
        unit,
        pred,
        {
            "unit": "reconstructed_candidate_mean_prediction",
            "verified_cuff_identity": False,
            "windows_included": len(data["truth"]),
            "windows_excluded": 0,
        },
    )


def dynamic_blocks(data, predictions, duration, width):
    """Fixed [anchor+k*width,anchor+(k+1)*width) blocks.

    Include [window_start,window_start+duration) only if fully contained. The
    explicit end check prevents shared waveform support across adjacent blocks.
    The inputs are raw timestamp units; this does not verify physical seconds.
    """
    require(duration > 0 and width >= duration, "Invalid interval lengths")
    indices, keys, excluded, adjacency_gaps = [], [], 0, []
    for person in np.unique(data["subject_id"]):
        ix = np.flatnonzero(data["subject_id"] == person)
        starts = data["timestamp"][ix].astype(float)
        anchor = data["block_anchor"][ix]
        require(np.all(anchor == anchor[0]) and np.all(starts >= anchor[0]), "Invalid block anchor")
        number = np.floor((starts - anchor[0]) / width).astype(np.int64)
        left = anchor[0] + number * width
        right = left + width
        keep = (starts >= left) & (starts + duration <= right)
        excluded += int((~keep).sum())
        previous_end = None
        for block in np.unique(number[keep]):
            members = ix[keep & (number == block)]
            first = float(data["timestamp"][members].min())
            last = float(data["timestamp"][members].max() + duration)
            if previous_end is not None:
                require(first >= previous_end, "Signal support overlaps adjacent blocks")
                adjacency_gaps.append(first - previous_end)
            previous_end = last
            indices.append(members)
            keys.append((person, int(block)))
    unit, pred = collapse_units(data, predictions, indices, keys, False)
    return (
        unit,
        pred,
        {
            "unit": "nonoverlapping_nominal_30_second_continuous_reference_block",
            "reference": "Finapres continuous BP; not cuff measurements",
            "window_duration_raw_units": duration,
            "block_width_raw_units": width,
            "window_interval": "[timestamp, timestamp+window_duration)",
            "boundary_policy": "Exclude window crossing a block boundary; do not clip or duplicate windows",
            "windows_included": int(unit["windows_per_unit"].sum()),
            "windows_excluded_crossing_boundary": excluded,
            "participants_excluded_no_complete_block": int(
                len(np.unique(data["subject_id"])) - len(np.unique(unit["subject_id"]))
            ),
            "minimum_adjacent_signal_support_gap_raw_units": min(adjacency_gaps)
            if adjacency_gaps
            else None,
            "physical_time_provenance_verified": False,
        },
    )


def analyze_units(data, seed_predictions, repetitions=2000, bootstrap_seed=20261127):
    require(len(seed_predictions) == 5, "All five seeds required")
    methods = tuple(seed_predictions[0])
    require(all(tuple(p) == methods for p in seed_predictions), "Method mismatch across seeds")
    people = np.unique(data["subject_id"])
    groups = [np.flatnonzero(data["subject_id"] == p) for p in people]
    counts = np.asarray([len(g) for g in groups], dtype=float)
    draws = np.random.default_rng(bootstrap_seed).integers(
        len(people), size=(repetitions, len(people))
    )
    report = {
        "participants": len(people),
        "units": len(data["truth"]),
        "units_per_person": distribution(counts),
        "methods": {},
        "paired_differences": {},
        "per_seed": [{} for _ in range(5)],
    }
    private = {"person_mae": {}, "first_seed_predictions": seed_predictions[0]}
    bootstrap_mae = {}
    for method in methods:
        abs_errors = np.asarray([np.abs(p[method] - data["truth"]) for p in seed_predictions])
        # Axes: seed, participant, outcome. Absolute errors precede seed averaging.
        person_mae = np.asarray([[loss[g].mean(axis=0) for g in groups] for loss in abs_errors])
        mean_person = person_mae.mean(axis=0)
        private["person_mae"][method] = mean_person
        seed_person_means = person_mae.mean(axis=1)
        seed_unit_means = abs_errors.mean(axis=1)
        sampled_person = mean_person[draws].mean(axis=1)
        sums = mean_person * counts[:, None]
        sampled_units = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        bootstrap_mae[method] = (sampled_person, sampled_units)
        report["methods"][method] = {}
        for j, bp in enumerate(("sbp", "dbp")):
            entry = {
                "participant_balanced_mae": mean_sd(seed_person_means[:, j]),
                "unit_weighted_mae": mean_sd(seed_unit_means[:, j]),
                "participant_balanced_mae_ci95": np.quantile(
                    sampled_person[:, j], [0.025, 0.975]
                ).tolist(),
                "unit_weighted_mae_ci95": np.quantile(sampled_units[:, j], [0.025, 0.975]).tolist(),
                "per_person_seed_average_mae_distribution": distribution(mean_person[:, j]),
            }
            loa_points, loa_samples = [], []
            for seed_index, pred in enumerate(seed_predictions):
                error = pred[method][:, j] - data["truth"][:, j]
                point, sample = repeated_loa(error, data["subject_id"], draws)
                loa_points.append(point)
                loa_samples.append(sample)
                item = report["per_seed"][seed_index].setdefault(method, {})
                item[bp] = {
                    "participant_balanced_mae": float(seed_person_means[seed_index, j]),
                    "unit_weighted_mae": float(seed_unit_means[seed_index, j]),
                    "per_person_mae_distribution": distribution(person_mae[seed_index, :, j]),
                    "repeated_measure_loa": point,
                    "diagnostics": diagnostics(
                        error,
                        (pred[method][:, j] + data["truth"][:, j]) / 2,
                        data["subject_id"],
                        data["order"],
                    ),
                }
            entry["seedwise_repeated_measure_loa_summary"] = {}
            for key in (
                "bias",
                "lower_loa",
                "upper_loa",
                "total_sd",
                "within_variance",
                "between_variance",
            ):
                summary = mean_sd([p[key] for p in loa_points])
                if key in ("bias", "lower_loa", "upper_loa"):
                    boot = np.mean([sample[key] for sample in loa_samples], axis=0)
                    summary["conditional_ci95_for_mean_seedwise_parameter"] = np.quantile(
                        boot, [0.025, 0.975]
                    ).tolist()
                entry["seedwise_repeated_measure_loa_summary"][key] = summary
            report["methods"][method][bp] = entry
    pairs = [("PDAF", right) for right in methods if right != "PDAF"]
    if "HO_F" in methods:
        pairs += [("HO_F", right) for right in ("PDA", "carry", "BC", "NW_PDAF")]
    for left, right in pairs:
        paired = {"sign": "left MAE minus right MAE; negative favors left"}
        for j, bp in enumerate(("sbp", "dbp")):
            paired[bp] = {}
            for k, metric in enumerate(("participant_balanced_mae", "unit_weighted_mae")):
                values = [
                    report["per_seed"][s][left][bp][metric]
                    - report["per_seed"][s][right][bp][metric]
                    for s in range(5)
                ]
                paired[bp][metric] = {
                    **mean_sd(values),
                    "ci95": np.quantile(
                        bootstrap_mae[left][k][:, j] - bootstrap_mae[right][k][:, j], [0.025, 0.975]
                    ).tolist(),
                }
        report["paired_differences"][left + "_minus_" + right] = paired
    report["uncertainty"] = {
        "method": "Paired whole-participant percentile bootstrap",
        "repetitions": repetitions,
        "seed": bootstrap_seed,
        "mae_seed_handling": "Average absolute unit errors across five target seeds, then resample people; no prediction ensemble",
        "loa_seed_handling": "Fit each seed separately; report five parameter estimates and their mean/sample SD. Mean limits are descriptive parameter summaries, not a new pooled 95% prediction interval.",
        "bootstrap_loa": "Same participant draws in all methods/outcomes/seeds; each duplicate draw is a distinct cluster. Refit variance components within every resample.",
        "scope": "Conditional on these fitted models, retained participants, candidate/block definitions and source checkpoint; no retraining uncertainty, multiplicity correction or verified clinical validation.",
        "loa_assumptions": "Random participant effects; constant within-person difference variance and independent within-person errors. Cluster CIs preserve observed within-person dependence but cannot repair violated LoA variance-model assumptions.",
        "negative_component_policy": "Truncate negative between-person ANOVA component to zero and report raw component/boundary fraction.",
        "bias_weighting": "Bland–Altman section 3 grand mean of retained unit differences (unit weighted); differs from participant-balanced MAE.",
    }
    return report, private
