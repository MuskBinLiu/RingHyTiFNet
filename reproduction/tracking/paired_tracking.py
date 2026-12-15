"""Paired between-method comparisons of group-level changes in the Static controls."""

import numpy as np
from tracking_common import PRESSURES

METRICS = ("pooled_r", "within_participant_centered_r", "direction_percent")
COMPARATORS = ("FRESH_NW_PDAF", "NO_FREQ_POOLED_F", "NO_DIFF_POOLED_F")


def moments(idx, x, y):
    counts = np.bincount(idx)

    def sums(v):
        return np.bincount(idx, weights=v, minlength=len(counts))

    sx, sy = sums(x), sums(y)
    dx, dy = x - (sx / counts)[idx], y - (sy / counts)[idx]
    eligible = x != 0
    return np.column_stack(
        (
            counts,
            sx,
            sy,
            sums(x * x),
            sums(y * y),
            sums(x * y),
            sums(dx * dx),
            sums(dy * dy),
            sums(dx * dy),
            sums(eligible),
            sums(eligible & (np.sign(x) == np.sign(y))),
        )
    )


def metrics(weights, stats):
    def correlation(xx, yy, xy):
        denom = np.sqrt(np.maximum(0, xx) * np.maximum(0, yy))
        if not np.all(denom > 1e-12):
            raise ValueError("Correlation undefined for a study resample")
        return xy / denom

    n, x, y, xx, yy, xy, dxx, dyy, dxy, eligible, correct = (weights @ stats).T
    if not np.all(eligible > 0):
        raise ValueError("Direction undefined for a study resample")
    return np.column_stack(
        (
            correlation(xx - x * x / n, yy - y * y / n, xy - x * y / n),
            correlation(dxx, dyy, dxy),
            100 * correct / eligible,
        )
    )


def denominators(idx, x):
    counts = np.bincount(idx)
    variable = np.asarray([np.ptp(x[idx == i]) > 0 for i in range(len(counts))])
    return dict(
        groups=len(x),
        people=len(counts),
        negative=int((x < 0).sum()),
        positive=int((x > 0).sum()),
        zero=int((x == 0).sum()),
        eligible_direction_groups=int((x != 0).sum()),
        people_with_nonzero_measured_change=len(np.unique(idx[x != 0])),
        people_with_two_or_more_groups=int((counts >= 2).sum()),
        groups_in_people_with_two_or_more_groups=int(counts[counts >= 2].sum()),
        people_with_varying_measured_bp=int(variable.sum()),
        groups_in_people_with_varying_measured_bp=int(counts[variable].sum()),
    )


def summary(points, bootstrap, family=None):
    result = {}
    for j, name in enumerate(METRICS):
        v = points[:, j]
        entry = {
            "mean": float(v.mean()),
            "seed_SD": float(v.std(ddof=1)),
            "by_seed": v.tolist(),
            "CI95": np.quantile(bootstrap[:2000, j], [0.025, 0.975]).tolist(),
        }
        if family:
            alpha = 0.05 / (2 * family)
            entry[f"bonferroni{family}"] = np.quantile(bootstrap[:, j], [alpha, 1 - alpha]).tolist()
        result[name] = entry
    return result


def compare(groups, predictions, weights):
    people, idx = np.unique(groups["subject_id"], return_inverse=True)
    if len(predictions) != 5 or weights.shape != (30001, 187):
        raise ValueError("Expected fixed coverage for paired tracking")
    result = {}
    weights = weights.astype(float)
    for j, bp in enumerate(PRESSURES):
        x = groups["truth"][:, j] - groups["ref"][:, j]
        estimates = {}
        for name in ("FRESH_PDAF", *COMPARATORS):
            values = np.stack(
                [
                    metrics(weights, moments(idx, x, pred[name][:, j] - groups["ref"][:, j]))
                    for pred in predictions
                ]
            )
            estimates[name] = values[:, 0], values[:, 1:].mean(axis=0)
        methods = {name: summary(*values) for name, values in estimates.items()}
        paired = {}
        full_point, full_draws = estimates["FRESH_PDAF"]
        for name in COMPARATORS:
            point, draws = estimates[name]
            family = 6 if name == "FRESH_NW_PDAF" else 12
            paired["full_minus_" + name] = summary(full_point - point, full_draws - draws, family)
        result[bp] = dict(denominators=denominators(idx, x), methods=methods, paired=paired)
    return dict(
        registration_count=len(people), groups=len(idx), clusters=185, draws=30000, results=result
    )
