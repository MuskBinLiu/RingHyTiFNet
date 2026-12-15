"""Score the five-cuff predictions on later dates, retaining equal weight per user."""

import csv

import numpy as np

from daily_data import (
    BOOT_SEED,
    COUNTS,
    ENDPOINTS,
    FIELDS,
    METHODS,
    N_BOOT,
    audit,
    destination,
    execute,
    external,
    member,
    require,
    save_json,
    validate_pairs,
)

BOUNDS = (0, 5, 10, 20, np.inf)
CONTRASTS = (
    ("personal", "pooled"),
    ("pooled", "direct"),
    ("personal", "direct"),
    ("pooled", "carry"),
    ("pooled", "bc"),
    ("personal", "carry"),
    ("personal", "bc"),
    ("personal", "mean"),
    ("pooled", "mean"),
)


def read_person(data_file, prediction_file):
    """Validate keys, labels, counts and controls against an independent input."""
    with np.load(external(data_file), allow_pickle=False) as z:
        role, event, day, bp = (z[k] for k in ("role", "event", "day", "bp"))
    groups = validate_pairs(role, event, day, bp)
    refs = bp[[g[0] for g in groups]].astype(np.float64)
    keys = np.unique(event[role == -1])
    with external(prediction_file).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, "Wrong prediction schema")
        rows = list(reader)
    lookup = {int(row["event"]): row for row in rows}
    require(len(rows) == len(keys) and set(lookup) == set(keys), "Missing or duplicated reading")
    errors = []
    for e in keys:
        row = lookup[e]
        at = event == e
        truth = bp[at][0]
        require(
            int(row["day"]) == day[at][0]
            and int(row["windows"]) == int(at.sum())
            and np.array_equal([float(row[b]) for b in ENDPOINTS], truth),
            "Reading mismatch",
        )
        predictions = np.array([[float(row[f"{m}_{b}"]) for m in METHODS] for b in ENDPOINTS])
        require(
            np.isfinite(predictions).all()
            and np.array_equal(predictions[:, METHODS.index("carry")], refs[-1])
            and np.allclose(
                predictions[:, METHODS.index("mean")], refs.mean(axis=0), atol=1e-7, rtol=0
            ),
            "Invalid predictions or calibration controls",
        )
        errors.append(abs(predictions - truth[:, None]))
    return np.stack(errors)


def summarize(records, endpoint, group, lower, upper, seed):
    # Carry-forward is the fifth measured pressure, checked independently above.
    errors = []
    readings = 0
    for record in records:
        change = record[:, endpoint, METHODS.index("carry")]
        take = (change >= lower) & (change < upper)
        if np.any(take):
            errors.append(record[take, endpoint].mean(axis=0))
            readings += int(take.sum())
    n = len(errors)
    require(n >= 2, "Insufficient users for an interval")
    values = np.stack(errors)
    draws = np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n))
    mae = values.mean(axis=0)
    boot = np.concatenate([values[chunk].mean(axis=1) for chunk in np.array_split(draws, 40)])
    result = dict(
        endpoint=ENDPOINTS[endpoint],
        group=group,
        users=n,
        readings=readings,
        seed=seed,
        mae=dict(zip(METHODS, mae.tolist())),
        intervals={},
        contrasts={},
    )
    for j, method in enumerate(METHODS):
        result["intervals"][method] = np.percentile(boot[:, j], [2.5, 97.5]).tolist()
    for left, right in CONTRASTS:
        delta = values[:, METHODS.index(left)] - values[:, METHODS.index(right)]
        ci = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        result["contrasts"][f"{left}_minus_{right}"] = dict(
            delta=float(delta.mean()), ci=ci.tolist()
        )
    return result


def score(study, predictions, output):
    study, predictions = external(study), external(predictions)
    output = destination(output, study, predictions)
    files, _, counts = audit(study)
    require(
        {p.stem for p in files} == {p.stem for p in predictions.glob("*.csv")},
        "Unmatched sets of users",
    )
    records = [read_person(p, member(predictions, p.stem + ".csv")) for p in files]
    rows = []
    for endpoint in range(2):
        rows.append(summarize(records, endpoint, "all", 0, np.inf, BOOT_SEED))
        strata = [
            summarize(records, endpoint, str(lo), lo, hi, BOOT_SEED + 10 * endpoint + j)
            for j, (lo, hi) in enumerate(zip(BOUNDS, BOUNDS[1:]))
        ]
        require(sum(r["readings"] for r in strata) == COUNTS["readings"], "Unmatched reading count")
        rows.extend(strata)
    summary = {**counts, "budget": "cuff5", "bootstrap": N_BOOT, "rows": rows}
    save_json(output, summary)
    return summary


if __name__ == "__main__":
    execute(score, __doc__, "predictions")
