"""Controlled Daily input checks and calibration references."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "core")]
from isolation import external, guard_cli, require_safe_runtime

SEED = 20261126
BOOT_SEED = 20261212
N_BOOT = 10000
METHODS = ("pooled", "personal", "carry", "bc", "direct", "mean")
ENDPOINTS = ("sbp", "dbp")
COUNTS = dict(
    users=59,
    calibration_readings=295,
    calibration_windows=1443,
    training_pairs=7215,
    readings=7342,
    windows=80717,
)
FIELDS = ["event", "day", "windows", *ENDPOINTS] + [f"{m}_{b}" for m in METHODS for b in ENDPOINTS]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def execute(function, description, *inputs):
    """Never include study paths, names or row content in error messages."""
    require_safe_runtime()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--study", required=True, type=Path)
    for name in inputs:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    try:
        args = guard_cli(parser.parse_args())
        report = function(**vars(args))
    except Exception as exc:
        raise SystemExit(
            f"Daily workflow stopped ({type(exc).__name__}). "
            "Check controlled paths, study inputs and runtime."
        ) from None
    print(json.dumps({"status": "passed", "users": report["users"]}))


def member(folder, filename):
    folder = external(folder)
    path = external(folder / filename)
    require(path.parent == folder and path.name == filename, "Unexpected study path")
    return path


def destination(output, *sources):
    output = external(output)
    for source in sources:
        source = external(source)
        require(
            output != source and output not in source.parents and source not in output.parents,
            "Choose a separate output location",
        )
    require(not output.exists(), "Output must be new")
    return output


def save_json(path, obj):
    path = external(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def digest(path):
    with external(path).open("rb") as file:
        h = hashlib.sha256()
        for chunk in iter(lambda: file.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_files(study):
    """Only the original extended five-cuff transfer is eligible for the study CLI."""
    study = external(study)
    cfg = json.loads(member(study, "config.json").read_bytes())
    require(
        (cfg["mode"], cfg["k"], cfg["cap_per_cuff"], cfg["users"]) == ("extended", 5, 5, 59),
        "Wrong calibration budget",
    )
    cohort = member(study, "cohort")
    manifest = json.loads(member(study, "transfer.json").read_bytes())
    files = sorted(cohort.glob("*.npz"))
    require(len(files) == 59 and {p.name for p in files} == set(manifest), "Incomplete cohort")
    for f in files:
        require(
            re.fullmatch(r"[A-Za-z0-9_-]+", f.stem)
            and digest(member(cohort, f.name)) == manifest[f.name],
            "Input mismatch",
        )
    return files, manifest


def calibration_indices(role):
    require(role.ndim == 1 and set(np.unique(role)) == {-1, 0, 1, 2, 3, 4}, "Missing reading role")
    return [np.flatnonzero(role == j)[:5] for j in range(5)]


def validate_pairs(role, event, day, bp):
    groups = calibration_indices(role)
    n = len(role)
    require(
        event.shape == day.shape == (n,)
        and bp.shape == (n, 2)
        and all(np.isfinite(a).all() for a in (bp, event, day))
        and np.all(event == np.floor(event))
        and np.all(day == np.floor(day)),
        "Invalid cuff fields",
    )
    starts = []
    for j in range(5):
        mask = role == j
        require(np.unique(event[mask]).size == 1, "Reference maps to multiple readings")
        starts.append(event[groups[j][0]])
    dates = day[[g[0] for g in groups]]
    follow = role == -1
    require(
        np.all(np.diff(starts) > 0)
        and np.all(np.diff(dates) >= 0)
        and np.all(dates[:3] == dates[0])
        and np.min(event[follow]) > starts[-1]
        and np.min(day[follow]) > dates[-1],
        "Invalid dates or reading order",
    )
    for e in np.unique(event):
        mask = event == e
        require(
            np.all(bp[mask] == bp[mask][0]) and np.unique(day[mask]).size == 1,
            "Conflicting cuff labels or dates",
        )
    return groups


def validate_record(z):
    groups = validate_pairs(z["role"], z["event"], z["day"], z["bp"])
    n = len(z["role"])
    for key, shape in (("ppg", (n, 1000)), ("hr", (n,)), ("di", (n, 6))):
        a = z[key]
        require(a.shape == shape and np.isfinite(a).all(), "Invalid model inputs")
    require(
        z["grade"].shape == (n,) and np.isfinite(z["grade"][[g[0] for g in groups]]).all(),
        "Missing reference grade",
    )
    require(
        np.all(np.ptp(z["ppg"], axis=1) > 0) and np.all((z["hr"] >= 40) & (z["hr"] <= 180)),
        "Ineligible signal or heart rate",
    )
    return groups


def audit(study):
    files, hashes = verified_files(study)
    n_cal = readings = windows = 0
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            groups = validate_record(z)
            follow = z["role"] == -1
            n_cal += sum(len(g) for g in groups)
            readings += np.unique(z["event"][follow]).size
            windows += int(follow.sum())
    summary = dict(
        users=len(files),
        calibration_readings=5 * len(files),
        calibration_windows=n_cal,
        training_pairs=5 * n_cal,
        readings=readings,
        windows=windows,
    )
    require(summary == COUNTS, "Frozen analysis counts differ")
    return files, hashes, summary
