"""Read-only study inputs and aggregate-only reporting for the two held-out cohorts."""

import json
from pathlib import Path
import sys

import numpy as np

PUBLIC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PUBLIC), str(PUBLIC / "statistics")]
from isolation import external, guard_cli, require_safe_runtime
import evidence

PRESSURES = ("sbp", "dbp")
SEEDS = evidence.SEEDS


class StudyInputs(evidence.Evidence):
    """Check resolved paths before reading files and recheck input digests at completion."""

    def __init__(self, *roots):
        super().__init__()
        self.roots = [external(p) for p in roots if p is not None]
        if any(not p.is_dir() for p in self.roots):
            raise ValueError("Study input roots must exist")

    def record(self, path):
        path = external(path)
        if not any(root in path.parents for root in self.roots):
            raise ValueError("File resolves outside protected input directories")
        return super().record(path)


def publish_local(output, report):
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    with external(output).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


def command(parser, run):
    """Check every data-bearing CLI argument and suppress record-level exceptions."""
    try:
        require_safe_runtime()
        args = guard_cli(parser.parse_args())
        output = args.output
        if output.exists() or any(
            p in output.parents or p == output
            for k, p in vars(args).items()
            if k != "output" and isinstance(p, Path)
        ):
            raise ValueError("Choose a new output outside the inputs")
        report = run(**{k: v for k, v in vars(args).items() if k != "output"})
        publish_local(output, report)
    except Exception as exc:
        raise SystemExit(
            f"Tracking stopped ({type(exc).__name__}). Check protected paths, cohort, "
            "folds, model outputs and required checksums."
        ) from None


def change_stats(data, prediction, j):
    """All units receive equal weight within an observed-change stratum."""
    ids, idx = np.unique(data["subject_id"], return_inverse=True)
    x = data["truth"][:, j] - data["ref"][:, j]
    y = prediction[:, j] - data["ref"][:, j]
    counts = np.bincount(idx)

    def center(v):
        return v - (np.bincount(idx, weights=v) / counts)[idx]

    def corr(a, b):
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    eligible = x != 0
    result = {
        "pooled_r": corr(x, y),
        "centered_r": corr(center(x), center(y)),
        "eligible_nonzero": int(eligible.sum()),
        "nonzero_direction_agreement": (
            float(np.mean(np.sign(x[eligible]) == np.sign(y[eligible]))) if eligible.any() else None
        ),
    }
    magnitude = np.abs(x)
    for name, mask in (
        ("lt5", magnitude < 5),
        ("5to10", (magnitude >= 5) & (magnitude <= 10)),
        ("gt10", magnitude > 10),
    ):
        result[name] = {
            "n": int(mask.sum()),
            "registrations": len(np.unique(idx[mask])),
            "unit_MAE": float(np.abs(y[mask] - x[mask]).mean()) if mask.any() else None,
        }
    return result


def changes_by_seed(data, forecasts):
    return {
        seed: {
            method: {bp: change_stats(data, value, j) for j, bp in enumerate(PRESSURES)}
            for method, value in predictions.items()
        }
        for seed, predictions in zip(SEEDS, forecasts)
    }
