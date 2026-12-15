"""Shared bindings for the exploratory terminal-head sensitivity on Static."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "static"), str(ROOT)]
from isolation import external, guard_cli, require_safe_runtime
from study import POLICY, check_cohort, contained, run_private
from static.score import sha


def pooled_state(results, fold, seed):
    """Bind this fit to its selected pooled weights, not the VitalDB EMA."""
    folder = contained(results, f"fold{fold}_seed{seed}/pooled")
    selection = json.loads(contained(folder, "pooled_selection.json").read_bytes())
    state = contained(folder, "pooled_selected_state.pt")
    digest = sha(state)
    assert digest == selection["selected_state_sha256"]
    return state, digest


def inputs(cohort, link_digest, results, output, heads=None):
    require_safe_runtime()
    roots = [external(cohort), external(results)]
    if heads is not None:
        roots.append(external(heads))
    output = external(output)
    if output.exists() or any(parent in output.parents for parent in roots):
        raise ValueError("Choose a new destination separate from study inputs")
    return check_cohort(cohort, link_digest)


def cli(fn, *, scoring):
    parser = argparse.ArgumentParser(description=fn.__doc__, allow_abbrev=False)
    for field in ("cohort", "link-digest", "results", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    if scoring:
        parser.add_argument("--heads", type=Path, required=True)
    else:
        parser.add_argument("--fold", type=int, choices=POLICY["folds"], required=True)
        parser.add_argument("--seed", type=int, choices=POLICY["seeds"], required=True)
        parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    def execute():
        fn(**vars(guard_cli(args)))

    run_private(execute)
