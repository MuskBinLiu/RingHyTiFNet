"""Frozen-input, isolated post-results R1-M4/R2.5 analysis; no training."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from evidence import Evidence, SEEDS, load_dataset, sha
from statistics_core import analyze_units, static_candidates, dynamic_blocks, require
from figures import plot_analysis


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "static-data",
        "static-results",
        "static-ho-results",
        "dynamic-data",
        "dynamic-results",
        "dynamic-nw-results",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    out = Path(args.out_dir).resolve()
    inputs = [
        Path(getattr(args, name.replace("-", "_"))).resolve(strict=True)
        for name in (
            "static-data",
            "static-results",
            "static-ho-results",
            "dynamic-data",
            "dynamic-results",
            "dynamic-nw-results",
        )
    ]
    require(
        all(out != root and root not in out.parents and out not in root.parents for root in inputs),
        "Output overlaps immutable input",
    )
    require(not out.exists(), "Refuse to overwrite prior analysis output")
    out.mkdir(parents=True, exist_ok=False)
    evidence = Evidence()
    script_dir = Path(__file__).resolve().parent
    code_hashes = {p.name: evidence.record(p) for p in sorted(script_dir.glob("*.py"))}
    protocol = evidence.read_json(script_dir / "protocol.json")
    require(
        protocol["bootstrap_repetitions"] == 2000 and protocol["seeds"] == list(SEEDS),
        "Unexpected analysis protocol",
    )
    evidence.record(args.font)
    result = {
        "status": "running",
        "analysis_id": protocol["id"],
        "protocol_sha256": sha(script_dir / "protocol.json"),
        "code_sha256": code_hashes,
        "script_sha256": sha(__file__),
        "datasets": {},
    }
    for kind, data_path, model_path, other_path in (
        ("static", args.static_data, args.static_results, args.static_ho_results),
        ("dynamic", args.dynamic_data, args.dynamic_results, args.dynamic_nw_results),
    ):
        print(
            f"Validating final {kind} inputs (read-only); no training.", file=sys.stderr, flush=True
        )
        data, predictions, source = load_dataset(data_path, model_path, other_path, kind, evidence)
        units, unit_predictions, coverage = None, [], None
        for prediction in predictions:
            if kind == "static":
                current, collapsed, new_coverage = static_candidates(data, prediction)
            else:
                current, collapsed, new_coverage = dynamic_blocks(data, prediction, 10000, 30000)
            if units is None:
                units, coverage = current, new_coverage
            else:
                require(
                    set(current) == set(units)
                    and all(np.array_equal(current[k], units[k]) for k in units)
                    and coverage == new_coverage,
                    "Analysis units/truth change across target seeds",
                )
            unit_predictions.append(collapsed)
        if kind == "static":
            require(
                len(units["truth"]) == 663 and len(np.unique(units["subject_id"])) == 184,
                "Static candidate coverage differs",
            )
        print(f"Computing {kind} clustered summaries.", file=sys.stderr, flush=True)
        analysis, private = analyze_units(units, unit_predictions, 2000, protocol["bootstrap_seed"])
        analysis.update(source=source, coverage=coverage, target_seeds=list(SEEDS))
        # This companion does not replace the existing window analysis; verify
        # the exact source window scores again using sufficient, anonymous summaries.
        analysis["window_metrics_recomputed"] = {}
        groups = [np.flatnonzero(data["subject_id"] == p) for p in np.unique(data["subject_id"])]
        for method in predictions[0]:
            seed_values = []
            for p in predictions:
                loss = np.abs(p[method] - data["truth"])
                seed_values.append(
                    {
                        "participant_balanced_mae": np.mean(
                            [loss[g].mean(axis=0) for g in groups], axis=0
                        ).tolist(),
                        "window_weighted_mae": loss.mean(axis=0).tolist(),
                    }
                )
            analysis["window_metrics_recomputed"][method] = seed_values
        analysis["figure_provenance"] = plot_analysis(
            out, kind, units, analysis, private, args.font
        )
        result["datasets"][kind] = analysis
    result["input_audit"] = evidence.finish()
    result["status"] = "passed"
    result["limits"] = protocol["limitations"]
    write_json(out / "statistics_summary.json", result)
    for seed_index, seed in enumerate(SEEDS):
        write_json(
            out / f"seed_{seed}_summary.json",
            {
                "status": "passed",
                "seed": seed,
                "protocol_sha256": result["protocol_sha256"],
                "datasets": {
                    k: {
                        "participants": v["participants"],
                        "units": v["units"],
                        "coverage": v["coverage"],
                        "methods": v["per_seed"][seed_index],
                    }
                    for k, v in result["datasets"].items()
                },
            },
        )
    manifest = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out / "output_manifest.json", {"status": "passed", "files_sha256": manifest})
    print(
        json.dumps(
            {
                "status": "passed",
                "script_sha256": result["script_sha256"],
                "summary_sha256": manifest["statistics_summary.json"],
                "participants": {k: v["participants"] for k, v in result["datasets"].items()},
                "units": {k: v["units"] for k, v in result["datasets"].items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Study command stopped ({type(exc).__name__}). Check the protected paths and protocol inputs."
        ) from None
