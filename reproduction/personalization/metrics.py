"""Read-only comparison of exploratory terminal-head F with fixed Static results.

No training, selection or prediction ensemble occurs here. New scores are read
only after all 25 runs have complete metadata. Individual records stay private;
only anonymous per-seed and aggregate JSON summaries are written to a new folder.
"""

import argparse
from collections import Counter
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import statistics
import sys

import numpy as np

MANIFEST = "5450fbddab187bebcc493862a3483cad4d56636904d62cb70d0e28ef65d897ce"
SOURCE = "26f4637dec60b1f68066e1ecb923bc5071da1472614bd31ce875418a79f02c7a"
PRIOR_CONTRACT = "1fbdeda61a940d2894b9980651a90eeeb23597eea3b42018f011f1c88541bf0f"
PRIOR_CODE_MAP = "6a57df46b66d5258a1bf99e77a34c42dac1c67691f58570ed4d31b65af3e90d0"  # Historical complete study bundle.
PORTABLE_CODE_MAP = "8dc3656259c67387a8ce0c69b590b3636d8eff9063404dbb3c62b74b719dc3eb"
SEEDS = tuple(range(20261126, 20261131))
FOLDS = tuple(range(5))
METHODS = ("HO_F", "PDA", "PDAF", "BC", "carry", "NW_PDAF")
PAIRS = tuple(("HO_F", right) for right in METHODS[1:])
WEIGHTS = ("window_weighted", "subject_balanced", "group_then_subject_balanced")
CANDIDATE_WEIGHTS = ("candidate_group_weighted", "participant_balanced_candidate_mean")
HEAD_PREFIXES = ("bp_fc.sbp_fc_3.", "bp_fc.dbp_fc_3.")
HEAD_PARAMETERS = 1110


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Evidence:
    """Keep paths privately; export a digest, never participant filenames."""

    def __init__(self):
        self.files = {}

    def record(self, path):
        path = Path(path).resolve(strict=True)
        value = sha(path)
        require(
            path not in self.files or self.files[path] == value, "An input changed between reads"
        )
        self.files[path] = value
        return value

    def read(self, path):
        self.record(path)
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def verify_unchanged(self):
        require(
            all(sha(path) == value for path, value in self.files.items()),
            "An input changed during aggregation",
        )

    def anonymous(self):
        # Sorted hashes retain multiplicity without exporting subject identifiers.
        return {
            "files_checked": len(self.files),
            "sorted_input_hashes_sha256": canonical_sha(sorted(self.files.values())),
            "input_files_unchanged": True,
        }


def mean_sd(values):
    if any(v is None for v in values):
        return {"mean": None, "sd": None, "defined_runs": sum(v is not None for v in values)}
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "defined_runs": len(values),
    }


def participant_arrays(data, error):
    people = np.unique(data["subject_id"])
    indices = [np.flatnonzero(data["subject_id"] == person) for person in people]
    sizes = np.asarray([len(ix) for ix in indices])
    sums = np.asarray([error[ix].sum(axis=0) for ix in indices])
    means = sums / sizes[:, None]
    balanced = np.asarray(
        [
            np.mean(
                [
                    error[ix][data["candidate_id"][ix] == candidate].mean(axis=0)
                    for candidate in np.unique(data["candidate_id"][ix])
                ],
                axis=0,
            )
            for ix in indices
        ]
    )
    return sizes, sums, means, balanced


def paired_summary(data, errors, repetitions=2000, seed=20261126, candidate=False):
    """Bootstrap the same people for every method; left minus right throughout."""
    require(repetitions > 0 and len(data["truth"]) > 0, "Empty bootstrap input")
    require(set(errors) == set(METHODS), "Comparison must contain every method")
    people = np.unique(data["subject_id"])
    draws = np.random.default_rng(seed).integers(len(people), size=(repetitions, len(people)))
    weights = CANDIDATE_WEIGHTS if candidate else WEIGHTS
    result = {"methods": {}, "paired_differences": {}}
    samples = {}
    for method in METHODS:
        error = np.asarray(errors[method], dtype=float)
        require(
            error.shape == (len(data["truth"]), 2)
            and np.isfinite(error).all()
            and (error >= 0).all(),
            "Invalid absolute error array",
        )
        sizes, sums, means, group_means = participant_arrays(data, error)
        values = [error.mean(axis=0), means.mean(axis=0)]
        resamples = [
            sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None],
            means[draws].mean(axis=1),
        ]
        if not candidate:
            values.append(group_means.mean(axis=0))
            resamples.append(group_means[draws].mean(axis=1))
        samples[method] = dict(zip(weights, resamples))
        result["methods"][method] = {}
        for column, bp in enumerate(("sbp", "dbp")):
            entry = {}
            for weighting, point, resample in zip(weights, values, resamples):
                entry[weighting + "_mae"] = float(point[column])
                entry[weighting + "_mae_ci95"] = np.quantile(
                    resample[:, column], [0.025, 0.975]
                ).tolist()
            result["methods"][method][bp] = entry
    for left, right in PAIRS:
        entry = {
            "left": left,
            "right": right,
            "sign": "left MAE minus right MAE; negative favors left",
        }
        for column, bp in enumerate(("sbp", "dbp")):
            entry[bp] = {}
            for weighting in weights:
                difference = (
                    samples[left][weighting][:, column] - samples[right][weighting][:, column]
                )
                entry[bp][weighting] = {
                    "difference": result["methods"][left][bp][weighting + "_mae"]
                    - result["methods"][right][bp][weighting + "_mae"],
                    "ci95": np.quantile(difference, [0.025, 0.975]).tolist(),
                }
        result["paired_differences"][left + "_minus_" + right] = entry
    result["uncertainty"] = {
        "method": "Paired participant-cluster percentile bootstrap",
        "repetitions": repetitions,
        "seed": seed,
        "scope": "Conditional on fitted models and target seeds; unadjusted descriptive intervals.",
        "seed_handling": "Average absolute losses across seeds before resampling participants; no prediction ensemble.",
    }
    return result


def collapse_candidates(data, predictions):
    keys = list(zip(data["subject_id"].tolist(), data["candidate_id"].tolist()))
    distinct = sorted(set(keys))
    truth = []
    errors = {method: [] for method in METHODS}
    for person, candidate in distinct:
        ix = np.flatnonzero((data["subject_id"] == person) & (data["candidate_id"] == candidate))
        target = data["truth"][ix[0]]
        require(np.all(data["truth"][ix] == target), "Candidate has conflicting BP labels")
        truth.append(target)
        for method in METHODS:
            group_error = np.abs(predictions[method][ix].mean(axis=0) - target)
            old_order = np.abs(predictions[method][ix] - target).mean(axis=0)
            require(np.all(group_error <= old_order + 1e-9), "Candidate averaging order invalid")
            errors[method].append(group_error)
    grouped = {
        "subject_id": np.asarray([key[0] for key in distinct]),
        "candidate_id": np.asarray([key[1] for key in distinct]),
        "truth": np.asarray(truth),
    }
    return grouped, {method: np.asarray(value) for method, value in errors.items()}


def add_seed_metrics(summary, per_seed, candidate=False):
    weights = CANDIDATE_WEIGHTS if candidate else WEIGHTS
    for method in METHODS:
        for bp in ("sbp", "dbp"):
            target = summary["methods"][method][bp]
            entries = [s["methods"][method][bp] for s in per_seed]
            for weighting in weights:
                key = weighting + "_mae"
                target[key + "_across_seeds"] = mean_sd([entry[key] for entry in entries])
            if not candidate:
                for name, path in (
                    ("delta_pooled_correlation", ("delta_pooled_correlation",)),
                    ("within_person_demeaned_r", ("delta_repeated_measures_correlation", "r")),
                    ("direction_concordance", ("directional_concordance", "proportion")),
                    ("direction_balanced_accuracy", ("direction_classes", "balanced_accuracy")),
                ):
                    values = []
                    for entry in entries:
                        value = entry
                        for part in path:
                            value = value[part]
                        values.append(value)
                    target[name + "_across_seeds"] = mean_sd(values)


def average_absolute_errors(accumulated, errors, count):
    """Accumulate losses, not predictions (opposite errors must not cancel)."""
    if accumulated is None:
        return {method: np.asarray(value, dtype=float) / count for method, value in errors.items()}
    for method, value in errors.items():
        require(value.shape == accumulated[method].shape, "Seed error shapes differ")
        accumulated[method] += value / count
    return accumulated


def check_oof(data, seen, expected_people):
    require(seen == expected_people, "OOF participants missing or unexpected")
    require(
        len(np.unique(data["subject_id"])) == 184 and len(data["truth"]) == 4368,
        "OOF participant/window counts differ",
    )
    require(len(set(zip(data["subject_id"], data["window_id"]))) == 4368, "Duplicate OOF test keys")
    require(
        len(set(zip(data["subject_id"], data["candidate_id"]))) == 663,
        "OOF candidate count differs",
    )


def check_same_data(data, canonical):
    require(
        set(data) == set(canonical)
        and all(np.array_equal(data[key], canonical[key]) for key in data),
        "Test keys/truth/reference/metadata differ across seeds",
    )


def check_run_directories(folders):
    expected = {f"fold{fold}_seed{seed}" for fold in FOLDS for seed in SEEDS}
    require(
        len(folders) == 25 and {path.name for path in folders} == expected,
        "Exactly 25 planned new run directories are required",
    )


def load_frozen(directory, evidence):
    directory = Path(directory).resolve(strict=True)
    code_map = evidence.read(directory / "code_manifest.json")
    require(canonical_sha(code_map) == PORTABLE_CODE_MAP, "Portable core code map differs")
    for name, expected in code_map.items():
        path = (directory / name).resolve(strict=True)
        require(
            directory in path.parents and evidence.record(path) == expected,
            "Frozen code bytes differ",
        )
    require(
        evidence.record(directory / "static_training_protocol.json") == PRIOR_CONTRACT,
        "Original frozen contract differs",
    )
    previous = list(sys.path)
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location(
            "frozen_static_metrics_for_head_sensitivity", directory / "static_metrics.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Only the architecture is instantiated; no optimizer or trainer is run.
        from model import build_model

        with contextlib.redirect_stdout(io.StringIO()):
            model = build_model()
    finally:
        sys.path[:] = previous
    mask = {name for name, _ in model.named_parameters() if name.startswith(HEAD_PREFIXES)}
    count = sum(value.numel() for name, value in model.named_parameters() if name in mask)
    require(mask and count == HEAD_PARAMETERS, "Terminal-head architecture mask differs")
    schema = {name: (tuple(value.shape), value.dtype) for name, value in model.state_dict().items()}
    require(set(mask) <= set(schema) and len(schema) == 113, "Frozen architecture schema differs")
    del model
    return module, mask, schema


def state_file(path, evidence, expected_sha, schema, allowed_names=None):
    import torch

    require(evidence.record(path) == expected_sha, "Checkpoint hash differs")
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = set(schema) if allowed_names is None else set(allowed_names)
    require(isinstance(state, dict) and set(state) == expected, "Checkpoint tensor mask differs")
    for name, tensor in state.items():
        require(
            isinstance(tensor, torch.Tensor)
            and (tuple(tensor.shape), tensor.dtype) == schema[name]
            and torch.isfinite(tensor).all().item(),
            "Checkpoint tensor schema/finiteness differs",
        )
    return state


def same_number(a, b):
    return bool(np.isclose(a, b, atol=1e-6, rtol=1e-6))


def audit_personal_history(
    traces, folder, split, records, pooled, pooled_sha, mask, schema, evidence, policy
):
    import torch

    require(len(traces) == len(split["test"]), "Missing or extra personal traces")
    seen = set()
    result = []
    expected_files = set()
    for trace in traces:
        person = trace["subject_id"]
        require(
            person in split["test"] and person not in seen and trace["method"] == "HO_F",
            "Duplicate/unexpected personal trace",
        )
        seen.add(person)
        epochs, chosen = trace["epochs_run"], trace["best_epoch"]
        require(
            isinstance(epochs, int) and 0 <= epochs <= policy["personal_max_epochs"],
            "Invalid personal epoch count",
        )
        history = trace["history"]
        require(
            [h["epoch"] for h in history] == list(range(epochs + 1)),
            "Personal history lacks epoch0 or has gaps",
        )
        values = [h["post_update_objective"] for h in history]
        require(
            np.isfinite(values).all()
            and np.isfinite([h["post_update_huber"] for h in history]).all()
            and chosen == min(range(len(values)), key=values.__getitem__),
            "Selected personal epoch is not earliest objective minimum",
        )
        require(values[chosen] <= values[0], "Selected objective exceeds epoch0")
        for prefix, row in (("initial", history[0]), ("best", history[chosen])):
            require(
                same_number(trace[prefix + "_calibration_objective"], row["post_update_objective"])
                and same_number(trace[prefix + "_calibration_huber"], row["post_update_huber"]),
                "Personal score/trace mismatch",
            )
        names = trace["trainable_parameter_names"]
        require(
            len(names) == len(set(names))
            and set(names) == mask
            and trace["updated_parameters"] == HEAD_PARAMETERS,
            "Personal mask includes nonterminal layers",
        )
        require(
            trace["frozen_tensors_verified"] == len(schema) - len(mask),
            "Frozen tensor count differs",
        )
        require(
            trace["epoch0_eligible"] is True
            and trace["full_waveforms_retained"] is True
            and same_number(trace["restored_calibration_objective"], values[chosen])
            and same_number(trace["restored_calibration_huber"], trace["best_calibration_huber"]),
            "Restored objective or waveform/epoch0 policy differs",
        )
        require(
            trace["calibration_windows"] == len(records[person]["calibration_indices"]),
            "Personal calibration label budget differs",
        )
        require(
            trace["base_checkpoint_sha256"] == pooled_sha, "Personal base differs from prior PDA"
        )
        require(
            trace["prior_pda_reprediction_verified"] is True
            and trace["prior_pda_reprediction_atol"] == 1e-5
            and trace["prior_pda_reprediction_rtol"] == 0
            and np.isfinite(trace["prior_pda_max_abs_difference"])
            and 0 <= trace["prior_pda_max_abs_difference"] <= 1e-5,
            "Prior PDA re-prediction differs before personal update",
        )
        filename = person + "_HO_F.pt"
        require(
            trace["personal_state_file"] == "personal_states/" + filename,
            "Personal overlay path differs",
        )
        expected_files.add(filename)
        overlay = state_file(
            folder / "personal_states" / filename,
            evidence,
            trace["personal_state_sha256"],
            schema,
            mask,
        )
        if chosen == 0:
            require(
                all(torch.equal(overlay[name], pooled[name]) for name in mask),
                "Epoch0 overlay differs from prior PDA",
            )
        result.append(
            {
                "epochs_run": epochs,
                "best_epoch": chosen,
                "calibration_windows": trace["calibration_windows"],
                "initial_calibration_huber": trace["initial_calibration_huber"],
                "selected_calibration_huber": trace["best_calibration_huber"],
                "initial_calibration_objective": values[0],
                "selected_calibration_objective": values[chosen],
                "prior_pda_max_abs_difference": trace["prior_pda_max_abs_difference"],
                "selected_huber_above_recorded_minimum": trace["best_calibration_huber"]
                > min(h["post_update_huber"] for h in history) + 1e-6,
            }
        )
    require(
        seen == set(split["test"])
        and {p.name for p in (folder / "personal_states").glob("*.pt")} == expected_files,
        "Personal trace/overlay coverage differs",
    )
    return result


def distribution(values):
    return {
        "minimum": float(min(values)),
        "median": float(statistics.median(values)),
        "maximum": float(max(values)),
        "mean": float(statistics.mean(values)),
    }


def training_summary(records, cap):
    require(len(records) == 920, "Must audit 184 people times five seeds")
    return {
        "status": "passed",
        "fold_seed_runs": 25,
        "unique_participants": 184,
        "personal_overlay_records": len(records),
        "updated_parameters": HEAD_PARAMETERS,
        "personal_scope": "terminal_regression_heads_only",
        "prior_pda_reprediction_verified": True,
        "maximum_prior_pda_reprediction_difference": max(
            r["prior_pda_max_abs_difference"] for r in records
        ),
        "waveform_encoders_bypassed": False,
        "new_pooled_training_runs": 0,
        "epoch_cap": cap,
        "epoch0_selected_records": sum(r["best_epoch"] == 0 for r in records),
        "reached_cap_records": sum(r["epochs_run"] == cap for r in records),
        "selected_huber_above_recorded_minimum_records": sum(
            r["selected_huber_above_recorded_minimum"] for r in records
        ),
        "distributions": {
            key: distribution([r[key] for r in records])
            for key in (
                "epochs_run",
                "best_epoch",
                "calibration_windows",
                "initial_calibration_huber",
                "selected_calibration_huber",
                "initial_calibration_objective",
                "selected_calibration_objective",
            )
        },
        "epochs_run_histogram": {
            str(k): v for k, v in sorted(Counter(r["epochs_run"] for r in records).items())
        },
        "selected_epoch_histogram": {
            str(k): v for k, v in sorted(Counter(r["best_epoch"] for r in records).items())
        },
        "limitations": [
            "Saved traces and overlays are audited; calibration scores are not independently re-inferred.",
            "Non-overlay tensors inherit the prior PDA state; runtime frozen-tensor reports are checked.",
            "Five target seeds are not five source-pretraining replications or independent cohorts.",
        ],
    }


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--prior-results-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument(
        "--frozen-code-dir", type=Path, default=Path(__file__).resolve().parents[1] / "core"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--contract-file",
        type=Path,
        default=Path(__file__).with_name("static_personal_sensitivity_protocol.json"),
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261126)
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    run(args)


def run(args):
    # This flag prevents imports from writing caches under frozen/read-only code.
    sys.dont_write_bytecode = True
    require(
        args.bootstrap == 2000 and args.bootstrap_seed == 20261126,
        "Use the fixed 2,000 participant-bootstrap replicates and seed",
    )
    evidence = Evidence()
    data_root = args.data_dir.resolve(strict=True)
    prior_root = args.prior_results_root.resolve(strict=True)
    result_root = args.results_root.resolve(strict=True)
    output = args.out_dir.resolve()
    require(
        not output.exists() and output != result_root and result_root in output.parents,
        "Output must be a new subdirectory of new results",
    )
    for source in (data_root, prior_root, args.frozen_code_dir.resolve(strict=True)):
        require(
            output != source and source not in output.parents, "Output overlaps a read-only source"
        )
    contract = evidence.read(args.contract_file)
    contract_sha = evidence.record(args.contract_file)
    manifest = evidence.read(data_root / "subjects_manifest.json")
    require(
        evidence.record(data_root / "subjects_manifest.json") == MANIFEST,
        "Prepared manifest differs",
    )
    records = {row["id"]: row for row in manifest["subjects"]}
    require(len(records) == len(manifest["subjects"]) == 184, "Manifest participant count differs")
    folds = {row["fold"]: row for row in manifest["folds"]}
    require(
        set(folds) == set(FOLDS)
        and Counter(p for row in folds.values() for p in row["test"]) == Counter(records.keys()),
        "Manifest is not a complete five-fold OOF schedule",
    )
    expected_runs = {(fold, seed) for fold in FOLDS for seed in SEEDS}
    model_root = result_root / "models"
    folders = list(model_root.glob("fold*_seed*"))
    check_run_directories(folders)
    # Complete status/config gate happens before ANY prediction score is read.
    configs = {}
    statuses = {}
    for fold, seed in sorted(expected_runs):
        folder = model_root / f"fold{fold}_seed{seed}"
        config = evidence.read(folder / "config.json")
        status = evidence.read(folder / "status.json")
        require(
            config["fold"] == fold
            and config["seed"] == seed
            and status["fold"] == fold
            and status["seed"] == seed
            and status["status"] == "complete",
            "Run not complete or mismatched fold/seed metadata",
        )
        require(
            config["manifest_sha256"] == MANIFEST
            and config["contract_sha256"] == contract_sha
            and config["prior_contract_sha256"] == PRIOR_CONTRACT
            and config["source_checkpoint_sha256"] == SOURCE
            and config["frozen_training_code_map_sha256"] == PORTABLE_CODE_MAP
            and config["historical_original_training_code_map_sha256"] == PRIOR_CODE_MAP
            and config["portable_export"] is True
            and config["personal_scope"] == "terminal_regression_heads_only",
            "New run source, contract, or mask differs",
        )
        require(
            config["frozen_protocol"] == contract
            and config["methods"] == ["HO_F"]
            and config["method"] == "HO_F"
            and config["verify_only"] is False
            and config["waveform_transform"] == "reverse_time"
            and config["source_pretraining_repeated"] is False
            and config["pooled_adaptation_repeated"] is False
            and config["full_waveforms_retained"] is True
            and config["encoder_feature_cache_used"] is False
            and config["actual_signal_roles_opened"] == "test_only"
            and config["personal_targets"] == "only current participant calibration_indices"
            and status["test_predictions_generated"] is True
            and status["train_or_validation_subject_signals_opened"] is False
            and all(config[key] == value for key, value in contract["policy"].items()),
            "Executed optimizer, waveform, signal-access or personal-label policy differs",
        )
        for metadata in (config, status):
            require(
                metadata["prior_pda_reprediction_atol"] == 1e-5
                and metadata["prior_pda_reprediction_rtol"] == 0
                and metadata["prior_pda_reprediction_verified"] is True
                and np.isfinite(metadata["prior_pda_max_abs_difference"])
                and 0 <= metadata["prior_pda_max_abs_difference"] <= 1e-5,
                "Prior PDA re-prediction check missing or failed",
            )
        for filename in (
            "model_predictions.csv",
            "personalization_history.json",
            "input_npz_hashes.json",
            "prior_inputs_sha256.json",
        ):
            require((folder / filename).is_file(), "Completed run missing required artifact")
        configs[(fold, seed)], statuses[(fold, seed)] = config, status
    frozen, mask, schema = load_frozen(args.frozen_code_dir, evidence)
    expected_code = {
        path.name: evidence.record(path)
        for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
    }
    require(
        {"metrics.py", "train_heads_only.py"} <= set(expected_code), "New code bundle incomplete"
    )
    for config in configs.values():
        require(
            config["updated_parameters"] == HEAD_PARAMETERS
            and len(config["trainable_parameter_names"]) == len(mask)
            and set(config["trainable_parameter_names"]) == mask
            and config["sensitivity_code_sha256"] == expected_code
            and config["code_sha256"] == expected_code,
            "Executed code or parameter mask differs",
        )
    npz_hashes = {person: row["npz_sha256"] for person, row in records.items()}
    for person, row in records.items():
        path = (data_root / row["npz"]).resolve(strict=True)
        require(
            data_root in path.parents and evidence.record(path) == npz_hashes[person],
            "Prepared participant NPZ differs",
        )
    # Contract details are checked against executed metadata and the prior policy.
    prior_policy = evidence.read(args.frozen_code_dir / "static_training_protocol.json")["policy"]
    require(
        contract["folds"] == list(FOLDS)
        and contract["training_seeds"] == list(SEEDS)
        and contract["manifest_sha256"] == MANIFEST
        and contract["source_checkpoint_sha256"] == SOURCE,
        "New contract schedule/source differs",
    )
    require(
        contract["policy"] == prior_policy, "Sensitivity must retain the frozen optimizer policy"
    )
    require(
        contract["personal_scope"] == "terminal_regression_heads_only"
        and contract["trainable_module_names"] == ["bp_fc.sbp_fc_3", "bp_fc.dbp_fc_3"]
        and contract["trainable_parameter_count"] == HEAD_PARAMETERS
        and contract["prior_contract_sha256"] == PRIOR_CONTRACT
        and contract["frozen_training_code_map_sha256"] == PRIOR_CODE_MAP
        and contract["source_pretraining_repeated"] is False
        and contract["pooled_adaptation_repeated"] is False
        and contract["exploratory_after_main_results_known"] is True
        and contract["preregistered"] is False,
        "Contract changes the terminal-head scope or exploratory provenance",
    )
    per_seed = []
    per_seed_candidates = []
    canonical = None
    candidate_canonical = None
    average_errors = None
    average_group_errors = None
    traces = []
    inputs = []
    seen_runs = set()
    for seed in SEEDS:
        parts = []
        prediction_parts = {method: [] for method in METHODS}
        seen_people = set()
        for fold in FOLDS:
            root, _, prepared, split = frozen.load_manifest(data_root, fold)
            require(
                not seen_people.intersection(split["test"]), "Person repeated across test folds"
            )
            seen_people.update(split["test"])
            data = frozen.load_rows(root, prepared, split["test"])
            folder = model_root / f"fold{fold}_seed{seed}"
            prior = prior_root / "models" / folder.name
            config, status = configs[(fold, seed)], statuses[(fold, seed)]
            require((fold, seed) not in seen_runs, "Repeated fold/seed run")
            seen_runs.add((fold, seed))
            old_config_sha = evidence.record(prior / "config.json")
            old_status_sha = evidence.record(prior / "status.json")
            old_prediction_sha = evidence.record(prior / "model_predictions.csv")
            old_predictions, old_config = frozen.read_models(
                prior / "model_predictions.csv", data, fold, seed, MANIFEST
            )
            selection_path = prior / "full_pooled" / "pooled_selection.json"
            selection = evidence.read(selection_path)
            selection_sha = evidence.record(selection_path)
            pooled_sha = selection["selected_state_sha256"]
            require(
                config["prior_pooled_state_sha256"] == pooled_sha
                and config["prior_config_sha256"] == old_config_sha
                and config["prior_selection_sha256"] == selection_sha
                and config["prior_status_sha256"] == old_status_sha
                and config["prior_predictions_sha256"] == old_prediction_sha,
                "New run does not inherit the exact prior PDA selection",
            )
            pooled = state_file(
                prior / "full_pooled" / "pooled_selected_state.pt", evidence, pooled_sha, schema
            )
            require(
                evidence.read(folder / "input_npz_hashes.json")
                == {person: npz_hashes[person] for person in split["test"]},
                "New input NPZ hash map differs",
            )
            require(config["manifest_npz_sha256"] == npz_hashes, "Manifest NPZ metadata differs")
            prior_input_map = evidence.read(folder / "prior_inputs_sha256.json")
            expected_prior_inputs = {
                name: evidence.record(prior / name)
                for name in (
                    "config.json",
                    "status.json",
                    "full_pooled/pooled_selection.json",
                    "full_pooled/pooled_training_history.json",
                    "full_pooled/pooled_selected_state.pt",
                    "model_predictions.csv",
                )
            }
            require(prior_input_map == expected_prior_inputs, "Prior input map differs")
            actual_rows = sum(len(prepared[p]["evaluation_indices"]) for p in split["test"])
            require(
                status["prediction_rows"] == actual_rows
                and status["test_subjects_completed"] == len(split["test"])
                and config["test_subject_count"] == len(split["test"])
                and config["expected_evaluation_windows"] == actual_rows
                and config["calibration_windows_in_test_fold"]
                == sum(len(prepared[person]["calibration_indices"]) for person in split["test"]),
                "New prediction/calibration coverage differs",
            )
            new_prediction_sha = evidence.record(folder / "model_predictions.csv")
            require(
                status["predictions_sha256"] == new_prediction_sha,
                "New prediction CSV hash differs",
            )
            new_predictions = frozen.old.read_predictions(
                folder / "model_predictions.csv", data, ("HO_F",)
            )
            base_folder = prior_root / "baselines" / f"fold{fold}"
            for name in ("baseline_predictions.csv", "baseline_fit.json", "baseline_summary.json"):
                evidence.record(base_folder / name)
            baseline, fit = frozen.read_baselines(
                base_folder / "baseline_predictions.csv", data, fold, MANIFEST
            )
            training_windows = sum(len(prepared[p]["calibration_indices"]) for p in split["train"])
            require(
                old_config["training_windows"] == fit["training_windows"] == training_windows,
                "Prior target-training label budget differs",
            )
            predictions = {
                "HO_F": new_predictions["HO_F"],
                "carry": baseline["carry"],
                **{method: old_predictions[method] for method in ("PDA", "PDAF", "BC", "NW_PDAF")},
            }
            require(
                all(np.isfinite(value).all() for value in predictions.values()),
                "Nonfinite predictions",
            )
            trace = evidence.read(folder / "personalization_history.json")
            maximum_difference = max(row["prior_pda_max_abs_difference"] for row in trace)
            require(
                config["prior_pda_max_abs_difference"]
                == status["prior_pda_max_abs_difference"]
                == maximum_difference,
                "Prior PDA re-prediction summary differs from personal traces",
            )
            traces.extend(
                audit_personal_history(
                    trace,
                    folder,
                    split,
                    prepared,
                    pooled,
                    pooled_sha,
                    mask,
                    schema,
                    evidence,
                    prior_policy,
                )
            )
            del pooled
            parts.append(data)
            for method in METHODS:
                prediction_parts[method].append(predictions[method])
            inputs.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "new_prediction_sha256": new_prediction_sha,
                    "prior_prediction_sha256": old_prediction_sha,
                    "prior_pooled_state_sha256": pooled_sha,
                    "new_config_sha256": evidence.record(folder / "config.json"),
                    "prior_config_sha256": old_config_sha,
                    "prior_selection_sha256": selection_sha,
                    "new_history_sha256": evidence.record(folder / "personalization_history.json"),
                }
            )
        data = {key: np.concatenate([part[key] for part in parts], axis=0) for key in parts[0]}
        check_oof(data, seen_people, set(records))
        predictions = {
            method: np.concatenate(values, axis=0) for method, values in prediction_parts.items()
        }
        if canonical is None:
            canonical = data
        else:
            check_same_data(data, canonical)
        errors = {method: np.abs(predictions[method] - data["truth"]) for method in METHODS}
        average_errors = average_absolute_errors(average_errors, errors, len(SEEDS))
        summary = frozen.old.evaluate_predictions(data, predictions, args.bootstrap, seed)
        primary = paired_summary(data, errors, args.bootstrap, seed)
        primary["uncertainty"]["seed_handling"] = (
            "Conditional on this single target-training seed; no cross-seed averaging or prediction ensemble."
        )
        for method in METHODS:
            for column, bp in enumerate(("sbp", "dbp")):
                summary["methods"][method][bp].update(primary["methods"][method][bp])
                summary["methods"][method][bp]["direction_classes"] = frozen.direction_classes(
                    data, predictions[method], column
                )
        summary.update(
            paired_differences=primary["paired_differences"],
            uncertainty=primary["uncertainty"],
            seed=seed,
            status="five_fold_oof_complete",
            candidate_groups=663,
            manifest_sha256=MANIFEST,
            contract_sha256=contract_sha,
            prior_contract_sha256=PRIOR_CONTRACT,
            source_checkpoint_sha256=SOURCE,
            folds=list(FOLDS),
            fold_seed_runs=5,
            analysis_timing="Exploratory, specified after main Static results were reviewed.",
        )
        grouped, group_errors = collapse_candidates(data, predictions)
        require(len(grouped["truth"]) == 663, "Collapsed candidate count differs")
        if candidate_canonical is None:
            candidate_canonical = grouped
        else:
            check_same_data(grouped, candidate_canonical)
        average_group_errors = average_absolute_errors(
            average_group_errors, group_errors, len(SEEDS)
        )
        group_summary = paired_summary(grouped, group_errors, args.bootstrap, seed, candidate=True)
        group_summary["uncertainty"]["seed_handling"] = primary["uncertainty"]["seed_handling"]
        summary["candidate_prediction_mean_analysis"] = group_summary
        per_seed.append(summary)
        per_seed_candidates.append(group_summary)
    require(seen_runs == expected_runs, "Missing planned fold/seed run")
    aggregate = paired_summary(canonical, average_errors, args.bootstrap, args.bootstrap_seed)
    add_seed_metrics(aggregate, per_seed)
    group_aggregate = paired_summary(
        candidate_canonical,
        average_group_errors,
        args.bootstrap,
        args.bootstrap_seed,
        candidate=True,
    )
    add_seed_metrics(group_aggregate, per_seed_candidates, candidate=True)
    evidence.verify_unchanged()
    aggregate.update(
        status="complete_exploratory_terminal_heads_five_fold_five_seed_comparison",
        participants=184,
        windows=4368,
        candidate_groups=663,
        folds=list(FOLDS),
        seeds=list(SEEDS),
        fold_seed_runs=25,
        manifest_sha256=MANIFEST,
        contract_sha256=contract_sha,
        prior_contract_sha256=PRIOR_CONTRACT,
        source_checkpoint_sha256=SOURCE,
        frozen_training_code_map_sha256=PORTABLE_CODE_MAP,
        historical_original_training_code_map_sha256=PRIOR_CODE_MAP,
        portable_export=True,
        sensitivity_code_sha256=expected_code,
        source_pretraining_repeated=False,
        pooled_training_repeated=False,
        primary_metric="Participant-balanced window MAE, separately for SBP and DBP",
        aggregation="Average absolute losses across five target seeds, then participant bootstrap; no prediction ensemble.",
        secondary_order="group_then_subject_balanced: window absolute error, candidate mean, person mean, equal people.",
        candidate_prediction_mean_analysis=group_aggregate,
        candidate_order="Separately: mean predictions within reconstructed candidate, then absolute error; not the preceding secondary order.",
        analysis_timing="Exploratory sensitivity specified after reviewing the original Static results; not prospectively untouched validation.",
        scope="Terminal regression heads only, 1110 parameters; full waveforms and all other PDA tensors retained.",
        limitations=[
            "Reconstructed candidates are not verified cuff identities or physical chronology.",
            "Fixed candidate source checkpoint history is not uniquely proven; no claim all prior Ring exposure is excluded.",
            "Five target seeds do not add independent participants or source-pretraining replications.",
            "Post-results exploratory comparison with conditional unadjusted intervals.",
        ],
        training_audit=training_summary(traces, prior_policy["personal_max_epochs"]),
        inputs=inputs,
        evidence=evidence.anonymous(),
        checks={
            "all_25_runs_complete_before_score_reads": True,
            "same_test_keys_truth_reference_all_methods": True,
            "one_oof_test_per_person_per_seed": True,
            "all_five_seeds_same_canonical_rows": True,
            "prior_pooled_checkpoint_hashes_unchanged": True,
            "terminal_head_masks_and_overlay_hashes_checked": True,
            "earliest_calibration_objective_minimum_including_epoch0": True,
            "all_inputs_unchanged": True,
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    for summary in per_seed:
        write_json(output / f"seed_{summary['seed']}_summary.json", summary)
    write_json(output / "aggregate_summary.json", aggregate)
    print(
        json.dumps(
            {
                "status": aggregate["status"],
                "runs": 25,
                "participants": 184,
                "windows_per_seed": 4368,
                "candidate_groups_per_seed": 663,
                "individual_records_exported": False,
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
