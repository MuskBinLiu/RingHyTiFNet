"""Audit all125 architecture runs before matched OOF analysis. Read-only inputs."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import sys
import numpy as np
from numerical import (
    CONFIGURATIONS,
    STAGES,
    FULL_MAP,
    METHODS,
    pairs,
    collapse,
    summarize_losses,
    add_tracking,
)
from state_audit import audit_run

MANIFEST = "5450fbddab187bebcc493862a3483cad4d56636904d62cb70d0e28ef65d897ce"
SOURCE = "26f4637dec60b1f68066e1ecb923bc5071da1472614bd31ce875418a79f02c7a"
PRIOR_CONTRACT = "1fbdeda61a940d2894b9980651a90eeeb23597eea3b42018f011f1c88541bf0f"
HISTORICAL_CODE_MAP = "6a57df46b66d5258a1bf99e77a34c42dac1c67691f58570ed4d31b65af3e90d0"
CODE_MAP = (
    "8dc3656259c67387a8ce0c69b590b3636d8eff9063404dbb3c62b74b719dc3eb"  # Actual public core subset.
)
SEEDS = tuple(range(20261126, 20261131))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Evidence:
    def __init__(self):
        self.files = {}

    def record(self, path):
        path = Path(path).resolve(strict=True)
        if path not in self.files:
            self.files[path] = sha(path)
        return self.files[path]

    def read_json(self, path):
        self.record(path)
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def finish(self):
        need(
            all(sha(p) == h for p, h in self.files.items()),
            "An input changed during final metrics audit",
        )
        return {
            "input_files_unchanged": True,
            "files_checked": len(self.files),
            "sorted_input_hashes_sha256": canonical(sorted(self.files.values())),
            "participant_identifiers_exported": False,
        }


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def load_runtime(architecture, frozen, checkpoint, evidence):
    architecture = Path(architecture).resolve(strict=True)
    frozen = Path(frozen).resolve(strict=True)
    original_map = evidence.read_json(frozen / "code_manifest.json")
    need(canonical(original_map) == CODE_MAP, "Portable core manifest differs")
    for name, expected in original_map.items():
        need(
            Path(name).name == name and evidence.record(frozen / name) == expected,
            "Frozen training-code bytes differ",
        )
    actual_map = evidence.read_json(architecture / "code_manifest.json")
    for name, expected in actual_map.items():
        need(
            Path(name).name == name and evidence.record(architecture / name) == expected,
            "Architecture uploaded bytes differ",
        )
    need(evidence.record(checkpoint) == SOURCE, "Fixed source checkpoint differs")
    sys.path.insert(0, str(architecture))
    trainer = importlib.import_module("train_architecture")
    need(
        Path(trainer.__file__).resolve().parent == architecture, "Wrong architecture trainer import"
    )
    rt = trainer.load_runtime(frozen)
    static = importlib.import_module("static_metrics")
    need(Path(static.__file__).resolve().parent == frozen, "Wrong frozen metrics import")
    contract_path = architecture / "architecture_protocol.json"
    contract = trainer.contract(contract_path)
    code = trainer.new_code_hashes()
    need(
        all(evidence.record(architecture / n) == h for n, h in code.items()),
        "Executed architecture code map differs",
    )
    return trainer, rt, static, contract, evidence.record(contract_path), code


def gate_all(args, evidence, contract_hash, code, contract=None):
    manifest_path = Path(args.data_dir) / "subjects_manifest.json"
    need(evidence.record(manifest_path) == MANIFEST, "Prepared manifest differs")
    manifest = evidence.read_json(manifest_path)
    records = {r["id"]: r for r in manifest["subjects"]}
    folds = {f["fold"]: f for f in manifest["folds"]}
    need(len(records) == 184 and set(folds) == set(range(5)), "Cohort/folds differ")
    need(
        sum(len(r["calibration_indices"]) for r in records.values()) == 767
        and sum(len(r["evaluation_indices"]) for r in records.values()) == 4368,
        "Prepared budget differs",
    )
    need(
        Counter(p for f in folds.values() for p in f["test"]) == Counter(records.keys()),
        "OOF person coverage differs",
    )
    for split in folds.values():
        roles = [set(split[k]) for k in ("train", "validation", "test")]
        need(
            all(
                len(split[k]) == len(role)
                for k, role in zip(("train", "validation", "test"), roles)
            )
            and set.union(*roles) == set(records)
            and not any(roles[a] & roles[b] for a, b in ((0, 1), (0, 2), (1, 2))),
            "Role leakage/duplication",
        )
    root = Path(args.results_root)
    need(
        {p.name for p in (root / "models").iterdir() if p.is_dir()} == set(CONFIGURATIONS),
        "Missing/extra configuration directories",
    )
    runs, prior = {}, {}
    expected_names = {f"fold{f}_seed{s}" for f in range(5) for s in SEEDS}
    for c in CONFIGURATIONS:
        need(
            {p.name for p in (root / "models" / c).iterdir() if p.is_dir()} == expected_names,
            "Missing/extra architecture run directories",
        )
        for f in range(5):
            for s in SEEDS:
                path = root / "models" / c / f"fold{f}_seed{s}"
                config, status = (
                    evidence.read_json(path / name) for name in ("config.json", "status.json")
                )
                need(
                    status["status"] == "complete"
                    and status["configuration"] == c
                    and status["fold"] == f
                    and status["seed"] == s,
                    "All125 runs must be complete before reading test predictions",
                )
                need(
                    config["configuration"] == c
                    and config["fold"] == f
                    and config["seed"] == s
                    and config["stages"] == list(STAGES)
                    and config["methods"] == list(STAGES),
                    "Wrong run identity/stages",
                )
                need(
                    config["manifest_sha256"] == MANIFEST
                    and config["checkpoint_sha256"] == SOURCE
                    and config["source_checkpoint_sha256"] == SOURCE
                    and config["prior_contract_sha256"] == PRIOR_CONTRACT
                    and config["contract_sha256"] == contract_hash
                    and config["normalized_code_manifest_sha256"] == CODE_MAP
                    and config["historical_original_training_code_map_sha256"]
                    == HISTORICAL_CODE_MAP
                    and config["portable_export"] is True,
                    "Run manifest/source/contract differs",
                )
                need(
                    config["code_sha256"] == config["architecture_code_sha256"] == code,
                    "Architecture execution code differs",
                )
                if contract is not None:
                    need(
                        config["frozen_protocol"] == contract
                        and all(config[k] == v for k, v in contract["policy"].items()),
                        "Executed optimizer/selection policy differs",
                    )
                need(
                    config["manifest_npz_sha256"]
                    == {p: r["npz_sha256"] for p, r in records.items()},
                    "Recorded data file hashes differ",
                )
                need(
                    config["source_weights_loaded"] is (c in ("NO_FREQ", "NO_DIFF"))
                    and config["source_pretraining_repeated"] is False
                    and config["pooled_training_repeated"] is True
                    and config["verify_only"] is False
                    and config["full_waveform_pair_retained"] is True
                    and config["waveform_transform"] == "reverse_time"
                    and config["pooled_targets"] == "calibration_indices of train subjects only",
                    "Training/input scope differs",
                )
                expected_windows = sum(
                    len(records[p]["evaluation_indices"]) for p in folds[f]["test"]
                )
                need(
                    status["test_subjects_completed"] == len(folds[f]["test"])
                    and status["personal_traces"] == 2 * len(folds[f]["test"])
                    and status["prediction_rows"]
                    == config["expected_evaluation_windows"]
                    == expected_windows
                    and status["test_predictions_generated"] is True,
                    "Incomplete test window/person coverage",
                )
                need(
                    status["predictions_sha256"] == evidence.record(path / "model_predictions.csv"),
                    "Prediction CSV changed",
                )
                runs[c, f, s] = (path, config, status)
    need(len(runs) == 125, "Incomplete architecture grid")
    prior_root = Path(args.prior_results_root)
    need(
        {
            p.name
            for p in (prior_root / "models").iterdir()
            if p.is_dir() and p.name.startswith("fold")
        }
        == expected_names,
        "Prior full run grid differs",
    )
    for f in range(5):
        for s in SEEDS:
            path = prior_root / "models" / f"fold{f}_seed{s}"
            config, status = (
                evidence.read_json(path / name) for name in ("config.json", "status.json")
            )
            need(
                status["status"] == "complete"
                and config["fold"] == f
                and config["seed"] == s
                and status["fold"] == f
                and status["seed"] == s
                and config["manifest_sha256"] == MANIFEST
                and config["checkpoint_sha256"] == SOURCE
                and config["contract_sha256"] == PRIOR_CONTRACT
                and config["pooled_targets"] == "calibration_indices of train subjects only",
                "Prior full provenance differs",
            )
            need(
                status["test_subjects_completed"] == len(folds[f]["test"])
                and status["prediction_rows"]
                == sum(len(records[p]["evaluation_indices"]) for p in folds[f]["test"]),
                "Prior full test coverage differs",
            )
            need(
                status["predictions_sha256"] == evidence.record(path / "model_predictions.csv"),
                "Prior prediction CSV changed",
            )
            prior[f, s] = (path, config, status)
    return manifest, records, folds, runs, prior


def training_rollup(rows):
    result = {}

    def counts(values):
        return {
            "n": len(values),
            "min": min(values),
            "median": float(statistics.median(values)),
            "max": max(values),
        }

    for configuration in CONFIGURATIONS:
        chosen = [r for r in rows if r["configuration"] == configuration]
        result[configuration] = {
            "runs": len(chosen),
            "total_parameters": chosen[0]["total_parameters"],
            "personal_updated_parameters": chosen[0]["personal_updated_parameters"],
            "frozen_tensor_count": chosen[0]["frozen_tensor_count"],
            "personal": {},
        }
        for field in ("epochs_run", "best_epoch"):
            result[configuration]["pooled_" + field] = counts([r["pooled"][field] for r in chosen])
        result[configuration]["pooled_epoch0_selected"] = sum(
            r["pooled"]["epoch0_selected"] for r in chosen
        )
        result[configuration]["pooled_at_cap"] = sum(r["pooled"]["at_cap"] for r in chosen)
        for method in ("INITIAL_F", "POOLED_F"):
            traces = [t for r in chosen for t in r["personal"] if t["method"] == method]
            need(len(traces) == 920, "Personal training schedule incomplete")
            result[configuration]["personal"][method] = {
                "fits": len(traces),
                "epochs_run": counts([t["epochs_run"] for t in traces]),
                "best_epoch": counts([t["best_epoch"] for t in traces]),
                "epoch0_selected": sum(t["epoch0_selected"] for t in traces),
                "at_cap": sum(t["at_cap"] for t in traces),
            }
    return result


def audit_states(args, runs, records, folds, trainer, rt, evidence):
    source = rt.model.build_model().eval()
    rt.st.load_strict(source, args.source_checkpoint, "ema", SOURCE)
    rollups, digests = [], {}
    for c in CONFIGURATIONS:
        template = (
            rt.models.ablate(source, c)
            if c in ("NO_FREQ", "NO_DIFF")
            else rt.models.scratch(c, rt.model)
        )
        for f in range(5):
            for s in SEEDS:
                path, config, status = runs[c, f, s]
                need(
                    evidence.record(path / "initial_state.pt") == config["initial_state_sha256"],
                    "Initial SHA differs",
                )
                state = rt.torch.load(
                    path / "initial_state.pt", map_location="cpu", weights_only=True
                )
                template.load_state_dict(state, strict=True)
                init = evidence.read_json(path / "initialization.json")
                need(
                    init["configuration"] == c
                    and init["source_weights_loaded"] == config["source_weights_loaded"]
                    and init["initial_state_digest"] == config["initial_state_digest"],
                    "Initialization report mismatch",
                )
                if c in ("NO_FREQ", "NO_DIFF"):
                    mapping = rt.models.verify_state_mapping(source, template, c)
                    need(
                        init["state_mapping"] == mapping
                        and init["initialization"] == "deterministic_full_source_subset",
                        "Retained source tensors/mapping differ",
                    )
                    oracle = init["slice_equivalence"]
                    need(
                        oracle["status"] == "passed"
                        and oracle["atol"] == 1e-5
                        and oracle["rtol"] == 0
                        and oracle["max_abs_difference"] <= 1e-5
                        and oracle["retained_weights_copied_without_random_head_reinitialization"]
                        is True,
                        "Training-input slice oracle did not pass",
                    )
                else:
                    need(init["initialization"] == "random", "Scratch initializer is not random")
                item = audit_run(
                    path,
                    config,
                    status,
                    folds[f],
                    records,
                    template,
                    evidence,
                    rt.torch,
                    rt.full.configure_personal,
                    rt.full.state_digest,
                )
                key = (c, s)
                need(
                    key not in digests or digests[key] == item["initial_tensor_digest"],
                    "Same-seed initializer differs across folds",
                )
                digests[key] = item["initial_tensor_digest"]
                rollups.append(item)
                print(
                    json.dumps(
                        {
                            "stage": "state_audit",
                            "configuration": c,
                            "fold": f,
                            "seed": s,
                            "status": "passed",
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
        del template
    return training_rollup(rollups)


def read_oof(args, records, folds, runs, prior, static, evidence):
    fold_data = {}
    for f in range(5):
        data = static.load_rows(Path(args.data_dir), records, folds[f]["test"])
        fold_data[f] = data
    keys = list(fold_data[0])
    data = {k: np.concatenate([fold_data[f][k] for f in range(5)], axis=0) for k in keys}
    need(
        len(data["truth"]) == 4368
        and len(np.unique(data["subject_id"])) == 184
        and len(set(zip(data["subject_id"], data["window_id"]))) == 4368
        and len(set(zip(data["subject_id"], data["candidate_id"]))) == 663,
        "OOF key/person/candidate coverage differs",
    )
    for record in records.values():
        need(
            evidence.record(Path(args.data_dir) / record["npz"]) == record["npz_sha256"],
            "Prepared data changed",
        )
    all_predictions = []
    for s in SEEDS:
        parts = {m: [] for m in METHODS}
        for f in range(5):
            fd = fold_data[f]
            path, _, _ = prior[f, s]
            original, _ = static.read_models(path / "model_predictions.csv", fd, f, s, MANIFEST)
            for old_method in FULL_MAP.values():
                parts["FULL_" + old_method].append(original[old_method])
            for c in CONFIGURATIONS:
                path, _, _ = runs[c, f, s]
                pred = static.old.read_predictions(path / "model_predictions.csv", fd, STAGES)
                for stage in STAGES:
                    parts[c + "_" + stage].append(pred[stage])
            parts["carry"].append(fd["ref"])
        all_predictions.append({m: np.concatenate(parts[m], axis=0) for m in METHODS})
    return data, all_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "prior-results-root", "results-root", "source-checkpoint", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--frozen-code-dir", type=Path, default=Path(__file__).resolve().parents[1] / "core"
    )
    parser.add_argument(
        "--architecture-code-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "architecture",
    )
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    out = args.out_dir.resolve()
    need(not out.exists(), "Aggregate destination already exists; refuse overwrite")
    need(args.results_root.resolve() in out.parents, "Aggregate must be within new result root")
    evidence = Evidence()
    trainer, rt, static, contract, contract_hash, code = load_runtime(
        args.architecture_code_dir, args.frozen_code_dir, args.source_checkpoint, evidence
    )
    rt.torch.set_num_threads(2)
    manifest, records, folds, runs, prior = gate_all(args, evidence, contract_hash, code, contract)
    print(
        "All125 new and25 prior completion/provenance gates passed; reading states before scores.",
        file=sys.stderr,
        flush=True,
    )
    training = audit_states(args, runs, records, folds, trainer, rt, evidence)
    data, predictions = read_oof(args, records, folds, runs, prior, static, evidence)
    summary, per_seed = summarize_losses(data, predictions, pairs())
    prior_summary = evidence.read_json(args.prior_results_root / "aggregate/aggregate_summary.json")
    for old_method in FULL_MAP.values():
        for bp in ("sbp", "dbp"):
            for key in (
                "window_weighted_mae",
                "subject_balanced_mae",
                "group_then_subject_balanced_mae",
            ):
                actual = summary["methods"]["FULL_" + old_method][bp][key + "_across_seeds"]
                expected = prior_summary["methods"][old_method][bp][key + "_across_seeds"]
                need(
                    np.isclose(actual["mean"], expected["mean"], atol=1e-9, rtol=1e-10)
                    and np.isclose(actual["sd"], expected["sd"], atol=1e-9, rtol=1e-10),
                    "Reused full-model mean/SD differs from prior aggregate",
                )
    add_tracking(data, predictions, summary, per_seed, static.old, static)
    candidate_predictions = []
    for prediction in predictions:
        grouped, collapsed = collapse(data, prediction)
        candidate_predictions.append(collapsed)
    candidate, candidate_seeds = summarize_losses(
        grouped, candidate_predictions, pairs(), candidate=True
    )
    for s in range(5):
        per_seed[s]["candidate_prediction_mean_analysis"] = candidate_seeds[s]
    summary["candidate_prediction_mean_analysis"] = candidate
    summary["subgroups"] = {}
    for label, mask in static.subgroup_masks(data).items():
        sub = {k: v[mask] for k, v in data.items()}
        pred = [{k: v[mask] for k, v in p.items()} for p in predictions]
        if not mask.any():
            summary["subgroups"][label] = {"participants": 0, "windows": 0}
            continue
        subresult, _ = summarize_losses(sub, pred, pairs())
        summary["subgroups"][label] = subresult
    meta = {
        "participants": 184,
        "windows": 4368,
        "candidate_groups": 663,
        "folds": list(range(5)),
        "manifest_sha256": MANIFEST,
        "contract_sha256": contract_hash,
        "prior_contract_sha256": PRIOR_CONTRACT,
        "source_checkpoint_sha256": SOURCE,
        "configurations": list(CONFIGURATIONS),
        "portable_export": True,
        "normalized_code_manifest_sha256": CODE_MAP,
        "historical_original_training_code_map_sha256": HISTORICAL_CODE_MAP,
        "stage_mapping_to_full": FULL_MAP,
        "metrics_code_sha256": {
            p.name: evidence.record(p) for p in Path(__file__).parent.glob("*.py")
        },
    }
    summary.update(
        meta,
        status="completed",
        seeds=list(SEEDS),
        configuration_fold_seed_runs=125,
        prior_full_runs=25,
        training_audit=training,
        source_pretraining_repeated=False,
        analysis_timing="Exploratory controls and analysis after prior full results were seen; all planned configurations/seeds retained",
        primary_metric="Participant-balanced window MAE; report separate participant-balanced candidate-mean-prediction MAE",
        candidate_order="Average predictions within reconstructed candidate BEFORE error; candidate is not verified original cuff",
        old_secondary_order="group_then_subject averages WINDOW absolute errors before candidate/person averaging; distinct from candidate-mean-prediction analysis",
        scope=contract["limitations"],
        architecture_scope=contract["ablation_scope"],
        baseline_scope=contract["baseline_scope"],
        inputs=evidence.finish(),
    )
    out.mkdir(parents=True, exist_ok=False)
    for index, seed in enumerate(SEEDS):
        per_seed[index].update(meta, status="five_fold_oof_complete", seed=seed)
        write(out / f"seed_{seed}_summary.json", per_seed[index])
    write(out / "aggregate_summary.json", summary)
    print(
        json.dumps(
            {
                "status": "completed",
                "configuration_fold_seed_runs": 125,
                "participants": 184,
                "windows": 4368,
                "candidate_groups": 663,
                "aggregate_sha256": sha(out / "aggregate_summary.json"),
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
