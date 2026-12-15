"""Isolated fixed-budget Static architecture/initialization revision controls."""

import argparse
from collections import Counter
import csv
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CONFIGURATIONS = ("SCRATCH_FULL", "SCRATCH_RESNET", "SCRATCH_TCN", "NO_FREQ", "NO_DIFF")
STAGES = ("INITIAL", "INITIAL_F", "POOLED", "POOLED_F", "BC")
MANIFEST_SHA = "5450fbddab187bebcc493862a3483cad4d56636904d62cb70d0e28ef65d897ce"
CHECKPOINT_SHA = "26f4637dec60b1f68066e1ecb923bc5071da1472614bd31ce875418a79f02c7a"
PRIOR_CONTRACT_SHA = "1fbdeda61a940d2894b9980651a90eeeb23597eea3b42018f011f1c88541bf0f"
CODE_MAP_SHA = "6a57df46b66d5258a1bf99e77a34c42dac1c67691f58570ed4d31b65af3e90d0"  # Historical complete study bundle only.
PORTABLE_CODE_MAP_SHA = "8dc3656259c67387a8ce0c69b590b3636d8eff9063404dbb3c62b74b719dc3eb"  # Executed public core subset.
POLICY = {
    "lr": 0.0001,
    "weight_decay": 0.01,
    "huber_delta": 5.0,
    "extra_l2": 0.0005,
    "gradient_clip": 0.5,
    "pooled_batch_size": 32,
    "inference_batch_size": 128,
    "pooled_max_epochs": 200,
    "personal_max_epochs": 100,
    "patience": 3,
}
FROZEN_MODULES = (
    "model",
    "complex_layers",
    "checkpoint",
    "run_model",
    "run_stages",
    "run_no_waveform",
    "train_static",
)
EXPECTED_TOTAL_PARAMETERS = {
    "SCRATCH_FULL": 13230902,
    "NO_FREQ": 106294,
    "NO_DIFF": 13226550,
    "SCRATCH_RESNET": 2195126,
    "SCRATCH_TCN": 95702,
}
RUNTIME = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_runtime(training_code):
    global RUNTIME
    root = Path(training_code).resolve(strict=True)
    code_map = read_json(root / "code_manifest.json")
    require(canonical_sha(code_map) == PORTABLE_CODE_MAP_SHA, "Portable core code manifest differs")
    require(all(Path(name).name == name for name in code_map), "Unsafe frozen manifest filename")
    require(
        all(sha(root / name) == value for name, value in code_map.items()),
        "Frozen code bytes differ",
    )
    require(
        sha(root / "static_training_protocol.json") == PRIOR_CONTRACT_SHA,
        "Original contract differs",
    )
    sys.path.insert(0, str(root))
    st = importlib.import_module("train_static")
    for name in FROZEN_MODULES:
        path = Path(sys.modules[name].__file__).resolve(strict=True)
        require(
            path.parent == root and sha(path) == code_map[path.name],
            "Imported frozen module differs",
        )
    require(st.POLICY == POLICY, "Frozen optimizer differs")
    sys.path.insert(0, str(HERE))
    models = importlib.import_module("models")
    require(Path(models.__file__).resolve().parent == HERE, "Wrong architecture module imported")
    manifest = read_json(HERE / "baseline_source_manifest.json")
    require(
        sha(HERE / "baseline_backbones.py") == manifest["extracted_baseline_backbones_sha256"],
        "Baseline extraction differs",
    )
    RUNTIME = SimpleNamespace(
        st=st,
        full=st.full,
        torch=st.torch,
        np=st.np,
        model=sys.modules["model"],
        models=models,
        code_map=code_map,
        training_code=root,
    )
    return RUNTIME


def contract(path):
    value = read_json(path)
    require(
        value["protocol_id"] == "Static184_architecture_and_initialization_controls_v1_20261127",
        "Wrong protocol",
    )
    require(
        value["configurations"] == list(CONFIGURATIONS) and value["stages"] == list(STAGES),
        "Configuration/stages differ",
    )
    require(
        value["manifest_sha256"] == MANIFEST_SHA
        and value["source_checkpoint_sha256"] == CHECKPOINT_SHA,
        "Input contract differs",
    )
    require(
        value["prior_contract_sha256"] == PRIOR_CONTRACT_SHA
        and value["frozen_training_code_map_sha256"] == CODE_MAP_SHA,
        "Frozen provenance differs",
    )
    require(
        value["policy"] == POLICY and value["waveform_transform"] == "reverse_time",
        "Policy differs",
    )
    require(
        value["folds"] == list(range(5))
        and value["training_seeds"] == list(range(20261126, 20261131)),
        "Schedule differs",
    )
    require(
        (
            value["participants"],
            value["calibration_windows"],
            value["evaluation_windows"],
            value["evaluation_candidate_groups"],
        )
        == (184, 767, 4368, 663),
        "Cohort differs",
    )
    require(
        value["exploratory_after_main_results_known"] and value["preregistered"] is False,
        "Exploratory status differs",
    )
    require(
        value["source_pretraining_repeated"] is False
        and value["source_initialization_used_only_for"] == ["NO_FREQ", "NO_DIFF"],
        "Initialization policy differs",
    )
    return value


def read_manifest(data_dir, fold):
    rt = RUNTIME
    path = Path(data_dir) / "subjects_manifest.json"
    require(sha(path) == MANIFEST_SHA, "Manifest hash differs")
    manifest = read_json(path)
    records = {r["id"]: r for r in manifest["subjects"]}
    require(len(records) == len(manifest["subjects"]) == 184, "Participant count differs")
    require(
        sum(len(r["calibration_indices"]) for r in records.values()) == 767
        and sum(len(r["evaluation_indices"]) for r in records.values()) == 4368,
        "Window budget differs",
    )
    folds = {r["fold"]: r for r in manifest["folds"]}
    require(
        len(folds) == len(manifest["folds"]) == 5 and set(folds) == set(range(5)),
        "Fold set differs",
    )
    require(
        Counter(s for f in folds.values() for s in f["test"]) == Counter(records.keys()),
        "Held-out membership differs",
    )
    for split in folds.values():
        roles = [set(split[k]) for k in ("train", "validation", "test")]
        require(
            all(roles)
            and set.union(*roles) == set(records)
            and not any(roles[a] & roles[b] for a, b in ((0, 1), (0, 2), (1, 2))),
            "Invalid participant roles",
        )
        require(
            all(len(split[k]) == len(set(split[k])) for k in ("train", "validation", "test")),
            "Duplicate role member",
        )
    split = folds[fold]
    store = rt.st.StaticStore(
        data_dir,
        manifest["subjects"],
        "reverse_time",
        set(split["train"]) | set(split["validation"]),
    )
    return manifest, split, records, store


def build_initial(configuration, checkpoint):
    rt = RUNTIME
    require(sha(checkpoint) == CHECKPOINT_SHA, "Frozen source checkpoint bytes differ")
    if configuration.startswith("SCRATCH_"):
        model = rt.models.scratch(configuration, rt.model)
        report = {
            "source_weights_loaded": False,
            "initialization": "random",
            "configuration": configuration,
        }
        source = None
    else:
        source = rt.model.build_model().eval()
        report = rt.st.load_strict(source, checkpoint, "ema", CHECKPOINT_SHA)
        require(len(source.state_dict()) == 113, "Full source state tensor count differs")
        model = rt.models.ablate(source, configuration)
        report = {
            "source_weights_loaded": True,
            "initialization": "deterministic_full_source_subset",
            "configuration": configuration,
            "strict_full_checkpoint_load": report,
            "state_mapping": rt.models.verify_state_mapping(source, model, configuration),
        }
    total = sum(p.numel() for p in model.parameters())
    require(
        total == EXPECTED_TOTAL_PARAMETERS[configuration], "Architecture parameter count differs"
    )
    rt.full.configure_personal(model)
    personal = {n: list(p.shape) for n, p in model.named_parameters() if p.requires_grad}
    rt.full.configure_pooled(model)
    report.update(
        total_parameters=total,
        personal_parameter_shapes=personal,
        personal_updated_parameters=sum(
            dict(model.named_parameters())[n].numel() for n in personal
        ),
        initial_state_digest=rt.full.state_digest(model),
    )
    return model.eval(), source, report


def verify_training_subject(initial, oracle_source, configuration, subject, store, device):
    """Train-only real-data verification; no held-out subject or score access."""
    rt = RUNTIME
    store.allowed = {subject}
    features, labels = rt.st.calibration_batch(
        [(subject, int(i)) for i in store.records[subject]["calibration_indices"]], store, device
    )
    checks = {
        "personalization": rt.st.verify_training_subject(initial, subject, store, device, POLICY),
        "calibration_targets_only": {"status": "passed"},
    }
    try:
        rt.st.calibration_batch(
            [(subject, store.records[subject]["evaluation_indices"][0])], store, device
        )
    except ValueError:
        pass
    else:
        raise ValueError("Future label accepted by optimization batch")
    if oracle_source is not None:
        checks["slice_equivalence"] = rt.models.verify_slice(
            oracle_source.to(device).eval(), initial, configuration, features
        )
    # Constant-loss/zero-step case checks eligibility of the unmodified initializer.
    import copy

    _, trace = rt.st.personalized(
        initial, subject, store, device, dict(POLICY, lr=0.0, personal_max_epochs=3)
    )
    require(trace["best_epoch"] == 0, "Personal epoch0 was not retained without improvement")
    checks["epoch0_retention"] = {"status": "passed", "best_epoch": 0}
    trial = rt.full.configure_pooled(copy.deepcopy(initial).to(device))
    parameters = list(trial.parameters())
    optimizer = rt.torch.optim.AdamW(
        parameters, lr=POLICY["lr"], weight_decay=POLICY["weight_decay"]
    )
    if device.type == "cuda":
        rt.torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        objective, _ = rt.full.objective(trial, features, labels, POLICY)
        objective.backward()
        rt.torch.nn.utils.clip_grad_norm_(
            parameters, POLICY["gradient_clip"], error_if_nonfinite=True
        )
        optimizer.step()
    if device.type == "cuda":
        rt.torch.cuda.synchronize(device)
    require(
        all(rt.torch.equal(v, dict(trial.named_buffers())[k]) for k, v in initial.named_buffers()),
        "Pooled verification changed buffers",
    )
    checks["train_only_pooled_updates"] = {
        "status": "passed",
        "steps": 3,
        "batch_windows": len(labels),
        "elapsed_seconds": time.perf_counter() - started,
        "buffer_freeze_verified": True,
        "timing_scope": "three updates on one calibration group, not full-batch throughput estimate",
    }
    require(set(store.cache) == {subject}, "Verification opened other participants")
    return checks


def new_code_hashes():
    return {
        p.name: sha(p)
        for p in sorted(HERE.glob("*"))
        if p.is_file() and (p.suffix == ".py" or p.name == "baseline_source_manifest.json")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-code", type=Path, default=HERE.parent / "core")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--configuration", choices=CONFIGURATIONS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-only", action="store_true")
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    contract_path = HERE / "architecture_protocol.json"
    frozen = contract(contract_path)
    require(
        args.fold in frozen["folds"] and args.seed in frozen["training_seeds"],
        "Run outside schedule",
    )
    rt = load_runtime(args.training_code)
    torch, np = rt.torch, rt.np
    manifest, split, records, store = read_manifest(args.data_dir, args.fold)
    output = args.output_dir.resolve()
    inputs = [p.resolve(strict=True) for p in (args.data_dir, args.training_code, HERE)]
    require(
        not output.exists()
        and not output.is_symlink()
        and all(output != p and p not in output.parents for p in inputs),
        "Output must be new and outside inputs",
    )
    if not args.verify_only:
        require(
            output.name == f"fold{args.fold}_seed{args.seed}"
            and output.parent.name == args.configuration,
            "Output configuration/fold/seed differs",
        )
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    status = {
        "status": "initializing",
        "configuration": args.configuration,
        "fold": args.fold,
        "seed": args.seed,
        "test_predictions_generated": False,
        "source_pretraining_repeated": False,
    }

    def update_status(**values):
        status.update(values)
        status["elapsed_seconds"] = time.time() - started
        write_json(output / "status.json", status)

    update_status()
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device(args.device)
        require(device.type != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
        initial, oracle_source, report = build_initial(args.configuration, args.checkpoint)
        initial = initial.to(device).eval()
        initial_digest = rt.full.state_digest(initial)
        torch.save(rt.full.cpu_state(initial), output / "initial_state.pt")
        initial_sha = sha(output / "initial_state.pt")
        if oracle_source is not None:
            # Run source/subset oracle on TRAIN calibration inputs before any fit.
            person = split["train"][0]
            inputs_for_oracle = rt.st.feature_batch(
                [(person, int(i)) for i in records[person]["calibration_indices"]], store, device
            )
            report["slice_equivalence"] = rt.models.verify_slice(
                oracle_source.to(device).eval(), initial, args.configuration, inputs_for_oracle
            )
            oracle_source = oracle_source.cpu()
        write_json(output / "initialization.json", report)
        code_hashes = new_code_hashes()
        contract_sha = sha(contract_path)
        config = dict(
            POLICY,
            protocol_id=frozen["protocol_id"],
            configuration=args.configuration,
            stages=list(STAGES),
            methods=list(STAGES),
            fold=args.fold,
            seed=args.seed,
            manifest_sha256=MANIFEST_SHA,
            checkpoint_sha256=CHECKPOINT_SHA,
            source_checkpoint_sha256=CHECKPOINT_SHA,
            source_weights_loaded=report["source_weights_loaded"],
            initialization=report["initialization"],
            contract_sha256=contract_sha,
            frozen_protocol=frozen,
            prior_contract_sha256=PRIOR_CONTRACT_SHA,
            frozen_training_code_map_sha256=PORTABLE_CODE_MAP_SHA,
            normalized_code_manifest_sha256=PORTABLE_CODE_MAP_SHA,
            historical_original_training_code_map_sha256=CODE_MAP_SHA,
            portable_export=True,
            initial_state_sha256=initial_sha,
            initial_state_digest=initial_digest,
            total_parameters=report["total_parameters"],
            personal_updated_parameters=report["personal_updated_parameters"],
            personal_parameter_shapes=report["personal_parameter_shapes"],
            training_windows=len(rt.st.rows_for(split["train"], store, "calibration")),
            pooled_targets="calibration_indices of train subjects only",
            train_subject_count=len(split["train"]),
            validation_subject_count=len(split["validation"]),
            test_subject_count=len(split["test"]),
            expected_evaluation_windows=sum(
                len(records[s]["evaluation_indices"]) for s in split["test"]
            ),
            manifest_npz_sha256={s: r["npz_sha256"] for s, r in records.items()},
            code_sha256=code_hashes,
            architecture_code_sha256=code_hashes,
            frozen_executed_modules_sha256={
                name + ".py": rt.code_map[name + ".py"] for name in FROZEN_MODULES
            },
            source_pretraining_repeated=False,
            pooled_training_repeated=True,
            waveform_transform="reverse_time",
            full_waveform_pair_retained=True,
            verify_only=args.verify_only,
            torch=torch.__version__,
            numpy=np.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        )
        write_json(output / "config.json", config)
        if args.verify_only:
            checks = verify_training_subject(
                initial, oracle_source, args.configuration, split["train"][0], store, device
            )
            write_json(output / "verification.json", checks)
            write_json(output / "input_npz_hashes.json", store.hashes)
            require(
                rt.full.state_digest(initial) == initial_digest, "Verification mutated initializer"
            )
            require(
                new_code_hashes() == code_hashes and sha(contract_path) == contract_sha,
                "Code changed during verification",
            )
            update_status(
                status="verified_only", verification_passed=True, test_subject_data_opened=False
            )
            print(json.dumps({"status": status.get("status", "finished")}), flush=True)
            return
        del oracle_source
        pooled, selection = rt.st.train_pooled(
            initial, split, store, device, output / "pooled", args.seed, update_status
        )
        require(
            not set(split["test"]) & set(store.cache),
            "Test participant opened before pooled selection",
        )
        require(
            rt.full.state_digest(initial) == initial_digest, "Pooled training mutated initializer"
        )
        store.allowed.update(split["test"])
        update_status(status="test_personalization", pooled_selection_complete=True)
        personal_dir = output / "personal_states"
        personal_dir.mkdir()
        traces = []
        count = 0
        fields = ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"] + [
            stage + "_" + bp for stage in STAGES for bp in ("sbp", "dbp")
        ]
        with (output / "model_predictions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for number, subject in enumerate(split["test"], 1):
                record = records[subject]
                indices = record["evaluation_indices"]
                reference = record["reference_index"]
                predictions = {
                    stage: rt.st.predict(base, subject, indices, store, device)
                    for stage, base in [("INITIAL", initial), ("POOLED", pooled)]
                }
                arrays = store.get(subject)
                at_reference = rt.st.predict(pooled, subject, [reference], store, device)[0]
                predictions["BC"] = predictions["POOLED"] + arrays["bp"][reference] - at_reference
                for stage, base, base_sha in [
                    ("INITIAL_F", initial, initial_sha),
                    ("POOLED_F", pooled, selection["selected_state_sha256"]),
                ]:
                    personal, trace = rt.st.personalized(base, subject, store, device)
                    require(
                        trace["updated_parameters"] == report["personal_updated_parameters"]
                        and set(trace["trainable_parameter_names"])
                        == set(report["personal_parameter_shapes"]),
                        "Personal mask differs",
                    )
                    predictions[stage] = rt.st.predict(personal, subject, indices, store, device)
                    path = personal_dir / (subject + "_" + stage + ".pt")
                    torch.save(rt.full.snapshot_trainable(personal), path)
                    trace.update(
                        method=stage,
                        configuration=args.configuration,
                        base_checkpoint_sha256=base_sha,
                        personal_state_sha256=sha(path),
                        personal_state_file=path.relative_to(output).as_posix(),
                        checkpoint_kind="trainable tensor overlay on specified base",
                    )
                    traces.append(trace)
                    del personal
                # Evaluation labels are emitted only after that person's calibration selections.
                for j, index in enumerate(indices):
                    row = {
                        "subject_id": subject,
                        "window_id": int(arrays["window_id"][index]),
                        "sbp": float(arrays["bp"][index, 0]),
                        "dbp": float(arrays["bp"][index, 1]),
                        "ref_sbp": float(arrays["bp"][reference, 0]),
                        "ref_dbp": float(arrays["bp"][reference, 1]),
                    }
                    for stage in STAGES:
                        row[stage + "_sbp"], row[stage + "_dbp"] = map(float, predictions[stage][j])
                    writer.writerow(row)
                    count += 1
                write_json(output / "personalization_history.json", traces)
                update_status(test_subjects_completed=number)
                print(
                    json.dumps(
                        {
                            "stage": "personalization",
                            "configuration": args.configuration,
                            "fold": args.fold,
                            "seed": args.seed,
                            "subjects_completed": number,
                        }
                    ),
                    flush=True,
                )
        require(
            count == config["expected_evaluation_windows"]
            and len(traces) == 2 * len(split["test"]),
            "Prediction/trace coverage differs",
        )
        require(
            rt.full.state_digest(initial) == initial_digest
            and sha(output / "initial_state.pt") == initial_sha,
            "Initial model changed",
        )
        require(
            sha(args.data_dir / "subjects_manifest.json") == MANIFEST_SHA
            and sha(args.checkpoint) == CHECKPOINT_SHA,
            "Input source changed",
        )
        require(
            all(sha(store.root / records[s]["npz"]) == value for s, value in store.hashes.items()),
            "NPZ changed",
        )
        require(
            new_code_hashes() == code_hashes and sha(contract_path) == contract_sha,
            "Architecture code changed",
        )
        require(
            all(sha(rt.training_code / name) == value for name, value in rt.code_map.items()),
            "Frozen code changed",
        )
        write_json(output / "input_npz_hashes.json", store.hashes)
        update_status(
            status="complete",
            test_predictions_generated=True,
            test_subjects_completed=len(split["test"]),
            prediction_rows=count,
            predictions_sha256=sha(output / "model_predictions.csv"),
            personal_traces=len(traces),
            initial_state_sha256=initial_sha,
            pooled_state_sha256=selection["selected_state_sha256"],
        )
        print(json.dumps({"status": status.get("status", "finished")}), flush=True)
    except Exception as exc:
        update_status(status="failed", error_type=type(exc).__name__)
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Study command stopped ({type(exc).__name__}). Check the protected paths and protocol inputs."
        ) from None
