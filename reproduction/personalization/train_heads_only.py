"""Exploratory terminal-regression-heads-only F with the frozen full waveform model.

The existing fold/seed PDA state is reused. No pooled training, waveform-feature
caching, encoder bypass, or train/validation-person signal loading occurs in a
real run. Verification uses one training participant and never opens test data.
"""

import argparse
from collections import Counter
import copy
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
MANIFEST_SHA = "5450fbddab187bebcc493862a3483cad4d56636904d62cb70d0e28ef65d897ce"
CHECKPOINT_SHA = "26f4637dec60b1f68066e1ecb923bc5071da1472614bd31ce875418a79f02c7a"
PRIOR_CONTRACT_SHA = "1fbdeda61a940d2894b9980651a90eeeb23597eea3b42018f011f1c88541bf0f"
CODE_MAP_SHA = "6a57df46b66d5258a1bf99e77a34c42dac1c67691f58570ed4d31b65af3e90d0"  # Historical complete study bundle only.
PORTABLE_CODE_MAP_SHA = "8dc3656259c67387a8ce0c69b590b3636d8eff9063404dbb3c62b74b719dc3eb"  # Executed public core subset.
METHOD = "HO_F"
HEAD_MODULES = ("bp_fc.sbp_fc_3", "bp_fc.dbp_fc_3")
HEAD_NAMES = tuple(
    prefix + "." + suffix for prefix in HEAD_MODULES for suffix in ("weight", "bias")
)
HEAD_PARAMETERS = 1110
PDA_ATOL = 1e-5
POLICY = {
    "lr": 1e-4,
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


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_runtime(training_code):
    """Verify bytes before importing any original project implementation."""
    global RUNTIME
    root = Path(training_code).resolve(strict=True)
    code_map = load_json(root / "code_manifest.json")
    require(canonical_sha(code_map) == PORTABLE_CODE_MAP_SHA, "Portable core code manifest differs")
    require(
        all(Path(name).name == name for name in code_map), "Unsafe frozen code manifest filename"
    )
    require(
        all(sha(root / name) == digest for name, digest in code_map.items()),
        "Frozen training code file differs",
    )
    require(
        sha(root / "static_training_protocol.json") == PRIOR_CONTRACT_SHA,
        "Original contract differs",
    )
    sys.path.insert(0, str(root))
    static = importlib.import_module("train_static")
    for name in FROZEN_MODULES:
        module = sys.modules[name]
        location = Path(module.__file__).resolve(strict=True)
        require(
            location.parent == root and sha(location) == code_map[location.name],
            "Imported frozen module differs",
        )
    require(static.POLICY == POLICY, "Original optimizer constants differ")
    RUNTIME = SimpleNamespace(
        st=static,
        full=static.full,
        torch=static.torch,
        np=static.np,
        nn=static.nn,
        code_map=code_map,
        training_code=root,
    )
    return RUNTIME


def runtime():
    require(RUNTIME is not None, "Frozen runtime has not been verified and loaded")
    return RUNTIME


def read_contract(path):
    contract = load_json(path)
    require(
        contract["protocol_id"]
        == "Static184_terminal_regression_heads_only_F_sensitivity_v1_20261127",
        "Wrong sensitivity protocol",
    )
    require(
        contract["method"] == METHOD
        and contract["personal_scope"] == "terminal_regression_heads_only",
        "Wrong sensitivity scope",
    )
    require(
        contract["trainable_module_names"] == list(HEAD_MODULES)
        and contract["trainable_parameter_count"] == HEAD_PARAMETERS,
        "Personal parameter mask differs from terminal-heads-only design",
    )
    require(
        contract["manifest_sha256"] == MANIFEST_SHA
        and contract["source_checkpoint_sha256"] == CHECKPOINT_SHA,
        "Source or data contract differs",
    )
    require(
        contract["prior_contract_sha256"] == PRIOR_CONTRACT_SHA
        and contract["frozen_training_code_map_sha256"] == CODE_MAP_SHA,
        "Frozen training provenance differs",
    )
    require(
        contract["policy"] == POLICY and contract["waveform_transform"] == "reverse_time",
        "Optimizer/input policy differs",
    )
    require(
        contract["folds"] == list(range(5))
        and contract["training_seeds"] == list(range(20261126, 20261131)),
        "Run schedule differs",
    )
    require(
        (contract["participants"], contract["calibration_windows"], contract["evaluation_windows"])
        == (184, 767, 4368),
        "Cohort differs",
    )
    require(
        contract["source_checkpoint_branch"] == "ema"
        and contract["source_pretraining_repeated"] is False
        and contract["pooled_adaptation_repeated"] is False,
        "Source/pooled reuse policy differs",
    )
    require(
        contract["exploratory_after_main_results_known"] is True
        and contract["preregistered"] is False,
        "Exploratory status must be explicit",
    )
    require(
        contract["prior_pda_reprediction"]["atol"] == PDA_ATOL
        and contract["prior_pda_reprediction"]["rtol"] == 0,
        "PDA reproduction tolerance differs",
    )
    return contract


def read_manifest(data_dir, fold):
    manifest_path = Path(data_dir) / "subjects_manifest.json"
    require(sha(manifest_path) == MANIFEST_SHA, "Frozen data manifest differs")
    manifest = load_json(manifest_path)
    records = {r["id"]: r for r in manifest["subjects"]}
    require(len(records) == len(manifest["subjects"]) == 184, "Participant coverage differs")
    require(
        sum(len(r["calibration_indices"]) for r in records.values()) == 767
        and sum(len(r["evaluation_indices"]) for r in records.values()) == 4368,
        "Window budget differs",
    )
    folds = {f["fold"]: f for f in manifest["folds"]}
    require(
        len(folds) == len(manifest["folds"]) == 5 and set(folds) == set(range(5)),
        "Fold coverage differs",
    )
    require(
        Counter(s for f in folds.values() for s in f["test"]) == Counter(records.keys()),
        "Each participant must be held out exactly once",
    )
    for split in folds.values():
        roles = [set(split[key]) for key in ("train", "validation", "test")]
        require(
            all(roles) and not any(roles[a] & roles[b] for a, b in ((0, 1), (0, 2), (1, 2))),
            "Participant roles overlap",
        )
        require(set.union(*roles) == set(records), "Fold has incomplete participant coverage")
        require(
            all(len(split[k]) == len(set(split[k])) for k in ("train", "validation", "test")),
            "Duplicate participant role",
        )
    return manifest, folds[fold], records


def configure_heads(model, expected_count=None):
    """Only two terminal Linear modules; every normalization affine stays frozen."""
    rt = runtime()
    model.eval()
    modules = dict(model.named_modules())
    require(
        all(name in modules and isinstance(modules[name], rt.nn.Linear) for name in HEAD_MODULES),
        "Terminal linear heads missing",
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in HEAD_NAMES)
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    require(set(names) == set(HEAD_NAMES), "Unexpected personal parameter names")
    require(
        all(not module.training for module in model.modules()),
        "Personal model must remain in eval mode",
    )
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if expected_count is not None:
        require(count == expected_count, "Terminal-head parameter count differs")
    return names


def personalized(base, subject, store, device, policy=POLICY, expected_count=None):
    """The frozen Static selection loop with only configure_heads substituted."""
    rt = runtime()
    torch = rt.torch
    full = rt.full
    model = copy.deepcopy(base).to(device)
    names = configure_heads(model, expected_count)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"], weight_decay=policy["weight_decay"])
    rows = [(subject, int(i)) for i in store.records[subject]["calibration_indices"]]
    features, labels = rt.st.calibration_batch(rows, store, device, no_waveform=False)
    require(
        features["ppg"] is not None and features["reference_ppg"] is not None,
        "Full PPG inputs required",
    )
    with torch.no_grad():
        initial, initial_huber = full.objective(model, features, labels, policy)
    best = float(initial)
    best_epoch = 0
    stale = 0
    state = full.snapshot_trainable(model)
    history = [
        {"epoch": 0, "post_update_objective": best, "post_update_huber": float(initial_huber)}
    ]
    epoch = 0
    for epoch in range(1, policy["personal_max_epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = full.objective(model, features, labels, policy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, policy["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            post, huber = full.objective(model, features, labels, policy)
        score = float(post)
        history.append(
            {"epoch": epoch, "post_update_objective": score, "post_update_huber": float(huber)}
        )
        if score < best:
            best = score
            best_epoch = epoch
            stale = 0
            state = full.snapshot_trainable(model)
        else:
            stale += 1
        if stale >= policy["patience"]:
            break
    full.restore_trainable(model, state)
    frozen = full.assert_personal_frozen(base, model)
    with torch.no_grad():
        checked, checked_huber = full.objective(model, features, labels, policy)
    require(
        rt.np.isclose(float(checked), best, rtol=1e-6, atol=1e-6),
        "Restored objective differs from selection",
    )
    require(
        best_epoch == min(range(len(history)), key=lambda i: history[i]["post_update_objective"]),
        "Selected state is not earliest minimum",
    )
    require(best <= float(initial), "Selected calibration objective exceeds epoch0")
    if best_epoch == 0:
        base_parameters = dict(base.named_parameters())
        require(
            all(
                torch.equal(tensor, base_parameters[name].detach().cpu())
                for name, tensor in state.items()
            ),
            "Epoch0 overlay differs from base",
        )
    return model, {
        "subject_id": subject,
        "method": METHOD,
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "initial_calibration_objective": float(initial),
        "initial_calibration_huber": float(initial_huber),
        "best_calibration_objective": best,
        "best_calibration_huber": float(checked_huber),
        "restored_calibration_objective": float(checked),
        "restored_calibration_huber": float(checked_huber),
        "calibration_windows": len(rows),
        "updated_parameters": sum(p.numel() for p in parameters),
        "trainable_parameter_names": names,
        "frozen_tensors_verified": frozen,
        "epoch0_eligible": True,
        "full_waveforms_retained": True,
        "history": history,
    }


def predict(model, subject, indices, store, device):
    return runtime().st.predict(
        model,
        subject,
        indices,
        store,
        device,
        no_waveform=False,
        batch_size=POLICY["inference_batch_size"],
    )


def verify_training_subject(base, subject, store, device, policy=POLICY):
    rt = runtime()
    full = rt.full
    base_digest = full.state_digest(base)
    counts = {"temporal_encoder": 0, "frequency_encoder": 0}
    handles = []
    # Deepcopy copies these hooks, allowing the actual optimizer model's complete
    # encoder calls to be counted without replacing or caching the forward path.
    for name in counts:

        def hook(module, inputs, output, key=name):
            counts[key] += 1

        handles.append(getattr(base, name).register_forward_hook(hook))
    try:
        short = dict(policy, personal_max_epochs=3)
        first, info = personalized(base, subject, store, device, short, HEAD_PARAMETERS)
        future = store.records[subject]["evaluation_indices"]
        indices = future[:2]
        predictions = predict(first, subject, indices, store, device)
        initial_features = rt.st.feature_batch(
            [(subject, int(i)) for i in indices], store, device, False
        )
        arrays = store.get(subject)
        bp = arrays["bp"].copy()
        grade = arrays["grade"].copy()
        try:
            arrays["bp"][future] += 1000
            arrays["grade"][future] += 100
            other_features = rt.st.feature_batch(
                [(subject, int(i)) for i in indices], store, device, False
            )
            require(
                all(
                    rt.torch.equal(initial_features[k], other_features[k]) for k in initial_features
                ),
                "Future labels changed inputs",
            )
            second, other = personalized(base, subject, store, device, short, HEAD_PARAMETERS)
            require(
                rt.np.array_equal(predictions, predict(second, subject, indices, store, device)),
                "Future labels changed predictions",
            )
            require(
                info == other and full.state_digest(first) == full.state_digest(second),
                "Future labels changed personal selection",
            )
        finally:
            arrays["bp"][:] = bp
            arrays["grade"][:] = grade
        require(all(counts.values()), "Both full waveform encoders must execute")
        require(full.state_digest(base) == base_digest, "Verification mutated the pooled base")
        return {
            "status": "passed",
            "training_subject_id": subject,
            "test_subject_data_opened": False,
            "updated_parameters": info["updated_parameters"],
            "trainable_parameter_names": info["trainable_parameter_names"],
            "frozen_parameters_and_buffers": True,
            "future_labels_do_not_change_inputs": True,
            "future_labels_do_not_change_selection_or_predictions": True,
            "source_unchanged": True,
            "restored_score_matches_selected_state": True,
            "epoch0_recorded": info["history"][0]["epoch"] == 0,
            "full_encoder_forward_calls": counts,
            "checks": {
                "mask": "passed",
                "frozen_tensors": "passed",
                "postselection_score": "passed",
                "future_label_grade_mutation": "passed",
                "full_waveforms": "passed",
            },
        }
    finally:
        for handle in handles:
            handle.remove()


def load_prior(prior_results, fold, seed, split, records):
    rt = runtime()
    folder = Path(prior_results) / "models" / f"fold{fold}_seed{seed}"
    paths = {
        name: folder / name
        for name in (
            "config.json",
            "status.json",
            "full_pooled/pooled_selection.json",
            "full_pooled/pooled_training_history.json",
            "full_pooled/pooled_selected_state.pt",
        )
    }
    hashes = {name: sha(path) for name, path in paths.items()}
    config = load_json(paths["config.json"])
    status = load_json(paths["status.json"])
    selection = load_json(paths["full_pooled/pooled_selection.json"])
    history = load_json(paths["full_pooled/pooled_training_history.json"])
    require(
        config["fold"] == status["fold"] == fold and config["seed"] == status["seed"] == seed,
        "Prior fold/seed differs",
    )
    require(
        status["status"] == "complete"
        and status["both_pooled_selections_complete"] is True
        and status["test_predictions_generated"] is True
        and status["test_subjects_completed"] == len(split["test"]),
        "Prior run incomplete",
    )
    require(
        config["contract_sha256"] == config["protocol_sha256"] == PRIOR_CONTRACT_SHA
        and config["manifest_sha256"] == MANIFEST_SHA
        and config["checkpoint_sha256"] == CHECKPOINT_SHA,
        "Prior provenance differs",
    )
    require(
        config["checkpoint_key"] == "ema"
        and config["waveform_transform"] == "reverse_time"
        and config["source_pretraining_repeated"] is False
        and config["verify_only"] is False,
        "Prior method setup differs",
    )
    require(
        config["code_sha256"]
        == {name + ".py": rt.code_map[name + ".py"] for name in FROZEN_MODULES},
        "Prior executed code differs",
    )
    require(
        config["frozen_protocol"] == load_json(rt.training_code / "static_training_protocol.json")
        and all(config[key] == value for key, value in POLICY.items()),
        "Prior embedded contract/optimizer differs",
    )
    training_windows = sum(len(records[s]["calibration_indices"]) for s in split["train"])
    require(
        config["training_windows"] == selection["training_windows"] == training_windows
        and config["pooled_targets"] == "calibration_indices of train subjects only",
        "Prior pooled label budget differs",
    )
    require(
        selection["test_labels_opened_before_selection"] is False
        and selection["epoch0_eligible"] is True,
        "Prior selection gate differs",
    )
    require(
        selection["selected_state_sha256"] == hashes["full_pooled/pooled_selected_state.pt"],
        "Prior pooled state hash differs",
    )
    require(
        [h["epoch"] for h in history] == list(range(selection["epochs_run"] + 1)),
        "Prior pooled history has gaps",
    )
    scores = [h["validation_subject_balanced_mae"] for h in history]
    require(
        all(rt.np.isfinite(v) for v in scores)
        and selection["best_epoch"] == min(range(len(scores)), key=lambda i: scores[i]),
        "Prior pooled selection is not its earliest validation minimum",
    )
    require(
        scores[selection["best_epoch"]] == selection["best_validation_subject_balanced_mae"],
        "Prior selected score differs",
    )
    model = rt.st.build_model()
    state = rt.torch.load(
        paths["full_pooled/pooled_selected_state.pt"], map_location="cpu", weights_only=True
    )
    expected = model.state_dict()
    require(isinstance(state, dict) and set(state) == set(expected), "Pooled state keys differ")
    require(
        all(
            isinstance(v, rt.torch.Tensor)
            and v.shape == expected[n].shape
            and v.dtype == expected[n].dtype
            and rt.torch.isfinite(v).all().item()
            for n, v in state.items()
        ),
        "Pooled state schema or finite values differ",
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    configure_heads(model, HEAD_PARAMETERS)
    return model, {
        "paths": paths,
        "hashes": hashes,
        "folder": folder,
        "selection": selection,
        "status": status,
    }


def read_prior_predictions(prior, split, records):
    rt = runtime()
    path = prior["folder"] / "model_predictions.csv"
    digest = sha(path)
    require(
        digest == prior["status"]["predictions_sha256"], "Archived prediction file hash differs"
    )
    predictions = {}
    people = set(split["test"])
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(
            {"subject_id", "window_id", "PDA_sbp", "PDA_dbp"} <= set(reader.fieldnames or []),
            "Archived PDA columns missing",
        )
        for row in reader:
            key = (row["subject_id"], int(row["window_id"]))
            require(
                key[0] in people and key not in predictions, "Archived PDA participant/key differs"
            )
            values = [float(row["PDA_sbp"]), float(row["PDA_dbp"])]
            require(rt.np.isfinite(values).all(), "Archived PDA prediction is nonfinite")
            predictions[key] = values
    require(
        len(predictions)
        == prior["status"]["prediction_rows"]
        == sum(len(records[s]["evaluation_indices"]) for s in people),
        "Archived prediction coverage differs",
    )
    prior["paths"]["model_predictions.csv"] = path
    prior["hashes"]["model_predictions.csv"] = digest
    return predictions


def check_prior_prediction(values, subject, window_ids, archived, atol=PDA_ATOL):
    rt = runtime()
    keys = [(subject, int(w)) for w in window_ids]
    require(
        len(set(keys)) == len(keys) and all(k in archived for k in keys),
        "PDA evaluation keys differ",
    )
    expected = rt.np.asarray([archived[k] for k in keys], dtype=rt.np.float64)
    require(
        values.shape == expected.shape and rt.np.isfinite(values).all(),
        "PDA rerun predictions invalid",
    )
    difference = float(rt.np.max(rt.np.abs(values.astype(rt.np.float64) - expected)))
    require(
        rt.np.allclose(values, expected, rtol=0, atol=atol),
        "Reused full PDA predictions differ from archived PDA beyond 1e-5",
    )
    return difference


def new_code_hashes():
    return {path.name: sha(path) for path in sorted(HERE.glob("*.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--prior-results", type=Path, required=True)
    parser.add_argument("--training-code", type=Path, default=HERE.parent / "core")
    parser.add_argument("--output-dir", type=Path, required=True)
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
    contract_path = HERE / "static_personal_sensitivity_protocol.json"
    contract = read_contract(contract_path)
    contract_sha = sha(contract_path)
    require(
        args.fold in contract["folds"] and args.seed in contract["training_seeds"],
        "Run outside fixed schedule",
    )
    rt = load_runtime(args.training_code)
    torch = rt.torch
    np = rt.np
    manifest, split, records = read_manifest(args.data_dir, args.fold)
    output = args.output_dir.resolve()
    inputs = [
        Path(p).resolve(strict=True)
        for p in (args.data_dir, args.prior_results, args.training_code, HERE)
    ]
    require(
        not output.exists()
        and not output.is_symlink()
        and all(output != p and p not in output.parents for p in inputs),
        "Output must be new and outside every input directory",
    )
    if not args.verify_only:
        require(
            output.name == f"fold{args.fold}_seed{args.seed}",
            "Output run name differs from fold/seed",
        )
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    status = {
        "status": "initializing",
        "fold": args.fold,
        "seed": args.seed,
        "test_predictions_generated": False,
        "source_pretraining_repeated": False,
        "pooled_adaptation_repeated": False,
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
        base, prior = load_prior(args.prior_results, args.fold, args.seed, split, records)
        base = base.to(device).eval()
        base_digest = rt.full.state_digest(base)
        allowed = {split["train"][0]} if args.verify_only else set(split["test"])
        store = rt.st.StaticStore(
            args.data_dir, manifest["subjects"], "reverse_time", allowed=allowed
        )
        code_hashes = new_code_hashes()
        config = dict(
            POLICY,
            protocol_id=contract["protocol_id"],
            method=METHOD,
            methods=[METHOD],
            fold=args.fold,
            seed=args.seed,
            personal_scope="terminal_regression_heads_only",
            trainable_parameter_names=list(HEAD_NAMES),
            updated_parameters=HEAD_PARAMETERS,
            manifest_sha256=MANIFEST_SHA,
            source_checkpoint_sha256=CHECKPOINT_SHA,
            checkpoint_sha256=CHECKPOINT_SHA,
            contract_sha256=contract_sha,
            frozen_protocol=contract,
            prior_contract_sha256=PRIOR_CONTRACT_SHA,
            frozen_training_code_map_sha256=PORTABLE_CODE_MAP_SHA,
            normalized_code_manifest_sha256=PORTABLE_CODE_MAP_SHA,
            historical_original_training_code_map_sha256=CODE_MAP_SHA,
            portable_export=True,
            prior_pooled_state_sha256=prior["selection"]["selected_state_sha256"],
            prior_selected_state_sha256=prior["selection"]["selected_state_sha256"],
            prior_config_sha256=prior["hashes"]["config.json"],
            prior_selection_sha256=prior["hashes"]["full_pooled/pooled_selection.json"],
            prior_status_sha256=prior["hashes"]["status.json"],
            source_pretraining_repeated=False,
            pooled_adaptation_repeated=False,
            waveform_transform="reverse_time",
            full_waveforms_retained=True,
            encoder_feature_cache_used=False,
            personal_targets="only current participant calibration_indices",
            manifest_npz_sha256={
                subject: record["npz_sha256"] for subject, record in records.items()
            },
            sensitivity_code_sha256=code_hashes,
            code_sha256=code_hashes,
            frozen_executed_modules_sha256={
                n + ".py": rt.code_map[n + ".py"] for n in FROZEN_MODULES
            },
            verify_only=args.verify_only,
            actual_signal_roles_opened="one_training_participant"
            if args.verify_only
            else "test_only",
            test_subject_count=len(split["test"]),
            calibration_windows_in_test_fold=sum(
                len(records[s]["calibration_indices"]) for s in split["test"]
            ),
            expected_evaluation_windows=sum(
                len(records[s]["evaluation_indices"]) for s in split["test"]
            ),
            torch=torch.__version__,
            numpy=np.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            prior_pda_reprediction_atol=PDA_ATOL,
            prior_pda_reprediction_rtol=0,
            prior_pda_reprediction_verified=False,
            prior_pda_max_abs_difference=None,
        )
        write_json(output / "config.json", config)
        write_json(output / "prior_inputs_sha256.json", prior["hashes"])
        if args.verify_only:
            verification = verify_training_subject(base, split["train"][0], store, device)
            require(
                set(store.cache) == {split["train"][0]}, "Verification opened another participant"
            )
            write_json(output / "verification.json", verification)
            write_json(output / "input_npz_hashes.json", store.hashes)
            require(
                new_code_hashes() == code_hashes and sha(contract_path) == contract_sha,
                "Sensitivity code changed during verification",
            )
            require(
                all(sha(p) == prior["hashes"][k] for k, p in prior["paths"].items()),
                "Prior inputs changed during verification",
            )
            update_status(
                status="verified_only", verification_passed=True, test_subject_data_opened=False
            )
            print(json.dumps({"status": status.get("status", "finished")}), flush=True)
            return
        archived = read_prior_predictions(prior, split, records)
        config["prior_predictions_sha256"] = prior["hashes"]["model_predictions.csv"]
        write_json(output / "config.json", config)
        write_json(output / "prior_inputs_sha256.json", prior["hashes"])
        personal_dir = output / "personal_states"
        personal_dir.mkdir()
        traces = []
        row_count = 0
        maximum_difference = 0.0
        fields = [
            "subject_id",
            "window_id",
            "sbp",
            "dbp",
            "ref_sbp",
            "ref_dbp",
            "HO_F_sbp",
            "HO_F_dbp",
        ]
        update_status(status="personalization", prior_pda_reprediction_verified=False)
        with (output / "model_predictions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for number, subject in enumerate(split["test"], 1):
                record = records[subject]
                indices = record["evaluation_indices"]
                reference = record["reference_index"]
                arrays = store.get(subject)
                before = predict(base, subject, indices, store, device)
                difference = check_prior_prediction(
                    before, subject, arrays["window_id"][indices], archived
                )
                maximum_difference = max(maximum_difference, difference)
                personal, trace = personalized(
                    base, subject, store, device, expected_count=HEAD_PARAMETERS
                )
                values = predict(personal, subject, indices, store, device)
                require(
                    rt.full.state_digest(base) == base_digest,
                    "Personal update mutated shared pooled base",
                )
                path = personal_dir / (subject + "_HO_F.pt")
                torch.save(rt.full.snapshot_trainable(personal), path)
                trace.update(
                    base_checkpoint_sha256=config["prior_pooled_state_sha256"],
                    personal_state_sha256=sha(path),
                    checkpoint_kind="terminal regression head parameter overlay on recorded full PDA base",
                    personal_state_file=str(path.relative_to(output)).replace("\\", "/"),
                    prior_pda_reprediction_verified=True,
                    prior_pda_max_abs_difference=difference,
                    prior_pda_reprediction_atol=PDA_ATOL,
                    prior_pda_reprediction_rtol=0,
                )
                traces.append(trace)
                # Evaluation labels are used only here, after calibration selection,
                # to emit the final matched prediction file for later metrics.
                for j, index in enumerate(indices):
                    writer.writerow(
                        {
                            "subject_id": subject,
                            "window_id": int(arrays["window_id"][index]),
                            "sbp": float(arrays["bp"][index, 0]),
                            "dbp": float(arrays["bp"][index, 1]),
                            "ref_sbp": float(arrays["bp"][reference, 0]),
                            "ref_dbp": float(arrays["bp"][reference, 1]),
                            "HO_F_sbp": float(values[j, 0]),
                            "HO_F_dbp": float(values[j, 1]),
                        }
                    )
                    row_count += 1
                write_json(output / "personalization_history.json", traces)
                update_status(
                    test_subjects_completed=number, prior_pda_max_abs_difference=maximum_difference
                )
                print(
                    json.dumps(
                        {
                            "stage": "HO_F",
                            "fold": args.fold,
                            "seed": args.seed,
                            "subjects_completed": number,
                        }
                    ),
                    flush=True,
                )
                del personal
        require(
            row_count == config["expected_evaluation_windows"]
            and set(store.cache) == set(split["test"]),
            "Test coverage or signal access differs",
        )
        require(
            sha(Path(args.data_dir) / "subjects_manifest.json") == MANIFEST_SHA,
            "Manifest changed during execution",
        )
        require(
            all(sha(store.root / records[s]["npz"]) == value for s, value in store.hashes.items()),
            "Opened NPZ changed during execution",
        )
        require(
            all(sha(path) == prior["hashes"][key] for key, path in prior["paths"].items()),
            "Prior input changed during execution",
        )
        require(
            new_code_hashes() == code_hashes and sha(contract_path) == contract_sha,
            "Sensitivity code/contract changed during execution",
        )
        require(
            all(sha(rt.training_code / name) == value for name, value in rt.code_map.items()),
            "Frozen training code changed during execution",
        )
        write_json(output / "input_npz_hashes.json", store.hashes)
        config.update(
            prior_pda_reprediction_verified=True, prior_pda_max_abs_difference=maximum_difference
        )
        write_json(output / "config.json", config)
        update_status(
            status="complete",
            test_predictions_generated=True,
            test_subjects_completed=len(split["test"]),
            prediction_rows=row_count,
            predictions_sha256=sha(output / "model_predictions.csv"),
            prior_pda_reprediction_verified=True,
            prior_pda_max_abs_difference=maximum_difference,
            prior_pda_reprediction_atol=PDA_ATOL,
            prior_pda_reprediction_rtol=0,
            train_or_validation_subject_signals_opened=False,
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
