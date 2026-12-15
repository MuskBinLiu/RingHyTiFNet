"""Prespecified four-stage dynamic experiment, not a historical-run reproduction.

Only train participants' initial windows enter pooled optimization. Validation
participants' later windows select the pooled model. Individual updates use only
their initial windows; future BP/grade are never model inputs or selection data.
"""

from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from checkpoint import load_strict, sha256
from model import FULL_CONFIG, build_model
from run_model import Subjects, rows_for, train_batches


POLICY = {
    "id": "RingBP_dynamic_stages_initialization_only_v1_20261126",
    "lr": 1e-4,
    "weight_decay": 1e-2,
    "huber_delta": 5.0,
    "extra_l2": 5e-4,
    "gradient_clip": 0.5,
    "pooled_batch_size": 32,
    "inference_batch_size": 128,
    "pooled_max_epochs": 200,
    "personal_max_epochs": 100,
    "patience": 3,
    "learning_rate_schedule": "constant; explicit new protocol choice",
    "patience_provenance": "3 from manuscript, not verified historical execution",
    "pooled_selection": "validation mean of participant-level SBP/DBP MAEs",
    "personal_selection": "post-update calibration Huber plus extra L2; no future labels",
    "pooled_mode": "eval; all parameters trainable, including BN affine; BN statistics fixed",
    "personal_mode": "eval; temporal/head trainable except BatchNorm/InstanceNorm affine; frequency frozen",
    "target_loss": "equal-outcome Huber plus extra L2; no target-stage EMA or uncertainty MTL",
    "pooled_targets": "calibration_indices of train subjects only",
    "reference": "earliest calibration window; its numerical BP and stored grade",
    "calibration": "existing first-30-second manifest; no supplementation or label change",
    "calibration_information": "1-3 continuous-reference windows, not one cuff event",
    "interpretation": "source-initialized DA/F mechanism comparison after viewed pilot; not preregistered validation",
    "frequency_conflict": "primary follows manuscript frozen-frequency F, not candidate method10",
    "pooled_train_weighting": "equal windows",
    "source_pretraining_repeated": False,
}
EXPECTED_CHECKPOINT = "26f4637dec60b1f68066e1ecb923bc5071da1472614bd31ce875418a79f02c7a"
EXPECTED_MANIFEST = "0b1bfc74ff62493eade1fabf5fedc6ea8e8470a5675a43c137143a17df54e4ea"
NORMALIZATIONS = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)
METHODS = ("P", "PF", "PDA", "PDAF", "BC")


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(tuple(a.shape)).encode())
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def feature_batch(rows, store, device):
    """No target BP or target BP grade is constructed in the feature path."""
    fields = {k: [] for k in ("ppg", "reference_ppg", "reference_bp", "hr", "grade", "di")}
    for subject, index in rows:
        a = store.get(subject)
        reference = int(store.records[subject]["reference_index"])
        for destination, source, location in (
            ("ppg", "ppg", index),
            ("reference_ppg", "ppg", reference),
            ("reference_bp", "bp", reference),
            ("hr", "hr", index),
            ("grade", "grade", reference),
            ("di", "di", index),
        ):
            fields[destination].append(a[source][location])
    return {
        k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
        for k, v in fields.items()
    }


def calibration_batch(rows, store, device):
    for subject, index in rows:
        if index not in store.records[subject]["calibration_indices"]:
            raise ValueError("Optimization target is outside initial calibration segment")
    features = feature_batch(rows, store, device)
    labels = torch.as_tensor(
        np.asarray([store.get(s)["bp"][i] for s, i in rows]), dtype=torch.float32, device=device
    )
    return features, labels


def forward(model, features):
    output = model(
        features["ppg"],
        features["reference_ppg"],
        features["reference_bp"],
        features["hr"],
        features["grade"],
        features["di"],
    )[0]
    if output.ndim != 2 or output.shape[1] != 2 or not torch.isfinite(output).all():
        raise ValueError("Invalid or nonfinite model prediction")
    return output


def predict(model, subject, indices, store, device, batch_size=128):
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            rows = [(subject, int(i)) for i in indices[start : start + batch_size]]
            values.append(forward(model, feature_batch(rows, store, device)).cpu().numpy())
    return np.concatenate(values, axis=0)


def validation_score(model, subjects, store, device):
    errors = []
    for subject in subjects:
        indices = store.records[subject]["evaluation_indices"]
        values = predict(model, subject, indices, store, device, POLICY["inference_batch_size"])
        errors.append(np.abs(values - store.get(subject)["bp"][indices]).mean(axis=0))
    means = np.mean(errors, axis=0)
    return float(means.mean()), list(map(float, means))


def configure_pooled(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model


def configure_personal(model):
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            name.startswith(("temporal_encoder.", getattr(model, "personal_head", "bp_fc.")))
        )
    for module in model.modules():
        if isinstance(module, NORMALIZATIONS):
            module.eval()
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad_(False)
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not names or any(name.startswith("frequency_encoder.") for name in names):
        raise ValueError("Unexpected personalization parameter mask")
    return names


def objective(model, features, labels, policy=POLICY):
    huber = nn.functional.huber_loss(
        forward(model, features), labels, delta=policy["huber_delta"], reduction="mean"
    )
    penalty = sum(
        (
            p.abs().square().sum()
            for name, p in model.named_parameters()
            if p.requires_grad and "weight" in name
        ),
        huber.new_zeros(()),
    )
    total = huber + policy["extra_l2"] * penalty
    if not torch.isfinite(total):
        raise ValueError("Nonfinite optimization objective")
    return total, huber


def snapshot_trainable(model):
    return {
        name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad
    }


def restore_trainable(model, state):
    parameters = dict(model.named_parameters())
    expected = {name for name, p in parameters.items() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("Personal checkpoint parameter names differ")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].device))


def personalized(base, subject, store, device, policy=POLICY):
    """Each invocation deep-copies its start; no state is passed between people."""
    model = copy.deepcopy(base).to(device)
    names = configure_personal(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"], weight_decay=policy["weight_decay"])
    rows = [(subject, int(i)) for i in store.records[subject]["calibration_indices"]]
    features, labels = calibration_batch(rows, store, device)
    best = float("inf")
    best_epoch = 0
    stale = 0
    best_state = None
    history = []
    for epoch in range(1, policy["personal_max_epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = objective(model, features, labels, policy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, policy["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            post, huber = objective(model, features, labels, policy)
        score = float(post)
        history.append(
            {"epoch": epoch, "post_update_objective": score, "post_update_huber": float(huber)}
        )
        if score < best:
            best = score
            best_epoch = epoch
            stale = 0
            best_state = snapshot_trainable(model)
        else:
            stale += 1
        if stale >= policy["patience"]:
            break
    if best_state is None:
        raise ValueError("No personalized state selected")
    restore_trainable(model, best_state)
    return model, {
        "subject_id": subject,
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "best_calibration_objective": best,
        "calibration_windows": len(rows),
        "updated_parameters": sum(p.numel() for p in parameters),
        "trainable_parameter_names": names,
        "history": history,
    }


def assert_personal_frozen(base, personal):
    before = base.state_dict()
    after = personal.state_dict()
    trainable = {name for name, p in personal.named_parameters() if p.requires_grad}
    for name in before:
        if name not in trainable and not torch.equal(before[name], after[name]):
            raise AssertionError("Frozen parameter or buffer changed: " + name)
    return len(before) - len(trainable)


def verify_training_subject(source, subject, store, device):
    """Real training person's data only; no held-out-person data is opened."""
    record = store.records[subject]
    indices = record["evaluation_indices"][:2]
    base_hash = state_digest(source)
    short = dict(POLICY, personal_max_epochs=3)
    first, info = personalized(source, subject, store, device, short)
    frozen = assert_personal_frozen(source, first)
    before = predict(first, subject, indices, store, device)
    a = store.get(subject)
    bp = a["bp"].copy()
    grade = a["grade"].copy()
    future = record["evaluation_indices"]
    try:
        a["bp"][future] += np.float32(1000)
        a["grade"][future] += np.float32(100)
        second, info_second = personalized(source, subject, store, device, short)
        after = predict(second, subject, indices, store, device)
        assert np.array_equal(before, after), "Future label mutation changed predictions"
        for name, value in first.state_dict().items():
            assert torch.equal(value, second.state_dict()[name]), "Future labels changed F state"
        assert info == info_second, "Future labels changed epoch selection"
    finally:
        a["bp"][:] = bp
        a["grade"][:] = grade
    assert state_digest(source) == base_hash, "Individual adaptation mutated its source"
    return {
        "status": "passed",
        "training_subject": subject,
        "real_later_training_windows_checked": len(indices),
        "future_bp_and_grade_mutation_changes_predictions": False,
        "future_bp_and_grade_mutation_changes_personal_state_or_selection": False,
        "base_model_unchanged": True,
        "frozen_tensors_checked": frozen,
        "updated_parameters": info["updated_parameters"],
        "test_subject_data_opened": False,
        "verification_personal_updates_cap": 3,
    }


def parse_manifest(root, path, fold):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    matches = [item for item in manifest["folds"] if item["fold"] == fold]
    if len(matches) != 1:
        raise ValueError("Fold absent or duplicated")
    split = matches[0]
    roles = [set(split[k]) for k in ("train", "validation", "test")]
    if any(not role for role in roles) or any(
        roles[a] & roles[b] for a, b in ((0, 1), (0, 2), (1, 2))
    ):
        raise ValueError("Empty or overlapping participant roles")
    if any(len(split[k]) != len(set(split[k])) for k in ("train", "validation", "test")):
        raise ValueError("Repeated participant within role")
    store = Subjects(root, manifest["subjects"], manifest["protocol"]["window_duration_raw_units"])
    if set.union(*roles) != set(store.records):
        raise ValueError("Roles do not exactly cover manifest")
    return manifest, split, store


def verify_frozen_protocol(path):
    """Stop on drift between the reviewed protocol and the executed constants."""
    frozen = json.loads(path.read_text(encoding="utf-8"))
    checks = {
        "id": (frozen["protocol_id"], POLICY["id"]),
        "manifest": (frozen["manifest_sha256"], EXPECTED_MANIFEST),
        "checkpoint": (frozen["source_checkpoint_sha256"], EXPECTED_CHECKPOINT),
        "checkpoint_branch": (frozen["source_checkpoint_branch"], "ema"),
        "source_pretraining_repeated": (frozen["source_pretraining_repeated"], False),
        "lr": (frozen["target_training"]["learning_rate"], POLICY["lr"]),
        "weight_decay": (frozen["target_training"]["weight_decay"], POLICY["weight_decay"]),
        "clip": (frozen["target_training"]["gradient_clip_norm"], POLICY["gradient_clip"]),
        "pool_batch": (frozen["pooled"]["batch_size"], POLICY["pooled_batch_size"]),
        "pool_epochs": (frozen["pooled"]["maximum_epochs"], POLICY["pooled_max_epochs"]),
        "pool_patience": (frozen["pooled"]["patience"], POLICY["patience"]),
        "personal_epochs": (
            frozen["personalization"]["maximum_epochs"],
            POLICY["personal_max_epochs"],
        ),
        "personal_patience": (frozen["personalization"]["patience"], POLICY["patience"]),
        "arms": (frozen["arms"], list(METHODS[:4])),
    }
    for name, (stated, executed) in checks.items():
        if stated != executed:
            raise ValueError("Frozen protocol differs from executed setting: " + name)
    return frozen


def train_pooled(source, split, store, device, output, seed, update_status):
    model = configure_pooled(copy.deepcopy(source).to(device))
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=POLICY["lr"], weight_decay=POLICY["weight_decay"])
    rows = rows_for(split["train"], store, "calibration")
    rng = np.random.default_rng(seed)
    best = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, POLICY["pooled_max_epochs"] + 1):
        model.eval()
        total_loss = 0.0
        total_huber = 0.0
        count = 0
        for selected in train_batches(rows, POLICY["pooled_batch_size"], rng):
            features, labels = calibration_batch(selected, store, device)
            optimizer.zero_grad(set_to_none=True)
            loss, huber = objective(model, features, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, POLICY["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            total_loss += float(loss.detach()) * len(selected)
            total_huber += float(huber.detach()) * len(selected)
            count += len(selected)
        score, mae = validation_score(model, split["validation"], store, device)
        history.append(
            {
                "epoch": epoch,
                "training_objective": total_loss / count,
                "training_huber": total_huber / count,
                "validation_subject_balanced_mae": score,
                "validation_sbp_dbp_mae": mae,
            }
        )
        if score < best:
            best = score
            best_epoch = epoch
            stale = 0
            torch.save(cpu_state(model), output / "pooled_selected_state.pt")
        else:
            stale += 1
        write_json(output / "pooled_training_history.json", history)
        update_status(
            status="pooled_training", epoch=epoch, best_epoch=best_epoch, best_validation_mae=best
        )
        if epoch == 1 or epoch % 10 == 0 or stale >= POLICY["patience"]:
            print(json.dumps({"stage": "pooled", **history[-1]}), flush=True)
        if stale >= POLICY["patience"]:
            break
    model.load_state_dict(
        torch.load(output / "pooled_selected_state.pt", map_location=device, weights_only=True),
        strict=True,
    )
    selection = {
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_validation_subject_balanced_mae": best,
        "training_windows": len(rows),
        "training_participants": len(split["train"]),
        "trainable_parameter_names": [
            name for name, p in model.named_parameters() if p.requires_grad
        ],
        "updated_parameters": sum(p.numel() for p in parameters),
        "selected_state_sha256": sha256(output / "pooled_selected_state.pt"),
        "test_labels_opened_before_selection": False,
    }
    write_json(output / "pooled_selection.json", selection)
    return model.eval(), selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-key", choices=["ema"], default="ema")
    parser.add_argument("--checkpoint-sha256", default=EXPECTED_CHECKPOINT)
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
    if args.checkpoint_sha256 != EXPECTED_CHECKPOINT:
        parser.error("This fixed-source protocol requires the prespecified checkpoint hash")
    frozen_path = Path(__file__).resolve().with_name("protocol_frozen.json")
    frozen_protocol = verify_frozen_protocol(frozen_path)
    if (
        args.fold not in frozen_protocol["folds"]
        or args.seed not in frozen_protocol["training_seeds"]
    ):
        parser.error("Fold/seed is outside the fixed experiment schedule")
    args.data_dir = args.data_dir.resolve(strict=True)
    args.manifest = args.manifest or args.data_dir / "subjects_manifest.json"
    if sha256(args.manifest) != EXPECTED_MANIFEST:
        raise ValueError("Manifest differs from the prespecified data split")
    manifest, split, store = parse_manifest(args.data_dir, args.manifest, args.fold)
    output = args.output_dir.resolve()
    if output.exists() or output == args.data_dir or args.data_dir in output.parents:
        raise ValueError("Output must be a new directory outside input data")
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    status = {
        "status": "initializing",
        "fold": args.fold,
        "seed": args.seed,
        "test_predictions_generated": False,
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
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("Requested CUDA is unavailable")
        source = build_model()
        report = load_strict(source, args.checkpoint, args.checkpoint_key, args.checkpoint_sha256)
        write_json(output / "checkpoint_load.json", report)
        source = source.to(device).eval()
        config = dict(
            POLICY,
            fold=args.fold,
            seed=args.seed,
            architecture=FULL_CONFIG,
            manifest_sha256=sha256(args.manifest),
            checkpoint_sha256=report["checkpoint_sha256"],
            protocol_sha256=sha256(frozen_path),
            frozen_protocol=frozen_protocol,
            checkpoint_key=args.checkpoint_key,
            source_pretraining_seed_repeated=False,
            methods=list(METHODS),
            torch=torch.__version__,
            numpy=np.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            train_subject_count=len(split["train"]),
            validation_subject_count=len(split["validation"]),
            test_subject_count=len(split["test"]),
            training_windows=len(rows_for(split["train"], store, "calibration")),
            dataset_protocol=manifest["protocol"],
            verify_only=args.verify_only,
        )
        code_paths = set(Path(__file__).resolve().parent.glob("*.py"))
        for name in ("model.py", "checkpoint.py", "run_model.py", "complex_layers.py"):
            path = Path(
                sys.modules[
                    {
                        "model.py": "model",
                        "checkpoint.py": "checkpoint",
                        "run_model.py": "run_model",
                        "complex_layers.py": "complex_layers",
                    }[name]
                ].__file__
            )
            code_paths.add(path)
        config["code_sha256"] = {p.name: sha256(p) for p in sorted(code_paths)}
        write_json(output / "config.json", config)
        if args.verify_only:
            verification = verify_training_subject(source, split["train"][0], store, device)
            write_json(output / "verification.json", verification)
            update_status(
                status="verified_only",
                verification_passed=True,
                test_subject_data_opened=False,
                test_predictions_generated=False,
            )
            print(json.dumps({"status": status.get("status", "finished")}), flush=True)
            return
        pooled, selection = train_pooled(
            source, split, store, device, output, args.seed, update_status
        )
        # A selected model, selection metadata and configuration exist before test-role data is opened.
        update_status(
            status="test_personalization", selected_state_sha256=selection["selected_state_sha256"]
        )
        personal_dir = output / "personal_states"
        personal_dir.mkdir()
        fields = ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"]
        fields += [method + "_" + bp for method in METHODS for bp in ("sbp", "dbp")]
        traces = []
        count = 0
        with (output / "model_predictions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for number, subject in enumerate(split["test"], start=1):
                record = store.records[subject]
                indices = record["evaluation_indices"]
                reference = int(record["reference_index"])
                predictions = {
                    "P": predict(source, subject, indices, store, device),
                    "PDA": predict(pooled, subject, indices, store, device),
                }
                at_reference = predict(pooled, subject, [reference], store, device)[0]
                a = store.get(subject)
                predictions["BC"] = predictions["PDA"] + a["bp"][reference] - at_reference
                for method, base, base_sha in (
                    ("PF", source, report["checkpoint_sha256"]),
                    ("PDAF", pooled, selection["selected_state_sha256"]),
                ):
                    personal, trace = personalized(base, subject, store, device)
                    predictions[method] = predict(personal, subject, indices, store, device)
                    # Only changed parameters are saved; unchanged tensors come from the recorded base.
                    changed = snapshot_trainable(personal)
                    checkpoint_path = personal_dir / (subject + "_" + method + ".pt")
                    torch.save(changed, checkpoint_path)
                    trace.update(
                        method=method,
                        base_checkpoint_sha256=base_sha,
                        checkpoint_kind="trainable tensors only; overlay on recorded base",
                        personal_state_sha256=sha256(checkpoint_path),
                    )
                    traces.append(trace)
                    del personal
                for j, index in enumerate(indices):
                    row = {
                        "subject_id": subject,
                        "window_id": int(a["window_id"][index]),
                        "sbp": float(a["bp"][index, 0]),
                        "dbp": float(a["bp"][index, 1]),
                        "ref_sbp": float(a["bp"][reference, 0]),
                        "ref_dbp": float(a["bp"][reference, 1]),
                    }
                    for method in METHODS:
                        row[method + "_sbp"], row[method + "_dbp"] = map(
                            float, predictions[method][j]
                        )
                    writer.writerow(row)
                    count += 1
                write_json(output / "personalization_history.json", traces)
                update_status(test_subjects_completed=number)
                print(
                    json.dumps(
                        {
                            "stage": "test_personalization",
                            "fold": args.fold,
                            "seed": args.seed,
                            "subjects_completed": number,
                        }
                    ),
                    flush=True,
                )
        expected_count = len(rows_for(split["test"], store, "evaluation"))
        if count != expected_count:
            raise AssertionError("Prediction coverage mismatch")
        write_json(output / "input_npz_hashes.json", store.hashes)
        update_status(
            status="complete",
            test_predictions_generated=True,
            prediction_rows=count,
            predictions_sha256=sha256(output / "model_predictions.csv"),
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
