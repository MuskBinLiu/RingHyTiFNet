"""Retrain the source-initialized regression head with all waveform features gated off.

Both waveform encoders are bypassed during every prediction and optimization.
Target HR, reference BP/grade and demographic scalars remain. The source head
retains its waveform-pretraining history; this is not a scalar-only source model
or a new scalar MLP. The archived head appends scalars at its linear output,
so this ablation is scalar-linear prediction plus a learnable constant pathway.
"""

from pathlib import Path
import argparse
import copy
import csv
import json
import random
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent

import numpy as np
import torch
import run_stages as full
from model import Model, FULL_CONFIG
from checkpoint import load_strict, sha256

EXPECTED_CHECKPOINT = full.EXPECTED_CHECKPOINT
EXPECTED_MANIFEST = full.EXPECTED_MANIFEST
METHODS = full.METHODS
POLICY = dict(
    full.POLICY,
    id="RingBP_dynamic_waveform_fusion_ablation_v1_20261127",
    waveform_control="fusion_zero_gate",
    pooled_mode="eval; regression/differential head trainable only; encoders bypassed and frozen",
    personal_mode="eval; regression/differential head trainable except normalization affine; encoders bypassed and frozen",
    interpretation="Exploratory waveform-feature ablation after completed full-model results; fixed source head initialization",
    no_waveform_not_no_ppg_information="Target PPG heart rate retained; source-head pretraining used waveforms",
    scalar_path="Scalars join final linear head; gated waveform path supplies a learnable constant, not a scalar MLP",
)


class NoWaveformModel(Model):
    """Preserve state-dictionary names while bypassing all waveform encoders."""

    def __init__(self):
        super().__init__(SimpleNamespace(**FULL_CONFIG))
        configure_pooled(self)

    def forward(self, target_ppg, reference_ppg, y_cbBP, hr, bp_level, di_feat):
        # Batch/device/dtype derive from retained scalars. Neither PPG argument
        # is accessed, reshaped, encoded or checked to construct predictions.
        n = y_cbBP.shape[0]
        if (
            y_cbBP.shape != (n, 2)
            or hr.shape != (n,)
            or bp_level.shape != (n,)
            or di_feat.shape != (n, 6)
        ):
            raise ValueError("Unexpected retained-scalar dimensions")
        temporal = y_cbBP.new_zeros((n, 64))
        frequency = y_cbBP.new_zeros((n, FULL_CONFIG["freq_dim"]))
        prediction = self.bp_fc(
            temporal, temporal, y_cbBP, hr[:, None], bp_level[:, None], di_feat, frequency
        )
        return prediction, temporal, temporal


def configure_pooled(model):
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("bp_fc."))
    return model


def configure_personal(model):
    configure_pooled(model)
    for module in model.modules():
        if isinstance(module, full.NORMALIZATIONS):
            module.eval()
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad_(False)
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not names or any(not name.startswith("bp_fc.") for name in names):
        raise ValueError("Unexpected no-waveform parameter mask")
    return names


def feature_batch(rows, store, device):
    fields = {k: [] for k in ("reference_bp", "hr", "grade", "di")}
    for subject, index in rows:
        a = store.get(subject)
        reference = int(store.records[subject]["reference_index"])
        for target, source, where in (
            ("reference_bp", "bp", reference),
            ("hr", "hr", index),
            ("grade", "grade", reference),
            ("di", "di", index),
        ):
            fields[target].append(a[source][where])
    # Subjects validates the read-only shared NPZ files; the feature pathway
    # never requests a waveform. None is passed through the compatible API.
    features = {
        k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
        for k, v in fields.items()
    }
    features.update(ppg=None, reference_ppg=None)
    return features


def calibration_batch(rows, store, device):
    for subject, index in rows:
        if index not in store.records[subject]["calibration_indices"]:
            raise ValueError("Optimization target outside initialization segment")
    labels = torch.as_tensor(
        np.asarray([store.get(s)["bp"][i] for s, i in rows]), dtype=torch.float32, device=device
    )
    return feature_batch(rows, store, device), labels


def predict(model, subject, indices, store, device, batch_size=128):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            rows = [(subject, int(i)) for i in indices[start : start + batch_size]]
            outputs.append(full.forward(model, feature_batch(rows, store, device)).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def validation_score(model, people, store, device):
    values = []
    for subject in people:
        indices = store.records[subject]["evaluation_indices"]
        prediction = predict(model, subject, indices, store, device, POLICY["inference_batch_size"])
        values.append(np.abs(prediction - store.get(subject)["bp"][indices]).mean(axis=0))
    mae = np.mean(values, axis=0)
    return float(mae.mean()), list(map(float, mae))


def personalized(base, subject, store, device, policy=POLICY):
    model = copy.deepcopy(base).to(device)
    names = configure_personal(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"], weight_decay=policy["weight_decay"])
    rows = [(subject, int(i)) for i in store.records[subject]["calibration_indices"]]
    features, labels = calibration_batch(rows, store, device)
    best = float("inf")
    best_epoch = 0
    stale = 0
    state = None
    history = []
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
    if state is None:
        raise ValueError("No personal state selected")
    full.restore_trainable(model, state)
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


def train_pooled(source, split, store, device, output, seed, update_status, policy=POLICY):
    model = configure_pooled(copy.deepcopy(source).to(device))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"], weight_decay=policy["weight_decay"])
    rows = full.rows_for(split["train"], store, "calibration")
    if not rows:
        raise ValueError("No calibration training rows")
    rng = np.random.default_rng(seed)
    best = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, policy["pooled_max_epochs"] + 1):
        model.eval()
        total = 0.0
        total_huber = 0.0
        count = 0
        for selected in full.train_batches(rows, policy["pooled_batch_size"], rng):
            features, labels = calibration_batch(selected, store, device)
            optimizer.zero_grad(set_to_none=True)
            loss, huber = full.objective(model, features, labels, policy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, policy["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) * len(selected)
            total_huber += float(huber.detach()) * len(selected)
            count += len(selected)
        score, mae = validation_score(model, split["validation"], store, device)
        history.append(
            {
                "epoch": epoch,
                "training_objective": total / count,
                "training_huber": total_huber / count,
                "validation_subject_balanced_mae": score,
                "validation_sbp_dbp_mae": mae,
            }
        )
        if score < best:
            best = score
            best_epoch = epoch
            stale = 0
            torch.save(full.cpu_state(model), output / "pooled_selected_state.pt")
        else:
            stale += 1
        full.write_json(output / "pooled_training_history.json", history)
        update_status(
            status="pooled_training", epoch=epoch, best_epoch=best_epoch, best_validation_mae=best
        )
        if epoch == 1 or epoch % 10 == 0 or stale >= policy["patience"]:
            print(json.dumps({"stage": "pooled_no_waveform", **history[-1]}), flush=True)
        if stale >= policy["patience"]:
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
        "waveform_control": "fusion_zero_gate",
    }
    full.write_json(output / "pooled_selection.json", selection)
    full.assert_personal_frozen(source, model)
    return model.eval(), selection


def verify_training_subject(source, subject, store, device):
    record = store.records[subject]
    a = store.get(subject)
    indices = record["evaluation_indices"][:2]
    source_hash = full.state_digest(source)
    policy = dict(POLICY, personal_max_epochs=3)
    first, one = personalized(source, subject, store, device, policy)
    before = predict(first, subject, indices, store, device)
    frozen = full.assert_personal_frozen(source, first)
    ppg = a["ppg"].copy()
    bp = a["bp"].copy()
    grade = a["grade"].copy()
    try:
        # Includes all reference/calibration/target waveforms, not just future PPG.
        a["ppg"][:] = np.random.default_rng(63).normal(0, 5000, size=a["ppg"].shape)
        a["bp"][record["evaluation_indices"]] += np.float32(1000)
        a["grade"][record["evaluation_indices"]] += np.float32(100)
        second, two = personalized(source, subject, store, device, policy)
        after = predict(second, subject, indices, store, device)
        if (
            not np.array_equal(before, after)
            or full.state_digest(first) != full.state_digest(second)
            or one != two
        ):
            raise AssertionError(
                "Waveform/future-label mutation affected no-waveform training or predictions"
            )
    finally:
        a["ppg"][:] = ppg
        a["bp"][:] = bp
        a["grade"][:] = grade
    if full.state_digest(source) != source_hash:
        raise AssertionError("Source mutated")
    return {
        "status": "passed",
        "training_subject": subject,
        "test_subject_data_opened": False,
        "waveform_and_future_label_mutation_changes_state_selection_or_predictions": False,
        "all_reference_and_target_waveforms_mutated": True,
        "frozen_tensors_checked": frozen,
        "updated_parameters": one["updated_parameters"],
        "base_model_unchanged": True,
        "verification_personal_updates_cap": 3,
    }


def load_protocol():
    path = HERE / "waveform_protocol.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    checks = {
        "id": POLICY["id"],
        "manifest_sha256": EXPECTED_MANIFEST,
        "source_checkpoint_sha256": EXPECTED_CHECKPOINT,
        "source_branch": "ema",
        "control": "fusion_zero_gate",
        "control_outputs": list(METHODS),
    }
    if any(frozen.get(key) != value for key, value in checks.items()):
        raise ValueError("Waveform protocol differs from runner")
    if frozen.get("folds") != list(range(5)) or frozen.get("seeds") != list(
        range(20261126, 20261131)
    ):
        raise ValueError("Waveform schedule differs from matched full-model schedule")
    return path, frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "checkpoint", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", default=EXPECTED_CHECKPOINT)
    parser.add_argument("--checkpoint-key", choices=["ema"], default="ema")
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
    path, protocol = load_protocol()
    if (
        args.fold not in protocol["folds"]
        or args.seed not in protocol["seeds"]
        or args.checkpoint_sha256 != EXPECTED_CHECKPOINT
    ):
        parser.error("Fold, seed or checkpoint not in fixed comparison")
    root = args.data_dir.resolve(strict=True)
    manifest_path = root / "subjects_manifest.json"
    if sha256(manifest_path) != EXPECTED_MANIFEST:
        raise ValueError("Different participant/window manifest")
    manifest, split, store = full.parse_manifest(root, manifest_path, args.fold)
    output = args.output_dir.resolve()
    if output.exists() or output == root or root in output.parents:
        raise ValueError("Output must be new and outside data")
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    status = {
        "status": "initializing",
        "fold": args.fold,
        "seed": args.seed,
        "test_predictions_generated": False,
    }

    def update_status(**values):
        status.update(values, elapsed_seconds=time.time() - start)
        full.write_json(output / "status.json", status)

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
            raise ValueError("Requested CUDA unavailable")
        source = NoWaveformModel()
        report = load_strict(source, args.checkpoint, args.checkpoint_key, args.checkpoint_sha256)
        full.write_json(output / "checkpoint_load.json", report)
        source = source.to(device).eval()
        config = dict(
            POLICY,
            fold=args.fold,
            seed=args.seed,
            architecture=FULL_CONFIG,
            manifest_sha256=sha256(manifest_path),
            checkpoint_sha256=report["checkpoint_sha256"],
            protocol_sha256=sha256(path),
            frozen_protocol=protocol,
            checkpoint_key=args.checkpoint_key,
            methods=list(METHODS),
            torch=torch.__version__,
            numpy=np.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            train_subject_count=len(split["train"]),
            validation_subject_count=len(split["validation"]),
            test_subject_count=len(split["test"]),
            training_windows=len(full.rows_for(split["train"], store, "calibration")),
            dataset_protocol=manifest["protocol"],
            verify_only=args.verify_only,
            bypassed_parameters_excluded_from_optimizer_and_l2=True,
        )
        codes = set(HERE.glob("*.py"))
        for module in (
            full,
            sys.modules["model"],
            sys.modules["checkpoint"],
            sys.modules["run_model"],
            sys.modules["complex_layers"],
        ):
            codes.add(Path(module.__file__))
        config["code_sha256"] = {p.name: sha256(p) for p in sorted(codes)}
        full.write_json(output / "config.json", config)
        if args.verify_only:
            verification = verify_training_subject(source, split["train"][0], store, device)
            full.write_json(output / "verification.json", verification)
            update_status(
                status="verified_only", verification_passed=True, test_subject_data_opened=False
            )
            print(json.dumps({"status": status.get("status", "finished")}), flush=True)
            return
        pooled, selection = train_pooled(
            source, split, store, device, output, args.seed, update_status
        )
        update_status(
            status="test_personalization", selected_state_sha256=selection["selected_state_sha256"]
        )
        personal_dir = output / "personal_states"
        personal_dir.mkdir()
        fields = ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"] + [
            m + "_" + bp for m in METHODS for bp in ("sbp", "dbp")
        ]
        traces = []
        count = 0
        with (output / "model_predictions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for number, subject in enumerate(split["test"], start=1):
                rec = store.records[subject]
                indices = rec["evaluation_indices"]
                ref = int(rec["reference_index"])
                predictions = {
                    "P": predict(source, subject, indices, store, device),
                    "PDA": predict(pooled, subject, indices, store, device),
                }
                a = store.get(subject)
                predictions["BC"] = (
                    predictions["PDA"]
                    + a["bp"][ref]
                    - predict(pooled, subject, [ref], store, device)[0]
                )
                for method, base, base_sha in [
                    ("PF", source, report["checkpoint_sha256"]),
                    ("PDAF", pooled, selection["selected_state_sha256"]),
                ]:
                    personal, trace = personalized(base, subject, store, device)
                    full.assert_personal_frozen(base, personal)
                    predictions[method] = predict(personal, subject, indices, store, device)
                    state_path = personal_dir / (subject + "_" + method + ".pt")
                    torch.save(full.snapshot_trainable(personal), state_path)
                    trace.update(
                        method=method,
                        base_checkpoint_sha256=base_sha,
                        checkpoint_kind="trainable head tensors only; overlay on recorded source or pooled base",
                        personal_state_sha256=sha256(state_path),
                    )
                    traces.append(trace)
                    del personal
                for j, index in enumerate(indices):
                    row = {
                        "subject_id": subject,
                        "window_id": int(a["window_id"][index]),
                        "sbp": float(a["bp"][index, 0]),
                        "dbp": float(a["bp"][index, 1]),
                        "ref_sbp": float(a["bp"][ref, 0]),
                        "ref_dbp": float(a["bp"][ref, 1]),
                    }
                    for method in METHODS:
                        row[method + "_sbp"], row[method + "_dbp"] = map(
                            float, predictions[method][j]
                        )
                    writer.writerow(row)
                    count += 1
                full.write_json(output / "personalization_history.json", traces)
                update_status(test_subjects_completed=number)
                print(
                    json.dumps(
                        {
                            "stage": "test_personalization_no_waveform",
                            "fold": args.fold,
                            "seed": args.seed,
                            "subjects_completed": number,
                        }
                    ),
                    flush=True,
                )
        if count != len(full.rows_for(split["test"], store, "evaluation")):
            raise ValueError("Prediction coverage mismatch")
        full.write_json(output / "input_npz_hashes.json", store.hashes)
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
