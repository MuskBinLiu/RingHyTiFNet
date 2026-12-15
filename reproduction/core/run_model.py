"""Isolated, explicitly exploratory RingBP dynamic full-model pilot.

Pooled fitting uses train subjects only. Validation subjects select the pooled
checkpoint by mean per-subject MAE; test subjects are loaded only after selection.
Personalization has a fixed update budget and never consults evaluation labels.
This is a new candidate-architecture experiment, not a historical-run reproduction.
"""

from pathlib import Path
import argparse
import copy
import csv
import json
import random
import time
import numpy as np
import torch
from torch import nn
from checkpoint import load_strict, sha256
from model import build_model, FULL_CONFIG


class Subjects:
    def __init__(self, root, records, window_duration):
        self.root = root.resolve(strict=True)
        self.window_duration = float(window_duration)
        if not np.isfinite(self.window_duration) or self.window_duration <= 0:
            raise ValueError("Invalid protocol window duration")
        self.records = {r["id"]: r for r in records}
        if len(self.records) != len(records):
            raise ValueError("Duplicate subject manifest entry")
        self.cache = {}
        self.hashes = {}

    def get(self, subject):
        if subject in self.cache:
            return self.cache[subject]
        record = self.records[subject]
        path = (self.root / record["npz"]).resolve(strict=True)
        if self.root not in path.parents:
            raise ValueError("NPZ escapes data root")
        digest = sha256(path)
        if record.get("npz_sha256") is not None and digest != record["npz_sha256"]:
            raise ValueError("NPZ hash mismatch")
        with np.load(path, allow_pickle=False) as archive:
            a = {
                k: archive[k].copy()
                for k in ["ppg", "bp", "hr", "di", "grade", "window_id", "timestamp"]
            }
        n = len(a["ppg"])
        if a["ppg"].shape != (n, 1000) or a["bp"].shape != (n, 2) or a["di"].shape != (n, 6):
            raise ValueError("Unexpected model input dimensions")
        for k, v in a.items():
            if len(v) != n or not np.isfinite(v).all():
                raise ValueError("Nonfinite or mismatched input " + k)
        if len(set(map(int, a["window_id"]))) != n:
            raise ValueError("Duplicate window key")
        if not (np.diff(a["timestamp"]) > 0).all():
            raise ValueError("Window times are not strictly increasing")
        cal = np.asarray(record["calibration_indices"], dtype=np.int64)
        ev = np.asarray(record["evaluation_indices"], dtype=np.int64)
        ref = int(record["reference_index"])
        if not len(cal) or not len(ev) or ref not in cal:
            raise ValueError("Invalid calibration/evaluation budget")
        if len(set(cal)) != len(cal) or len(set(ev)) != len(ev) or set(cal) & set(ev):
            raise ValueError("Repeated or intersecting roles")
        if min(cal.min(), ev.min()) < 0 or max(cal.max(), ev.max()) >= n:
            raise ValueError("Role index out of bounds")
        if a["timestamp"][cal].max() + self.window_duration > a["timestamp"][ev].min():
            raise ValueError("Calibration and evaluation time intervals overlap")
        if ref != int(cal[np.argmin(a["timestamp"][cal])]):
            raise ValueError("Reference is not the earliest calibration window")
        self.cache[subject] = a
        self.hashes[subject] = digest
        return a


def rows_for(subjects, store, role):
    return [(s, int(i)) for s in subjects for i in store.records[s][role + "_indices"]]


def batch(rows, store, device):
    values = {k: [] for k in ["ppg", "reference_ppg", "reference_bp", "hr", "grade", "di", "bp"]}
    for subject, index in rows:
        a = store.get(subject)
        ref = int(store.records[subject]["reference_index"])
        for target, source, j in [
            ("ppg", "ppg", index),
            ("reference_ppg", "ppg", ref),
            ("reference_bp", "bp", ref),
            ("hr", "hr", index),
            ("grade", "grade", ref),
            ("di", "di", index),
            ("bp", "bp", index),
        ]:
            values[target].append(a[source][j])
    return {
        k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
        for k, v in values.items()
    }


def forward(model, b):
    prediction = model(
        b["ppg"], b["reference_ppg"], b["reference_bp"], b["hr"], b["grade"], b["di"]
    )[0]
    if prediction.ndim != 2 or prediction.shape[1] != 2 or not torch.isfinite(prediction).all():
        raise ValueError("Invalid model prediction")
    return prediction


def predict(model, subject, indices, store, device, batch_size):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            rows = [(subject, int(i)) for i in indices[start : start + batch_size]]
            out.append(forward(model, batch(rows, store, device)).cpu().numpy())
    return np.concatenate(out, axis=0)


def validate(model, subjects, store, device, batch_size):
    per_subject = []
    for subject in subjects:
        indices = store.records[subject]["evaluation_indices"]
        prediction = predict(model, subject, indices, store, device, batch_size)
        per_subject.append(np.abs(prediction - store.get(subject)["bp"][indices]).mean(axis=0))
    mae = np.mean(per_subject, axis=0)
    return float(mae.mean()), list(map(float, mae))


def train_batches(rows, batch_size, rng):
    order = rng.permutation(len(rows))
    starts = list(range(0, len(rows), batch_size))
    if len(starts) > 1 and len(rows) - starts[-1] == 1:
        starts.pop()  # append singleton to preceding batch, retaining every row
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(rows)
        yield [rows[int(i)] for i in order[start:end]]


def personalize(pooled, subject, store, device, args):
    model = copy.deepcopy(pooled).to(device).eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("temporal_encoder.") or name.startswith("bp_fc."))
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.personal_lr, weight_decay=args.weight_decay)
    criterion = nn.HuberLoss(delta=5.0)
    calibration = store.records[subject]["calibration_indices"]
    b = batch([(subject, int(i)) for i in calibration], store, device)
    for _ in range(args.personal_updates):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(forward(model, b), b["bp"])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite personalization loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, args.gradient_clip, error_if_nonfinite=True)
        optimizer.step()
    return model, sum(p.numel() for p in parameters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", "--data-dir", dest="data_root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-key", choices=["model", "ema"], default="ema")
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--personal-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--personal-updates", type=int, default=20)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-only", action="store_true")
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 2 or args.personal_updates < 0:
        parser.error("Invalid experiment settings")
    args.manifest = args.manifest or args.data_root / "subjects_manifest.json"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    folds = [r for r in manifest["folds"] if r["fold"] == args.fold]
    if len(folds) != 1:
        raise ValueError("Fold absent or ambiguous")
    split = folds[0]
    role_sets = [set(split[k]) for k in ["train", "validation", "test"]]
    if any(not s for s in role_sets) or any(
        role_sets[a] & role_sets[b] for a, b in [(0, 1), (0, 2), (1, 2)]
    ):
        raise ValueError("Empty or overlapping subject roles")
    if any(len(split[k]) != len(set(split[k])) for k in ["train", "validation", "test"]):
        raise ValueError("Duplicate role subject")
    store = Subjects(
        args.data_root, manifest["subjects"], manifest["protocol"]["window_duration_raw_units"]
    )
    if set.union(*role_sets) != set(store.records):
        raise ValueError("Fold does not cover manifest subjects")
    output = args.output_dir.absolute()
    if (
        output.exists()
        or output == args.data_root.resolve()
        or args.data_root.resolve() in output.parents
    ):
        raise ValueError("Output must be a new directory outside input data root")
    output.mkdir(parents=True, exist_ok=False)
    status = {"status": "initializing", "test_predictions_generated": False}

    def write_status():
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    write_status()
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
        model = build_model()
        checkpoint_report = load_strict(
            model, args.checkpoint, args.checkpoint_key, args.checkpoint_sha256
        )
        (output / "checkpoint_load.json").write_text(
            json.dumps(checkpoint_report, indent=2) + "\n", encoding="utf-8"
        )
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update(
            {
                "architecture": FULL_CONFIG,
                "manifest_sha256": sha256(args.manifest),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "loss": "equal SBP/DBP Huber delta5, no EMA/MTL weighting in this pilot",
                "selection": "mean of subject-level mean SBP/DBP MAEs on validation subjects",
                "pooled_targets": "evaluation_indices of training subjects only",
                "personalization": "fixed updates; temporal/head exceptBN trainable; frequency/BN frozen; dropout disabled",
                "identity": "new candidate-architecture pilot, not historical paper run reproduction",
                "train_subject_count": len(split["train"]),
                "validation_subject_count": len(split["validation"]),
                "test_subject_count": len(split["test"]),
            }
        )
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        model = model.to(device)
        if args.verify_only:
            subject = split["train"][0]
            indices = store.records[subject]["evaluation_indices"][:2]
            result = predict(model, subject, indices, store, device, args.batch_size)
            status.update(
                status="verified_only",
                test_predictions_generated=False,
                strict_checkpoint_loaded=True,
                real_training_windows_checked=len(indices),
                forward_output_shape=list(result.shape),
                forward_finite=bool(np.isfinite(result).all()),
            )
            write_status()
            print(json.dumps({"status": status.get("status", "finished")}), flush=True)
            return
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        criterion = nn.HuberLoss(delta=5.0)
        train_rows = rows_for(split["train"], store, "evaluation")
        if len(train_rows) < 2:
            raise ValueError("Insufficient training windows")
        rng = np.random.default_rng(args.seed)
        best_score = float("inf")
        best_epoch = 0
        stale = 0
        history = []
        started = time.time()
        status.update(status="pooled_training", training_windows=len(train_rows))
        write_status()
        for epoch in range(1, args.epochs + 1):
            model.train()
            weighted_loss = 0.0
            total = 0
            for rows in train_batches(train_rows, args.batch_size, rng):
                b = batch(rows, store, device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(forward(model, b), b["bp"])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite pooled loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.gradient_clip, error_if_nonfinite=True
                )
                optimizer.step()
                weighted_loss += float(loss.detach()) * len(rows)
                total += len(rows)
            score, mae = validate(model, split["validation"], store, device, args.batch_size)
            entry = {
                "epoch": epoch,
                "training_huber": weighted_loss / total,
                "validation_subject_balanced_mae": score,
                "validation_sbp_dbp_mae": mae,
                "elapsed_seconds": time.time() - started,
            }
            history.append(entry)
            if score < best_score:
                best_score = score
                best_epoch = epoch
                stale = 0
                torch.save(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    output / "pooled_selected_state.pt",
                )
            else:
                stale += 1
            status.update(
                epoch=epoch,
                best_epoch=best_epoch,
                best_validation_mae=best_score,
                elapsed_seconds=time.time() - started,
            )
            write_status()
            (output / "training_history.json").write_text(
                json.dumps(history, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps({"stage": "pooled", **entry}), flush=True)
            if stale >= args.patience:
                break
        # Load only our tensor-only selected state; no test labels have been read.
        model.load_state_dict(
            torch.load(output / "pooled_selected_state.pt", map_location=device, weights_only=True),
            strict=True,
        )
        model.eval()
        status.update(status="test_personalization", test_predictions_generated=False)
        write_status()
        fields = [
            "subject_id",
            "window_id",
            "sbp",
            "dbp",
            "ref_sbp",
            "ref_dbp",
            "sbp_pred",
            "dbp_pred",
            "pooled_sbp",
            "pooled_dbp",
            "biascorrected_sbp",
            "biascorrected_dbp",
        ]
        updated_parameters = None
        count = 0
        with (output / "model_predictions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for number, subject in enumerate(split["test"], start=1):
                record = store.records[subject]
                a = store.get(subject)
                indices = record["evaluation_indices"]
                reference = int(record["reference_index"])
                raw = predict(model, subject, indices, store, device, args.batch_size)
                at_ref = predict(model, subject, [reference], store, device, args.batch_size)[0]
                corrected = raw + a["bp"][reference] - at_ref
                personal, n_parameters = personalize(model, subject, store, device, args)
                personalized = predict(personal, subject, indices, store, device, args.batch_size)
                updated_parameters = n_parameters
                for j, index in enumerate(indices):
                    row = {"subject_id": subject, "window_id": int(a["window_id"][index])}
                    for names, values in [
                        (["sbp", "dbp"], a["bp"][index]),
                        (["ref_sbp", "ref_dbp"], a["bp"][reference]),
                        (["sbp_pred", "dbp_pred"], personalized[j]),
                        (["pooled_sbp", "pooled_dbp"], raw[j]),
                        (["biascorrected_sbp", "biascorrected_dbp"], corrected[j]),
                    ]:
                        row.update(zip(names, map(float, values)))
                    writer.writerow(row)
                    count += 1
                del personal
                status.update(test_subjects_completed=number, elapsed_seconds=time.time() - started)
                write_status()
                print(
                    json.dumps({"stage": "test_personalization", "subjects_completed": number}),
                    flush=True,
                )
        (output / "input_npz_hashes.json").write_text(
            json.dumps(store.hashes, indent=2) + "\n", encoding="utf-8"
        )
        status.update(
            status="complete",
            test_predictions_generated=True,
            prediction_rows=count,
            updated_personal_parameters=updated_parameters,
            predictions_sha256=sha256(output / "model_predictions.csv"),
            selected_state_sha256=sha256(output / "pooled_selected_state.pt"),
            elapsed_seconds=time.time() - started,
        )
        write_status()
        print(json.dumps({"status": status.get("status", "finished")}), flush=True)
    except Exception as exc:
        status.update(status="failed", error_type=type(exc).__name__)
        write_status()
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Study command stopped ({type(exc).__name__}). Check the protected paths and protocol inputs."
        ) from None
