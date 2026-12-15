"""Isolated Static candidate-group training with fixed fold and calibration budgets.

Frozen Dynamic helpers supply architecture/optimizer primitives, not its temporal
loader or selection loops. Test participants stay locked until both DA selections.
"""

from pathlib import Path
import argparse
import copy
import csv
import json
import random
import sys
import time

HERE = Path(__file__).resolve().parent
import numpy as np
import torch
from torch import nn as nn
import run_stages as full
import run_no_waveform as nw
from checkpoint import load_strict, sha256
from model import build_model, FULL_CONFIG
from run_model import rows_for, train_batches

EXPECTED_MANIFEST = "5450fbddab187bebcc493862a3483cad4d56636904d62cb70d0e28ef65d897ce"
EXPECTED_CHECKPOINT = full.EXPECTED_CHECKPOINT
METHODS = ("P", "PF", "PDA", "PDAF", "BC", "NW_PDA", "NW_PDAF")
POLICY = {
    key: full.POLICY[key]
    for key in (
        "lr",
        "weight_decay",
        "huber_delta",
        "extra_l2",
        "gradient_clip",
        "pooled_batch_size",
        "inference_batch_size",
        "pooled_max_epochs",
        "personal_max_epochs",
        "patience",
    )
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


class StaticStore:
    """Safe NPZ loader; timestamps identify groups and are never treated as seconds."""

    def __init__(self, root, records, transform, allowed=None):
        self.root = Path(root).resolve(strict=True)
        require(transform in ("as_stored", "reverse_time"), "Unknown waveform transform")
        self.transform = transform
        self.records = {r["id"]: r for r in records}
        require(len(self.records) == len(records), "Duplicate participant")
        self.allowed = set(self.records) if allowed is None else set(allowed)
        self.cache = {}
        self.hashes = {}

    def get(self, subject):
        require(subject in self.allowed, "Participant data is locked for this phase")
        if subject in self.cache:
            return self.cache[subject]
        r = self.records[subject]
        path = (self.root / r["npz"]).resolve(strict=True)
        require(self.root in path.parents and path.suffix == ".npz", "NPZ outside input root")
        require(sha256(path) == r["npz_sha256"], "NPZ hash mismatch")
        with np.load(path, allow_pickle=False) as z:
            a = {
                k: z[k].copy()
                for k in [
                    "ppg",
                    "bp",
                    "hr",
                    "di",
                    "grade",
                    "window_id",
                    "timestamp",
                    "candidate_id",
                    "finger",
                    "position",
                ]
            }
        n = len(a["ppg"])
        require(
            a["ppg"].shape == (n, 1000) and a["bp"].shape == (n, 2) and a["di"].shape == (n, 6),
            "Input dimensions differ",
        )
        require(
            all(len(v) == n and v.dtype.kind != "O" for v in a.values()),
            "Invalid array lengths/types",
        )
        require(
            all(
                np.isfinite(a[k]).all()
                for k in ["ppg", "bp", "hr", "di", "grade", "window_id", "timestamp"]
            ),
            "Nonfinite input",
        )
        require(len(set(map(int, a["window_id"]))) == n, "Duplicate window key")
        cal = list(map(int, r["calibration_indices"]))
        ev = list(map(int, r["evaluation_indices"]))
        ref = int(r["reference_index"])
        require(1 <= len(cal) <= 5 and ev and ref in cal, "Invalid calibration or evaluation role")
        require(
            len(set(cal)) == len(cal)
            and len(set(ev)) == len(ev)
            and not set(cal) & set(ev)
            and set(cal) | set(ev) == set(range(n)),
            "Role overlap or incomplete NPZ coverage",
        )
        require(
            len(set(a["candidate_id"][cal])) == 1
            and set(a["candidate_id"][cal]).isdisjoint(a["candidate_id"][ev]),
            "Candidate group leaks across roles",
        )
        require(
            len(set(a["timestamp"][cal])) == 1 and np.all(a["timestamp"][ev] > a["timestamp"][ref]),
            "Candidate ordering differs",
        )
        require(
            ref == cal[int(np.argmin(a["window_id"][cal]))],
            "Reference differs from lowest selected window ID",
        )
        require(
            len(set(a["finger"][cal])) == 1 and np.all(a["bp"][cal] == a["bp"][ref]),
            "Calibration hand or BP pair differs",
        )
        require(
            np.allclose(
                a["di"][:, 3], a["di"][:, 2] / (a["di"][:, 1] / 100) ** 2, rtol=0, atol=1e-10
            ),
            "Corrected BMI not preserved",
        )
        if self.transform == "reverse_time":
            a["ppg"] = a["ppg"][:, ::-1].copy()
        self.cache[subject] = a
        self.hashes[subject] = r["npz_sha256"]
        return a


def parse_manifest(root, path, fold, transform):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = [s for s in manifest["folds"] if s["fold"] == fold]
    require(len(splits) == 1, "Missing or duplicate fold")
    split = splits[0]
    roles = [set(split[k]) for k in ("train", "validation", "test")]
    require(
        all(roles) and not any(roles[a] & roles[b] for a, b in [(0, 1), (0, 2), (1, 2)]),
        "Empty or overlapping participant roles",
    )
    require(
        all(len(split[k]) == len(set(split[k])) for k in ("train", "validation", "test")),
        "Duplicate role member",
    )
    store = StaticStore(root, manifest["subjects"], transform, roles[0] | roles[1])
    require(set.union(*roles) == set(store.records), "Incomplete role coverage")
    return manifest, split, store


def feature_batch(rows, store, device, no_waveform=False):
    fields = {k: [] for k in ("reference_bp", "hr", "grade", "di")}
    if not no_waveform:
        fields.update(ppg=[], reference_ppg=[])
    for subject, index in rows:
        a = store.get(subject)
        ref = int(store.records[subject]["reference_index"])
        for dest, source, where in [
            ("reference_bp", "bp", ref),
            ("hr", "hr", index),
            ("grade", "grade", ref),
            ("di", "di", index),
        ]:
            fields[dest].append(a[source][where])
        if not no_waveform:
            fields["ppg"].append(a["ppg"][index])
            fields["reference_ppg"].append(a["ppg"][ref])
    features = {
        k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
        for k, v in fields.items()
    }
    if no_waveform:
        features.update(ppg=None, reference_ppg=None)
    return features


def calibration_batch(rows, store, device, no_waveform=False):
    require(
        all(i in store.records[s]["calibration_indices"] for s, i in rows),
        "Optimization target outside calibration",
    )
    return feature_batch(rows, store, device, no_waveform), torch.as_tensor(
        np.asarray([store.get(s)["bp"][i] for s, i in rows]), dtype=torch.float32, device=device
    )


def predict(model, subject, indices, store, device, no_waveform=False, batch_size=128):
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            rows = [(subject, int(i)) for i in indices[start : start + batch_size]]
            values.append(
                full.forward(model, feature_batch(rows, store, device, no_waveform)).cpu().numpy()
            )
    return np.concatenate(values)


def validation_score(model, people, store, device, no_waveform=False, policy=POLICY):
    errors = []
    for subject in people:
        indices = store.records[subject]["evaluation_indices"]
        values = predict(
            model, subject, indices, store, device, no_waveform, policy["inference_batch_size"]
        )
        errors.append(np.abs(values - store.get(subject)["bp"][indices]).mean(axis=0))
    mean = np.mean(errors, axis=0)
    return float(mean.mean()), mean.tolist()


def personalized(base, subject, store, device, policy=POLICY, no_waveform=False):
    model = copy.deepcopy(base).to(device)
    names = nw.configure_personal(model) if no_waveform else full.configure_personal(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"], weight_decay=policy["weight_decay"])
    rows = [(subject, int(i)) for i in store.records[subject]["calibration_indices"]]
    features, labels = calibration_batch(rows, store, device, no_waveform)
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
        np.isclose(float(checked), best, rtol=1e-6, atol=1e-6),
        "Restored personal selection does not match score",
    )
    return model, {
        "subject_id": subject,
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "initial_calibration_objective": float(initial),
        "initial_calibration_huber": float(initial_huber),
        "best_calibration_objective": best,
        "best_calibration_huber": float(checked_huber),
        "calibration_windows": len(rows),
        "updated_parameters": sum(p.numel() for p in parameters),
        "trainable_parameter_names": names,
        "frozen_tensors_verified": frozen,
        "history": history,
    }


def train_pooled(
    source, split, store, device, output, seed, update_status, policy=POLICY, no_waveform=False
):
    output = Path(output)
    output.mkdir(parents=False, exist_ok=False)
    model = (nw.configure_pooled if no_waveform else full.configure_pooled)(
        copy.deepcopy(source).to(device)
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"], weight_decay=policy["weight_decay"])
    rows = rows_for(split["train"], store, "calibration")
    require(bool(rows), "No training calibration rows")
    rng = np.random.default_rng(seed)
    initial, initial_mae = validation_score(
        model, split["validation"], store, device, no_waveform, policy
    )
    best = initial
    best_epoch = 0
    stale = 0
    epoch = 0
    history = [
        {
            "epoch": 0,
            "training_objective": None,
            "training_huber": None,
            "validation_subject_balanced_mae": initial,
            "validation_sbp_dbp_mae": initial_mae,
        }
    ]
    torch.save(full.cpu_state(model), output / "pooled_selected_state.pt")
    for epoch in range(1, policy["pooled_max_epochs"] + 1):
        model.eval()
        total = 0.0
        total_huber = 0.0
        count = 0
        for chosen in train_batches(rows, policy["pooled_batch_size"], rng):
            features, labels = calibration_batch(chosen, store, device, no_waveform)
            optimizer.zero_grad(set_to_none=True)
            loss, huber = full.objective(model, features, labels, policy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, policy["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) * len(chosen)
            total_huber += float(huber.detach()) * len(chosen)
            count += len(chosen)
        score, mae = validation_score(
            model, split["validation"], store, device, no_waveform, policy
        )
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
        write_json(output / "pooled_training_history.json", history)
        update_status(
            status="NW_pooled_training" if no_waveform else "pooled_training",
            epoch=epoch,
            best_epoch=best_epoch,
        )
        if epoch == 1 or epoch % 10 == 0 or stale >= policy["patience"]:
            print(
                json.dumps(
                    {
                        "stage": "NW_DA" if no_waveform else "DA",
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                    }
                ),
                flush=True,
            )
        if stale >= policy["patience"]:
            break
    model.load_state_dict(
        torch.load(output / "pooled_selected_state.pt", map_location=device, weights_only=True),
        strict=True,
    )
    # All buffers remain fixed because every update uses eval mode.
    require(
        all(torch.equal(v, dict(model.named_buffers())[k]) for k, v in source.named_buffers()),
        "Pooled buffer changed",
    )
    selection = {
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "initial_validation_subject_balanced_mae": initial,
        "best_validation_subject_balanced_mae": best,
        "training_windows": len(rows),
        "training_participants": len(split["train"]),
        "trainable_parameter_names": [n for n, p in model.named_parameters() if p.requires_grad],
        "updated_parameters": sum(p.numel() for p in parameters),
        "selected_state_sha256": sha256(output / "pooled_selected_state.pt"),
        "test_labels_opened_before_selection": False,
        "epoch0_eligible": True,
    }
    write_json(output / "pooled_training_history.json", history)
    write_json(output / "pooled_selection.json", selection)
    return model.eval(), selection


def verify_training_subject(source, subject, store, device, policy=POLICY, no_waveform=False):
    before = full.state_digest(source)
    short = dict(policy, personal_max_epochs=3)
    record = store.records[subject]
    future = record["evaluation_indices"]
    indices = future[:2]
    first, info = personalized(source, subject, store, device, short, no_waveform)
    predictions = predict(first, subject, indices, store, device, no_waveform)
    a = store.get(subject)
    bp = a["bp"].copy()
    grade = a["grade"].copy()
    try:
        a["bp"][future] += 1000
        a["grade"][future] += 100
        second, other = personalized(source, subject, store, device, short, no_waveform)
        require(
            np.array_equal(
                predictions, predict(second, subject, indices, store, device, no_waveform)
            ),
            "Future labels changed predictions",
        )
        require(
            info == other and full.state_digest(first) == full.state_digest(second),
            "Future labels changed personal selection",
        )
    finally:
        a["bp"][:] = bp
        a["grade"][:] = grade
    require(full.state_digest(source) == before, "Personal update mutated base")
    return {
        "status": "passed",
        "training_subject": subject,
        "test_subject_data_opened": False,
        "future_bp_grade_mutation_changes_predictions_or_selection": False,
        "source_unchanged": True,
        "updated_parameters": info["updated_parameters"],
        "epoch0_recorded": info["history"][0]["epoch"] == 0,
    }


def frozen_contract(path):
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    require(
        contract["manifest_sha256"] == EXPECTED_MANIFEST
        and contract["source_checkpoint_sha256"] == EXPECTED_CHECKPOINT,
        "Unexpected source/data contract",
    )
    require(
        contract["source_checkpoint_branch"] == "ema" and contract["policy"] == POLICY,
        "Policy differs from reviewed constants",
    )
    require(contract["methods"] == list(METHODS), "Method list differs")
    require(
        contract["waveform_transform"] in ("as_stored", "reverse_time"),
        "Waveform transform not frozen",
    )
    require(
        contract["folds"] == list(range(5))
        and contract["training_seeds"] == list(range(20261126, 20261131)),
        "Unexpected run schedule",
    )
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data-dir", "checkpoint", "output-dir"]:
        parser.add_argument("--" + name, type=Path, required=True)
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
    contract_path = HERE / "static_training_protocol.json"
    contract = frozen_contract(contract_path)
    require(
        args.fold in contract["folds"] and args.seed in contract["training_seeds"],
        "Run outside fixed schedule",
    )
    args.data_dir = args.data_dir.resolve(strict=True)
    manifest_path = args.data_dir / "subjects_manifest.json"
    require(sha256(manifest_path) == EXPECTED_MANIFEST, "Manifest hash differs")
    manifest, split, store = parse_manifest(
        args.data_dir, manifest_path, args.fold, contract["waveform_transform"]
    )
    output = args.output_dir.resolve()
    require(
        not output.exists() and output != args.data_dir and args.data_dir not in output.parents,
        "Output must be new and outside inputs",
    )
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    status = {
        "status": "initializing",
        "fold": args.fold,
        "seed": args.seed,
        "test_predictions_generated": False,
    }

    def update_status(**kwargs):
        status.update(kwargs)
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
        source = build_model()
        report = load_strict(source, args.checkpoint, "ema", EXPECTED_CHECKPOINT)
        source = source.to(device).eval()
        source_digest = full.state_digest(source)
        no_wave = nw.NoWaveformModel()
        no_wave.load_state_dict(full.cpu_state(source), strict=True)
        no_wave = no_wave.to(device).eval()
        require(full.state_digest(no_wave) == source_digest, "NW head initialization differs")
        write_json(output / "checkpoint_load.json", report)
        modules = [
            sys.modules[n]
            for n in [
                "model",
                "complex_layers",
                "checkpoint",
                "run_model",
                "run_stages",
                "run_no_waveform",
            ]
        ]
        config = dict(
            POLICY,
            protocol_id=contract["protocol_id"],
            fold=args.fold,
            seed=args.seed,
            methods=list(METHODS),
            manifest_sha256=EXPECTED_MANIFEST,
            checkpoint_sha256=EXPECTED_CHECKPOINT,
            checkpoint_key="ema",
            contract_sha256=sha256(contract_path),
            protocol_sha256=sha256(contract_path),
            frozen_protocol=contract,
            architecture=FULL_CONFIG,
            dataset_protocol=manifest["protocol"],
            waveform_transform=store.transform,
            training_windows=len(rows_for(split["train"], store, "calibration")),
            pooled_targets="calibration_indices of train subjects only",
            train_subject_count=len(split["train"]),
            validation_subject_count=len(split["validation"]),
            test_subject_count=len(split["test"]),
            source_pretraining_repeated=False,
            verify_only=args.verify_only,
            torch=torch.__version__,
            numpy=np.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            code_sha256={Path(m.__file__).name: sha256(Path(m.__file__)) for m in modules},
        )
        config["code_sha256"][Path(__file__).name] = sha256(Path(__file__))
        write_json(output / "config.json", config)
        if args.verify_only:
            checks = {
                name: verify_training_subject(base, split["train"][0], store, device, POLICY, flag)
                for name, base, flag in [("full", source, False), ("NW", no_wave, True)]
            }
            require(
                not set(split["test"]) & set(store.cache), "Verification opened test participants"
            )
            write_json(output / "verification.json", checks)
            write_json(output / "input_npz_hashes.json", store.hashes)
            update_status(
                status="verified_only", verification_passed=True, test_subject_data_opened=False
            )
            print(json.dumps({"status": status.get("status", "finished")}), flush=True)
            return
        pooled, selection = train_pooled(
            source, split, store, device, output / "full_pooled", args.seed, update_status
        )
        nw_pooled, nw_selection = train_pooled(
            no_wave,
            split,
            store,
            device,
            output / "no_waveform_pooled",
            args.seed,
            update_status,
            no_waveform=True,
        )
        require(
            not set(split["test"]) & set(store.cache),
            "Test participant opened before both selections",
        )
        require(
            full.state_digest(source) == source_digest
            and full.state_digest(no_wave) == source_digest,
            "Pooled training mutated initializer",
        )
        store.allowed.update(split["test"])
        update_status(status="test_personalization", both_pooled_selections_complete=True)
        personal_dir = output / "personal_states"
        personal_dir.mkdir()
        traces = []
        count = 0
        fields = ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"] + [
            m + "_" + bp for m in METHODS for bp in ["sbp", "dbp"]
        ]
        with (output / "model_predictions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for number, subject in enumerate(split["test"], 1):
                record = store.records[subject]
                indices = record["evaluation_indices"]
                reference = int(record["reference_index"])
                predictions = {
                    m: predict(base, subject, indices, store, device, flag)
                    for m, base, flag in [
                        ("P", source, False),
                        ("PDA", pooled, False),
                        ("NW_PDA", nw_pooled, True),
                    ]
                }
                a = store.get(subject)
                at_reference = predict(pooled, subject, [reference], store, device)[0]
                predictions["BC"] = predictions["PDA"] + a["bp"][reference] - at_reference
                for method, base, base_sha, flag in [
                    ("PF", source, EXPECTED_CHECKPOINT, False),
                    ("PDAF", pooled, selection["selected_state_sha256"], False),
                    ("NW_PDAF", nw_pooled, nw_selection["selected_state_sha256"], True),
                ]:
                    personal, trace = personalized(base, subject, store, device, POLICY, flag)
                    predictions[method] = predict(personal, subject, indices, store, device, flag)
                    path = personal_dir / (subject + "_" + method + ".pt")
                    torch.save(full.snapshot_trainable(personal), path)
                    trace.update(
                        method=method,
                        base_checkpoint_sha256=base_sha,
                        personal_state_sha256=sha256(path),
                        checkpoint_kind="trainable tensors overlay on specified base",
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
                    for m in METHODS:
                        row[m + "_sbp"], row[m + "_dbp"] = map(float, predictions[m][j])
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
        require(
            count == len(rows_for(split["test"], store, "evaluation")),
            "Prediction coverage mismatch",
        )
        require(sha256(manifest_path) == EXPECTED_MANIFEST, "Manifest changed during execution")
        require(
            all(sha256(store.root / store.records[s]["npz"]) == h for s, h in store.hashes.items()),
            "Input NPZ changed during execution",
        )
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
