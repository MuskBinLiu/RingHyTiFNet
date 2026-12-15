"""Run exactly one independent source fit from the frozen VitalDB grid."""

import argparse
import contextlib
import csv
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from types import SimpleNamespace
from hashlib import sha256
from prepare import (
    REFERENCE,
    ROLES,
    atomic_json,
    digest,
    member,
    run_cli,
    source_args,
    verify_cache,
)
from isolation import external, require_safe_runtime

ARCHS = {
    "T": (0, 0, 0, 0),
    "T_freq": (0, 1, 0, 0),
    "T_diff": (1, 0, 0, 0),
    "T_diff_freq": (1, 1, 0, 0),
    "T_diff_extra": (1, 0, 1, 0),
    "T_diff_extra_head": (1, 0, 1, 1),
    "T_diff_freq_extra": (1, 1, 1, 0),
    "T_diff_freq_extra_head": (1, 1, 1, 1),
}
SEEDS = tuple(range(20261126, 20261131))


def weights_hash(state):
    h = sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CachedRole:
    def __init__(self, folder, role, meta):
        import numpy as np

        require_safe_runtime()
        if role not in ROLES:
            raise ValueError("Unknown split role")
        self.ppg = np.memmap(
            member(folder, role + "_ppg.f32"),
            dtype="<f4",
            mode="r",
            shape=(meta["windows_including_calibration"], 1000),
        )
        self.values = np.load(
            member(folder, role + "_values.npy"), mmap_mode="r", allow_pickle=False
        )
        self.keys = np.load(member(folder, role + "_ids.npy"), mmap_mode="r", allow_pickle=False)
        self.pairs = np.load(member(folder, role + "_pairs.npy"), mmap_mode="r", allow_pickle=False)
        assert len(self.pairs) == meta["pairs"]

    def tensors(self, indices, device):
        import torch

        target, ref = self.pairs[indices].T
        tv = self.values[target]
        rv = self.values[ref]
        # Reference BP and reference grade for every role; target HR and clinical demographics.
        fields = [
            self.ppg[target],
            self.ppg[ref],
            rv[:, :2],
            tv[:, 2],
            rv[:, 3],
            tv[:, 4:],
            tv[:, :2],
        ]
        return [
            torch.as_tensor(t.copy(order="C") if not t.flags.c_contiguous else t).to(device)
            for t in fields
        ]


def evaluate(model, role, bs, device, path=None):
    import numpy as np, torch

    require_safe_runtime()
    if path is not None:
        path = external(path)
    model.eval()
    errors = []
    n = len(role.pairs)
    with (
        torch.inference_mode(),
        path.open("x", newline="") if path else contextlib.nullcontext() as stream,
    ):
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(
                ["subject_id", "window_id", "cal_window_id", "sbp", "dbp", "sbp_pred", "dbp_pred"]
            )
        for i in range(0, n, bs):
            sel = slice(i, i + bs)
            *features, y = role.tensors(sel, device)
            # Match the original full-precision source evaluation. Training alone uses AMP.
            assert not torch.is_autocast_enabled() and all(
                x.dtype == torch.float32 for x in features
            )
            pred = model(*features)[0]
            if pred.dtype != torch.float32:
                raise TypeError("Evaluation prediction must be float32")
            pred = pred.cpu().numpy()
            truth = y.cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError("Nonfinite evaluation predictions")
            errors.append(pred.astype("float64") - truth)
            if writer:
                tg, rf = role.pairs[sel].T
                for (cid, wid), rid, (s, d), (ps, pd) in zip(
                    role.keys[tg], role.keys[rf, 1], truth, pred
                ):
                    writer.writerow((cid, wid, rid, float(s), float(d), float(ps), float(pd)))
    e = np.concatenate(errors)
    ae = np.abs(e)
    return dict(
        n=len(e),
        MAE=ae.mean(0).tolist(),
        ME=e.mean(0).tolist(),
        SDE=e.std(0, ddof=1).tolist(),
        RMSE=np.sqrt(np.mean(e**2, axis=0)).tolist(),
        CPE_percent={str(t): (100 * (ae <= t).mean(0)).tolist() for t in (5, 10, 15)},
    )


def run(cache, arch, seed, smoke, out, *, control=None):
    require_safe_runtime()
    cache, out = external(cache), external(out)
    if cache == out or cache in out.parents or any(out.iterdir()):
        raise ValueError("Use a new empty fit directory separate from its prepared inputs")
    import numpy as np
    import pandas
    import torch
    import timm
    from timm.utils import ModelEmaV3

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
    from model import Model
    from loss import SourceLoss

    meta, matches, input_fingerprint = verify_cache(cache, allow_synthetic=smoke)
    if bool(meta["synthetic"]) != smoke:
        raise ValueError("Keep the CPU synthetic check separate from the study fits")
    roles = ("train", "val") if control else ("train", "val", "test")
    datasets = {k: CachedRole(cache, k, meta["roles"][k]) for k in roles}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    device = torch.device("cpu" if smoke else "cuda:0")
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError("The study protocol requires a CUDA device for FP16 AMP")
    if control:
        if arch != control.name or seed != control.seed or arch in ARCHS:
            raise ValueError("Unexpected source control or seed")
        control.backend("training")
    di, fr, extra, head = control.switches if control else ARCHS[arch]
    model = (
        control.build()
        if control
        else Model(
            SimpleNamespace(
                temporal_encoder="CNN_FC",
                use_diff=di,
                use_freq=fr,
                use_di=extra,
                use_hr=extra,
                use_bp_level=extra,
                use_subnet=head,
                freq_dim=512,
                freq_layers=2,
            )
        )
    ).to(device)
    initial = weights_hash(model.state_dict())
    criterion = SourceLoss().to(device)
    opt = torch.optim.AdamW(
        [{"params": model.parameters()}, {"params": criterion.parameters()}],
        lr=1e-4,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=10, T_mult=2, eta_min=1e-6
    )
    ema = ModelEmaV3(model, decay=0.999, device=device, use_warmup=True, min_decay=0.99)
    scaler = torch.amp.GradScaler("cuda", enabled=not smoke)
    batch_size = 4 if smoke else 256
    epochs = 2 if smoke else 100
    config = dict(
        architecture=arch,
        architecture_switches=dict(diff=di, freq=fr, extra=extra, head=head),
        training_seed=seed,
        reference_seed=42,
        initial_state_sha256=initial,
        smoke=smoke,
        split_sha256=meta["split_sha256"],
        cache_manifest_sha256=digest(cache / "manifest.json"),
        runner_sha256=digest(Path(__file__)),
        data_code_sha256=digest(Path(__file__).with_name("prepare.py")),
        loss_code_sha256=digest(Path(__file__).with_name("loss.py")),
        selection="lowest complete validation SBP MAE of EMA; strict improvement, patience 3 epochs",
        train_loss="Fitted three-log-variance Huber(delta=5), SBP/DBP/PP; constraint disabled",
        weight_decay=1e-4,
        lr=1e-4,
        optimizer="AdamW",
        batch_size=batch_size,
        epochs=epochs,
        scheduler="CosineAnnealingWarmRestarts(T_0=10,T_mult=2,eta_min=1e-6) per epoch",
        ema="timm ModelEmaV3(decay=0.999,use_warmup=True,min_decay=0.99); update(model), as archived",
        clip="model gradient norm 5 before optimizer step after AMP unscale",
        cuda=torch.version.cuda,
        torch=torch.__version__,
        timm=timm.__version__,
        numpy=np.__version__,
        pandas=pandas.__version__,
        python=platform.python_version(),
        gpu=None if smoke else torch.cuda.get_device_name(device),
        bp_grade="calibration record in training, validation and test",
        training_sample_order="torch.randperm with independently seeded CPU generator; last incomplete training batch omitted",
        cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        deterministic=True,
        evaluation_precision="FP32, autocast disabled for every validation pass, validation replay and final test; TF32 disabled",
        training_precision="CPU FP32 smoke"
        if smoke
        else "FP16 AMP and GradScaler, FP32 model parameters",
        validation="all eligible windows, stable order",
        test="one selected EMA checkpoint, all 193142 fixed windows in full mode",
    )
    if control:
        config.update(control.configuration())
    atomic_json(out / "config.json", config)
    rand = torch.Generator().manual_seed(seed)
    best = float("inf")
    best_epoch = 0
    failures = 0
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        if control:
            control.backend("training")
        model.train()
        perm = torch.randperm(len(datasets["train"].pairs), generator=rand).numpy()
        total = 0.0
        n_batches = len(perm) // batch_size
        lr = opt.param_groups[0]["lr"]
        updates = 0
        for batch in range(n_batches):
            ids = perm[batch * batch_size : (batch + 1) * batch_size]
            *features, y = datasets["train"].tensors(ids, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not smoke):
                pred = model(*features)[0]
                loss = criterion(pred.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                ema.update(model)
                updates += 1
            total += loss.detach().item()
            if batch == 0 or (batch + 1) % 200 == 0:
                atomic_json(
                    out / "status.json",
                    dict(
                        status="running",
                        phase="training",
                        epoch=epoch,
                        batch=batch + 1,
                        total_batches=n_batches,
                        elapsed_s=round(time.monotonic() - start, 1),
                    ),
                )
        if not n_batches or not updates:
            raise RuntimeError("No optimizer updates in epoch")
        sched.step()
        if control:
            control.backend("epoch_validation")
        val = evaluate(ema.module, datasets["val"], batch_size, device)
        score = val["MAE"][0]
        if score < best:
            best = score
            best_epoch = epoch
            failures = 0
            record = {
                "ema": ema.module.state_dict(),
                "epoch": epoch,
                "validation_sbp_mae": score,
                "criterion": criterion.state_dict(),
                "state_sha256": weights_hash(ema.module.state_dict()),
            }
            torch.save(record, out / "best.pending")
            os.replace(out / "best.pending", out / "best_ema.pt")
        else:
            failures += 1
        stats = dict(
            epoch=epoch,
            training_loss=total / n_batches,
            updates_applied=updates,
            lr=lr,
            val=val,
            best_epoch=best_epoch,
            elapsed_s=round(time.monotonic() - start, 1),
            peak_cuda_mib=(0 if smoke else torch.cuda.max_memory_allocated() / 2**20),
        )
        with (out / "training.jsonl").open("a") as h:
            h.write(json.dumps(stats, allow_nan=False) + "\n")
        print(
            json.dumps(
                dict(epoch=epoch, updates=updates, best_epoch=best_epoch, validation_sbp_mae=score)
            ),
            flush=True,
        )
        if failures >= 3:
            break
    if control:
        choice = control.selection(out, len(datasets["val"].pairs), epochs)
        atomic_json(out / "selection.json", choice)
        control.backend("replay")
    selected = torch.load(out / "best_ema.pt", map_location=device, weights_only=True)
    model.load_state_dict(selected["ema"], strict=True)
    assert (
        weights_hash(model.state_dict()) == selected["state_sha256"]
        and selected["epoch"] == best_epoch
    )
    check = evaluate(model, datasets["val"], batch_size, device)
    if control:
        if choice["selected_epoch"] != best_epoch or selected["validation_sbp_mae"] != best:
            raise RuntimeError("Selected EMA disagrees with validation history")
        replay = control.compare_validation(choice, check)
        atomic_json(out / "replay.json", replay)
        if not replay["replay_passed"]:
            raise RuntimeError("Control EMA verification failed before test")
        control.backend("test")
        datasets["test"] = CachedRole(cache, "test", meta["roles"]["test"])
    elif abs(check["MAE"][0] - best) > 1e-7:
        raise RuntimeError("Reloaded EMA validation mismatch")
    result = evaluate(model, datasets["test"], batch_size, device, out / "predictions.pending")
    os.replace(out / "predictions.pending", out / "predictions.csv")
    if not smoke:
        assert result["n"] == 193142
    result.update(
        best_epoch=best_epoch,
        epochs_run=epoch,
        best_validation_sbp_mae=best,
        checkpoint_sha256=digest(out / "best_ema.pt"),
        metrics_error_direction="prediction minus reference",
        metric_order=["SBP", "DBP"],
        predictions_sha256=digest(out / "predictions.csv"),
        elapsed_s=round(time.monotonic() - start, 1),
        peak_cuda_mib=round((0 if smoke else torch.cuda.max_memory_allocated() / 2**20), 1),
    )
    result["selected_state_sha256"] = selected["state_sha256"]
    is_first_full = arch == "T_diff_freq_extra_head" and seed == 20261126
    # Independently repeat the construction with the same seed on this host.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    reconstructed = control.build() if control else Model(SimpleNamespace(**vars(model.args)))
    replayed_initial = weights_hash(reconstructed.state_dict())
    if replayed_initial != initial:
        raise RuntimeError("Reconstruction of the initial state failed")
    report = {
        "schema_version": 1,
        "protocol": "vitaldb_source_grid_v1",
        "config_sha256": digest(out / "config.json"),
        "initial_state_reconstructed": True,
        "initial_state_matches_paper": (
            initial == REFERENCE["first_full_source"]["initial_state_sha256"]
        )
        if is_first_full
        else None,
        "run_type": "cpu_smoke" if smoke else "independent_refit",
        "architecture": arch,
        "training_seed": seed,
        "reference_seed": 42,
        "checkpoint_key": "ema",
        "checkpoint_sha256": result["checkpoint_sha256"],
        "ema_tensor_sha256": selected["state_sha256"],
        "initial_state_sha256": initial,
        "split_sha256": meta["split_sha256"],
        "prepared_data_match": matches and not smoke,
        "data_fingerprint": input_fingerprint,
        "selection": "lowest_validation_sbp_mae",
        "selected_epoch": best_epoch,
        "best_validation_sbp_mae": best,
        "role_pairs": {k: len(ds.pairs) for k, ds in datasets.items()},
    }
    if control:
        report.update(
            protocol="vitaldb_control_v1",
            replay_passed=replay["replay_passed"],
            selection_sha256=digest(out / "selection.json"),
            replay_sha256=digest(out / "replay.json"),
            history_sha256=digest(out / "training.jsonl"),
            backend=config["backend"],
        )
    atomic_json(out / "metrics.json", result)
    if control:
        report["metrics_sha256"] = digest(out / "metrics.json")
    atomic_json(out / "source_report.json", report)
    atomic_json(
        out / "status.json",
        {"status": "complete", "run_type": report["run_type"], "best_epoch": best_epoch},
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="New destination for this fit")
    p.add_argument("--architecture", choices=ARCHS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = source_args(p)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if args.prepared in args.output.parents:
        raise ValueError("Keep the output outside the prepared input directory")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        run(args.prepared, args.architecture, args.seed, False, args.output)
    except BaseException as exc:
        atomic_json(
            args.output / "status.json", {"status": "failed", "error_type": type(exc).__name__}
        )
        raise


if __name__ == "__main__":
    run_cli(main)
