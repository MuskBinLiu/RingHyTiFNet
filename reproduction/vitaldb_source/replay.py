"""Re-evaluate a supplied source EMA on the verified prepared validation and test sets."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from prepare import REFERENCE, atomic_json, run_cli, source_args, verify_cache
from train import ARCHS, CachedRole, evaluate, weights_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--source-report", type=Path, help="source_report.json from an independent fit"
    )
    group.add_argument(
        "--paper-full", action="store_true", help="Verify the paper's first full source checkpoint"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = source_args(parser)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.prepared in args.output.parents:
        raise ValueError("Keep the output outside the prepared input directory")
    if args.output.exists():
        raise FileExistsError("Choose a new output JSON path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta, _, data_sha = verify_cache(args.prepared)
    if args.paper_full:
        ref = REFERENCE["first_full_source"]
        arch, key = "T_diff_freq_extra_head", "paper_full"
        expected_file, expected_state = ref["original_checkpoint_sha256"], ref["ema_tensor_sha256"]
        expected_epoch, expected_val = ref["selected_epoch"], ref["validation_sbp_mae"]
    else:
        ref = json.loads(args.source_report.read_text(encoding="utf-8"))
        if ref["protocol"] != "vitaldb_source_grid_v1" or ref["run_type"] != "independent_refit":
            raise ValueError("Supply a completed independent source fit")
        if ref["data_fingerprint"] != data_sha or not ref["prepared_data_match"]:
            raise ValueError("Source report has a different prepared dataset")
        arch, key = ref["architecture"], "independent_refit"
        expected_file, expected_state = ref["checkpoint_sha256"], ref["ema_tensor_sha256"]
        expected_epoch, expected_val = ref["selected_epoch"], ref["best_validation_sbp_mae"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
    from model import Model
    from checkpoint import load_strict

    diff, freq, extra, head = ARCHS[arch]
    model = Model(
        SimpleNamespace(
            temporal_encoder="CNN_FC",
            use_diff=diff,
            use_freq=freq,
            use_di=extra,
            use_hr=extra,
            use_bp_level=extra,
            use_subnet=head,
            freq_dim=512,
            freq_layers=2,
        )
    ).eval()
    loaded = load_strict(model, args.checkpoint, key="ema", expected_sha256=expected_file)
    if weights_hash(model.state_dict()) != expected_state:
        raise ValueError("EMA tensor signature differs from the recorded state")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["epoch"] != expected_epoch or saved["state_sha256"] != expected_state:
        raise ValueError("Checkpoint selection metadata differs from the recorded fit")
    del saved
    model.to(args.device)
    vm = evaluate(model, CachedRole(args.prepared, "val", meta["roles"]["val"]), 256, args.device)
    tm = evaluate(model, CachedRole(args.prepared, "test", meta["roles"]["test"]), 256, args.device)
    gap = abs(vm["MAE"][0] - expected_val)
    # Aggregation can differ slightly between FP32 hardware implementations.
    if gap > 1e-3:
        raise ValueError(f"Replayed validation SBP MAE differs by {gap:.6g} mmHg")
    if args.paper_full and any(abs(a - b) > 1e-3 for a, b in zip(tm["MAE"], ref["test_MAE"])):
        raise ValueError("Test MAEs differ from the archived first full source fit")
    atomic_json(
        args.output,
        {
            "run_type": key,
            "architecture": arch,
            "device": args.device,
            "file_sha256": loaded["checkpoint_sha256"],
            "tensor_sha256": expected_state,
            "epoch": expected_epoch,
            "validation_sbp_replay_difference": gap,
            "validation": vm,
            "test": tm,
        },
    )


if __name__ == "__main__":
    run_cli(main)
