"""Validate a full VitalDB refit and summarize its held-out predictions separately."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import external, guard_cli, require_safe_runtime
from score import read_targets
from study import check_cohort, run_private
from compare_methods import _losses, summarize


def verify_receipts(source_report, source_replay):
    """Require a study-data refit and an independent validation/test replay."""
    report_bytes = external(source_report).read_bytes()
    replay_bytes = external(source_replay).read_bytes()
    report, replay = json.loads(report_bytes), json.loads(replay_bytes)
    reference = json.loads(
        (Path(__file__).resolve().parents[1] / "vitaldb_source" / "reference.json").read_bytes()
    )
    run_type = "independent_refit"
    architecture = "T_diff_freq_extra_head"
    if (
        report.get("protocol") != "vitaldb_source_grid_v1"
        or report.get("run_type") != run_type
        or report.get("architecture") != architecture
        or report.get("prepared_data_match") is not True
        or report.get("initial_state_reconstructed") is not True
        or report.get("data_fingerprint") != reference["data_fingerprint"]
        or report.get("role_pairs") != reference["role_pairs"]
        or report.get("checkpoint_key") != "ema"
        or report.get("training_seed") != 20261126
        or report.get("reference_seed") != 42
        or report.get("selection") != "lowest_validation_sbp_mae"
    ):
        raise ValueError("Require the full independent VitalDB source fit on verified inputs")
    if (
        replay.get("run_type") != run_type
        or replay.get("architecture") != architecture
        or replay.get("file_sha256") != report["checkpoint_sha256"]
        or replay.get("tensor_sha256") != report["ema_tensor_sha256"]
        or not all(
            re.fullmatch(r"[0-9a-f]{64}", report[k])
            for k in ("checkpoint_sha256", "ema_tensor_sha256")
        )
        or replay.get("epoch") != report["selected_epoch"]
        or not 1 <= report["selected_epoch"] <= 100
    ):
        raise ValueError("Source replay does not identify this refit")
    for phase, role in (("validation", "val"), ("test", "test")):
        values = replay[phase]["MAE"]
        if (
            replay[phase]["n"] != reference["role_pairs"][role]
            or len(values) != 2
            or not all(math.isfinite(v) and v >= 0 for v in values)
        ):
            raise ValueError("Incomplete or invalid source replay")
    selected = report["best_validation_sbp_mae"]
    gap = abs(replay["validation"]["MAE"][0] - selected)
    if (
        selected < 0
        or not 0 <= gap <= 1e-3
        or not math.isclose(replay["validation_sbp_replay_difference"], gap, abs_tol=1e-12)
    ):
        raise ValueError("Validation replay differs from the selected epoch")
    return {
        "run_type": run_type,
        "source_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "source_replay_sha256": hashlib.sha256(replay_bytes).hexdigest(),
        "checkpoint_sha256": report["checkpoint_sha256"],
        "ema_tensor_sha256": report["ema_tensor_sha256"],
        "selected_epoch": report["selected_epoch"],
        "validation_sbp_mae": selected,
    }


def check_loaded_source(model, checkpoint, binding):
    """Check selection metadata and the already strictly loaded CPU EMA."""
    import torch

    archive = torch.load(external(checkpoint), map_location="cpu", weights_only=True)
    signature = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        signature.update(name.encode())
        signature.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if (
        signature.hexdigest() != binding["ema_tensor_sha256"]
        or archive["state_sha256"] != binding["ema_tensor_sha256"]
        or archive["epoch"] != binding["selected_epoch"]
        or archive["validation_sbp_mae"] != binding["validation_sbp_mae"]
    ):
        raise ValueError("Loaded EMA differs from the independently replayed source")


def score_refit(cohort, results, output, *, link_digest, source_report, source_replay):
    require_safe_runtime()
    cohort, results, output, link_digest = map(external, (cohort, results, output, link_digest))
    if output.exists() or any(root in output.parents for root in (cohort, results)):
        raise ValueError("Choose a new summary outside controlled input directories")
    binding = verify_receipts(source_report, source_replay)
    manifest, links = check_cohort(cohort, link_digest)
    ids, expected = read_targets(cohort, manifest)
    values = _losses(results, "refit", manifest, ids, expected, None, refit=binding)
    result = summarize({"refit": values}, ids, links, independent=True)
    result.update(run_type="independent_refit", source_evidence=binding)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "results", "output", "link-digest", "source-report", "source-replay"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = guard_cli(parser.parse_args())
    run_private(score_refit, **vars(args))
