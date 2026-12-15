"""Train or independently replay one pretrained comparator on the fixed VitalDB split."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

from prepare import atomic_json, digest, member, run_cli, source_args, verify_cache
from isolation import external, require_safe_runtime
from train import CachedRole, evaluate, run, weights_hash

# True requires deterministic algorithms. All validation and test passes use FP32.
BACKENDS = {
    "VITALDB_TCN": (False, True),
    "VITALDB_RESNET": (True, True),
    "FULL_TCN": (False, False),
    "FULL_RESNET": (True, True),
    "VITALDB_PPG2BP": (False, False),
    "VITALDB_BPCRNN": (False, False),
    "VITALDB_STNN": (False, False),
}
SEED = 20261126


def mae(record, n):
    values = record["MAE"]
    if record["n"] != n or len(values) != 2 or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("Incomplete or invalid evaluation")
    return values


class Control:
    seed = SEED

    def __init__(self, name):
        require_safe_runtime()
        training, validation = BACKENDS[name]
        self.name = name
        self.flags = dict(training=training, epoch_validation=validation, replay=True, test=True)
        self.tolerance = 1e-7 if validation else 1e-4
        if name.startswith("FULL_"):
            self.switches = (1, 1, 1, 1)
        elif name in ("VITALDB_TCN", "VITALDB_RESNET"):
            self.switches = (0, 0, 1, 1)
        else:
            self.switches = (0, 0, 0, 0)

        # Import before seeding. Construction order is shared with the target loader.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comparisons"))
        from variants import PRETRAINED, build_source

        if set(PRETRAINED) != set(BACKENDS):
            raise ValueError("Source and target control registries do not match")
        self.builder = build_source

    def build(self):
        return self.builder(self.name)

    def configuration(self):
        return {
            "deterministic": all(self.flags.values()),
            "backend": self.flags,
            "control_code_sha256": digest(Path(__file__)),
            "replay_tolerance_mmHg": self.tolerance,
            "model_factory_sha256": digest(Path(sys.modules[self.builder.__module__].__file__)),
            "bp_grade": "calibration record" if self.switches[2] else "unused",
        }

    def backend(self, phase):
        import torch

        flag = self.flags[phase]
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = flag
        torch.use_deterministic_algorithms(flag)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def selection(self, out, n, epochs):
        """Check every validation epoch, the first strict minimum and the stopping rule."""
        best = None
        history = member(out, "training.jsonl").read_text(encoding="utf-8").splitlines()
        for epoch, line in enumerate(history, 1):
            row = json.loads(line)
            if epoch > epochs or row["epoch"] != epoch or row["updates_applied"] <= 0:
                raise ValueError("Invalid epoch history")
            values = mae(row["val"], n)
            if best is None or values[0] < best["MAE"][0]:
                best = dict(selected_epoch=epoch, MAE=values, n=n)
            gap = epoch - best["selected_epoch"]
            if row["best_epoch"] != best["selected_epoch"] or (gap == 3 and epoch != len(history)):
                raise ValueError("Invalid EMA selection or stopping rule")
        if not best or (len(history) != epochs and len(history) - best["selected_epoch"] != 3):
            raise ValueError("Incomplete training history")
        return dict(
            **best,
            architecture=self.name,
            training_seed=self.seed,
            epochs_run=len(history),
            checkpoint_sha256=digest(member(out, "best_ema.pt")),
        )

    def compare_validation(self, choice, replay):
        expected = mae(choice, choice["n"])
        observed = mae(replay, choice["n"])
        delta = [abs(x - y) for x, y in zip(observed, expected)]
        return dict(
            selection=choice,
            deterministic_fp32_mae=observed,
            absolute_difference=delta,
            metric_order=["SBP", "DBP"],
            tolerance_mmHg=self.tolerance,
            replay_passed=max(delta) <= self.tolerance,
        )


def replay(cache, fit, name, device, *, smoke=False):
    """Independently reload the fitted EMA and evaluate validation before test."""
    cache, fit = external(cache), external(fit)
    control = Control(name)
    import torch
    from checkpoint import load_strict

    def read(file):
        return json.loads(member(fit, file).read_bytes())

    meta, matched, fingerprint = verify_cache(cache, allow_synthetic=smoke)
    config, report, status = map(read, ("config.json", "source_report.json", "status.json"))
    pairs = {role: meta["roles"][role]["pairs"] for role in ("train", "val", "test")}
    required = dict(
        protocol="vitaldb_control_v1",
        architecture=name,
        training_seed=SEED,
        reference_seed=42,
        role_pairs=pairs,
        backend=control.flags,
        split_sha256=meta["split_sha256"],
        data_fingerprint=fingerprint,
        run_type="cpu_smoke" if smoke else "independent_refit",
        prepared_data_match=not smoke,
        initial_state_reconstructed=True,
        checkpoint_key="ema",
    )
    if (
        status["status"] != "complete"
        or report.get("replay_passed") is not True
        or any(report.get(k) != v for k, v in required.items())
        or bool(meta["synthetic"]) != smoke
        or (not smoke and not matched)
    ):
        raise ValueError("Unverified source fit or mismatched data")
    for field, filename in (
        ("config", "config.json"),
        ("history", "training.jsonl"),
        ("selection", "selection.json"),
        ("replay", "replay.json"),
        ("metrics", "metrics.json"),
    ):
        if report[field + "_sha256"] != digest(member(fit, filename)):
            raise ValueError("Source file digest mismatch")
    batch, epochs = (4, 2) if smoke else (256, 100)
    if any(
        config[k] != v
        for k, v in dict(
            architecture=name,
            training_seed=SEED,
            backend=control.flags,
            smoke=smoke,
            epochs=epochs,
            batch_size=batch,
            reference_seed=42,
            cache_manifest_sha256=digest(member(cache, "manifest.json")),
        ).items()
    ):
        raise ValueError("Unexpected source training configuration")
    choice = control.selection(fit, pairs["val"], epochs)
    saved = read("replay.json")
    if (
        choice != read("selection.json")
        or choice["selected_epoch"] != report["selected_epoch"]
        or choice["checkpoint_sha256"] != report["checkpoint_sha256"]
        or choice["MAE"][0] != report["best_validation_sbp_mae"]
        or saved["replay_passed"] is not True
        or saved
        != control.compare_validation(
            choice, dict(n=pairs["val"], MAE=saved["deterministic_fp32_mae"])
        )
    ):
        raise ValueError("Invalid source selection or replay")

    torch.set_num_threads(1)
    control.backend("replay")
    model = control.build()
    load_strict(
        model, member(fit, "best_ema.pt"), key="ema", expected_sha256=choice["checkpoint_sha256"]
    )
    if weights_hash(model.state_dict()) != report["ema_tensor_sha256"]:
        raise ValueError("Selected EMA tensor signature mismatch")
    model.to(device)

    def score(role):
        return evaluate(model, CachedRole(cache, role, meta["roles"][role]), batch, device)

    check = control.compare_validation(choice, score("val"))
    if not check["replay_passed"]:
        raise RuntimeError("Independent replay failed before test")
    control.backend("test")
    original = read("metrics.json")
    if (
        original["checkpoint_sha256"] != choice["checkpoint_sha256"]
        or original["selected_state_sha256"] != report["ema_tensor_sha256"]
        or original["predictions_sha256"] != digest(member(fit, "predictions.csv"))
    ):
        raise ValueError("Unexpected evaluation artifact")
    test = score("test")
    delta = [abs(x - y) for x, y in zip(mae(original, pairs["test"]), mae(test, pairs["test"]))]
    if max(delta) > 1e-4:
        raise RuntimeError("Independent test mismatch")
    return dict(
        **check,
        test=test,
        test_absolute_difference=delta,
        test_tolerance_mmHg=1e-4,
        backend=control.flags,
        synthetic=smoke,
        device=str(device),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for command in ("fit", "replay"):
        p = sub.add_parser(command)
        p.add_argument("--architecture", required=True, choices=BACKENDS)
        p.add_argument("--prepared", required=True, type=Path)
        p.add_argument("--output", required=True, type=Path)
        if command == "replay":
            p.add_argument("--fit", required=True, type=Path)
            p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = source_args(parser)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    out = args.output
    if out.exists() or args.prepared in out.parents:
        raise ValueError("Use a new output outside the prepared cache")
    if args.operation == "replay":
        if args.fit in out.parents:
            raise ValueError("Keep independent replay separate from the original fit")
        result = replay(args.prepared, args.fit, args.architecture, args.device)
        out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        return
    control = Control(args.architecture)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        run(args.prepared, control.name, SEED, False, out, control=control)
    except BaseException as exc:
        atomic_json(out / "status.json", {"status": "failed", "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    run_cli(main)
