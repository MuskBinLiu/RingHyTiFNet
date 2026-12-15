"""Synthetic full-model CPU training, checkpoint replay and downstream EMA loading."""

import argparse
from tempfile import TemporaryDirectory
import json
import os
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prepare import REFERENCE, prepare, run_cli, source_args, verify_cache
from train import ARCHS, CachedRole, evaluate, run, weights_hash


def synthetic_cache(root):
    """Build three disposable cases for source CPU checks."""
    cases = root / "cases"
    cases.mkdir()
    rng = np.random.RandomState(123)
    clinical = []
    groups = {}
    for case, role in enumerate(("train_subjects", "val_subjects", "test_subjects"), 1):
        name = "synthetic_" + role + ".pkl"
        groups[role] = [name]
        rows = []
        for idx in range(12):
            rows.append(
                dict(
                    subject_id=case,
                    window_id=idx,
                    signal_quality_10s=0.5 if idx != 11 else 1.0,
                    ppg_filter_norm=rng.rand(1000).astype("float32"),
                    sbp_median=105.0 + idx,
                    dbp_median=67.0 + idx % 4,
                    ppg_hr=63.0 + idx,
                    bp_level=float(idx % 3),
                    unused_field=np.nan if role == "train_subjects" and idx == 10 else 1.0,
                )
            )
        pd.DataFrame(rows).to_pickle(cases / name)
        clinical.append(dict(caseid=case, age=40, sex="M", height=170.0, weight=65.0, bmi=22.49))
    clinical_path = root / "clinical.csv"
    pd.DataFrame(clinical).to_csv(clinical_path, index=False)
    split = root / "split.json"
    split.write_text(json.dumps({"split": groups}), encoding="utf-8")
    cache = root / "prepared"
    prepare(cases, clinical_path, split, cache, synthetic=True)
    manifest, matches, _ = verify_cache(cache, allow_synthetic=True)
    assert not matches and [manifest["roles"][k]["pairs"] for k in ("train", "val", "test")] == [
        10,
        6,
        6,
    ]
    return cache, manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Parent for disposable generated inputs and fits",
    )
    args = source_args(p)
    args.work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with TemporaryDirectory(dir=args.work_dir) as td:
        root = Path(td)
        cache, manifest = synthetic_cache(root)
        run_dir = root / "fit"
        run_dir.mkdir()
        run(cache, "T_diff_freq_extra_head", 20261126, True, run_dir)
        from checkpoint import load_strict
        from model import Model, build_model
        from types import SimpleNamespace

        report = json.loads((run_dir / "source_report.json").read_text(encoding="utf-8"))
        assert report["run_type"] == "cpu_smoke" and not report["prepared_data_match"]
        final = build_model().cpu().eval()
        record = load_strict(
            final, run_dir / "best_ema.pt", key="ema", expected_sha256=report["checkpoint_sha256"]
        )
        assert weights_hash(final.state_dict()) == report["ema_tensor_sha256"]
        test = CachedRole(cache, "test", manifest["roles"]["test"])
        expected = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["MAE"]
        assert evaluate(final, test, 4, torch.device("cpu"))["MAE"] == expected
        *inputs, _ = test.tensors(slice(0, 2), "cpu")
        with torch.inference_mode():
            for diff, freq, extra, head in ARCHS.values():
                cfg = SimpleNamespace(
                    temporal_encoder="CNN_FC",
                    freq_dim=512,
                    freq_layers=2,
                    use_diff=diff,
                    use_freq=freq,
                    use_di=extra,
                    use_hr=extra,
                    use_bp_level=extra,
                    use_subnet=head,
                )
                pred = Model(cfg).eval()(*inputs)[0]
                assert pred.shape == (2, 2) and torch.isfinite(pred).all()
        del test
        assert json.loads((run_dir / "status.json").read_text())["status"] == "complete"
        assert report["initial_state_reconstructed"]
        # Pass the actual reloaded tensors to the target-domain training code.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
        from synthetic_pipeline import SEED, exercise

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        target = root / "synthetic_target"
        target.mkdir()
        target_result = exercise(target, synthetic_ema=final.state_dict())
        assert target_result["initialization"] == "synthetic_source_ema"
        print(
            json.dumps(
                {
                    "result": "passed",
                    "synthetic": True,
                    "configurations_forward_checked": len(ARCHS),
                    "full_ema_strict_tensors": record["tensor_count"],
                    "full_parameter_count": record["parameters"],
                    "selected_epoch": report["selected_epoch"],
                    "training_epochs": 2,
                    "split_pair_counts": report["role_pairs"],
                    "reference_initial_state_matched": report["initial_state_sha256"]
                    == REFERENCE["first_full_source"]["initial_state_sha256"],
                    "prepared_data_match": report["prepared_data_match"],
                    "torch": torch.__version__,
                    "target": target_result,
                }
            )
        )


if __name__ == "__main__":
    run_cli(main)
