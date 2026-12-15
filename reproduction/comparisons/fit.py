"""Train one held-out Ring-BP Static control and evaluate the two matched stages."""

import argparse
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE.parent / "core", HERE.parent / "static"):
    sys.path.insert(0, str(folder))

from isolation import external, guard_cli, require_safe_runtime
from study import POLICY, check_cohort, contained, run_private

SOURCES = json.loads((HERE / "sources.json").read_bytes())
STAGES = ("POOLED", "POOLED_F")


def _verify_refit(arm, source_report):
    """Only independently replayed source fits on the study data may enter a target fit."""
    report = json.loads(external(source_report).read_bytes())
    reference = json.loads((HERE.parent / "vitaldb_source" / "reference.json").read_bytes())
    if (
        report.get("protocol") != "vitaldb_control_v1"
        or report.get("run_type") != "independent_refit"
        or report.get("prepared_data_match") is not True
        or report.get("replay_passed") is not True
        or report.get("architecture") != arm
        or report.get("training_seed") != 20261126
        or report.get("checkpoint_key") != "ema"
        or report.get("data_fingerprint") != reference["data_fingerprint"]
        or report.get("role_pairs") != reference["role_pairs"]
    ):
        raise ValueError("A matching independent source refit and successful replay are required")


def _seed(seed, device):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")


def _masks(initial):
    """Record the trainable names and counts before any calibration updates."""
    import train_static as st

    names = st.full.configure_personal(initial)
    personal = {n: p.numel() for n, p in initial.named_parameters() if p.requires_grad}
    assert personal and set(names) == set(personal)
    st.full.configure_pooled(initial)
    pooled = {n: p.numel() for n, p in initial.named_parameters() if p.requires_grad}
    assert set(personal) <= set(pooled)
    return pooled, personal


def _check_selection(trace, expected, history, criterion):
    assert set(trace["trainable_parameter_names"]) == set(expected)
    assert trace["updated_parameters"] == sum(expected.values())
    assert [r["epoch"] for r in history] == list(range(trace["epochs_run"] + 1))
    objective = [r[criterion] for r in history]
    assert np.isfinite(objective).all()
    # np.argmin returns the first minimum, so a tie retains the earlier epoch.
    assert trace["best_epoch"] == int(np.argmin(objective))


def _preflight(initial, split, store, device, personal):
    """Check future-label independence and epoch-zero retention on one training ID."""
    import train_static as st

    subject = split["train"][0]
    store.allowed = {subject}
    checks = st.verify_training_subject(initial, subject, store, device)
    assert checks["status"] == "passed" and checks["epoch0_recorded"]
    assert checks["updated_parameters"] == sum(personal.values())
    _, trace = st.personalized(
        initial, subject, store, device, dict(st.POLICY, lr=0.0, personal_max_epochs=3)
    )
    _check_selection(trace, personal, trace["history"], "post_update_objective")
    assert trace["best_epoch"] == 0 and set(store.cache) == {subject}


def _train(initial, split, store, device, output, seed, update, masks, settings):
    """Select the pooled state, unlock the held-out records and personalize independently."""
    import train_static as st

    require_safe_runtime()
    output = external(output)
    pooled_mask, personal_mask = masks
    held_out = set(split["test"])
    assert not held_out.intersection(store.allowed) and not held_out.intersection(store.cache)
    original = st.full.state_digest(initial)
    pooled_dir = contained(output, "pooled")
    pooled, selected = st.train_pooled(
        initial, split, store, device, pooled_dir, seed, update, settings
    )
    assert original == st.full.state_digest(initial) and not held_out.intersection(store.cache)
    assert selected["epoch0_eligible"] and not selected["test_labels_opened_before_selection"]
    assert selected["training_windows"] == sum(
        len(store.records[s]["calibration_indices"]) for s in split["train"]
    )
    history = json.loads(contained(pooled_dir, "pooled_training_history.json").read_bytes())
    _check_selection(selected, pooled_mask, history, "validation_subject_balanced_mae")
    assert selected["selected_state_sha256"] == st.sha256(
        contained(pooled_dir, "pooled_selected_state.pt")
    )
    pooled_before = st.full.state_digest(pooled)
    update(status="personalizing", selected_epoch=selected["best_epoch"])
    store.allowed.update(held_out)
    prediction_file = contained(output, "model_predictions.csv")
    count = 0
    best_epochs = []
    with prediction_file.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"]
            + [stage + "_" + bp for stage in STAGES for bp in ("sbp", "dbp")]
        )
        for subject in split["test"]:
            record = store.records[subject]
            indices = record["evaluation_indices"]
            population = st.predict(pooled, subject, indices, store, device)
            person, trace = st.personalized(pooled, subject, store, device, settings)
            _check_selection(trace, personal_mask, trace["history"], "post_update_objective")
            assert trace["calibration_windows"] == len(record["calibration_indices"])
            assert trace["frozen_tensors_verified"] == len(pooled.state_dict()) - len(personal_mask)
            individual = st.predict(person, subject, indices, store, device)
            del person
            assert population.shape == individual.shape == (len(indices), 2)
            assert np.isfinite(population).all() and np.isfinite(individual).all()
            arrays = store.get(subject)
            ref = arrays["bp"][record["reference_index"]]
            for j, i in enumerate(indices):
                writer.writerow(
                    [
                        subject,
                        int(arrays["window_id"][i]),
                        *arrays["bp"][i],
                        *ref,
                        *map(float, population[j]),
                        *map(float, individual[j]),
                    ]
                )
                count += 1
            best_epochs.append(trace["best_epoch"])
    assert st.full.state_digest(pooled) == pooled_before
    assert count == sum(len(store.records[s]["evaluation_indices"]) for s in held_out)
    assert len(best_epochs) == len(held_out)
    return dict(
        prediction_rows=count,
        test_subjects_completed=len(best_epochs),
        predictions_sha256=st.sha256(prediction_file),
        pooled_best_epoch=selected["best_epoch"],
        personal_epoch_zero_count=best_epochs.count(0),
        pooled_updated_parameters=selected["updated_parameters"],
        personal_updated_parameters=sum(personal_mask.values()),
    )


def fit(
    cohort,
    arm,
    fold,
    seed,
    output,
    *,
    link_digest,
    checkpoint=None,
    source_report=None,
    device="cuda:0",
    verify_only=False,
):
    """Run one control on the preassigned fold and target seed."""
    require_safe_runtime()
    cohort, output, link_digest = map(external, (cohort, output, link_digest))
    if checkpoint is not None:
        checkpoint = external(checkpoint)
    if source_report is not None:
        source_report = external(source_report)
    if output.exists() or cohort in output.parents:
        raise ValueError("Choose a new output directory outside the protected cohort")
    if arm not in SOURCES or fold not in POLICY["folds"] or seed not in POLICY["seeds"]:
        raise ValueError("Unknown control, fold or seed")
    scratch = arm.startswith("SCRATCH_")
    if scratch != (checkpoint is None):
        raise ValueError("Supply a checkpoint only for a pretrained control")

    if source_report is not None and (scratch or arm in ("NO_DIFF", "NO_FREQ")):
        raise ValueError("Only independently pretrained controls accept a new source report")

    if source_report is not None:
        _verify_refit(arm, source_report)
    manifest, _ = check_cohort(cohort, link_digest)
    subjects = manifest["subjects"]
    assert [
        len(subjects),
        sum(len(s["calibration_indices"]) for s in subjects),
        sum(len(s["evaluation_indices"]) for s in subjects),
        sum(s["evaluation_group_count"] for s in subjects),
    ] == POLICY["population"]
    import torch
    import train_static as st
    from variants import ARMS, build_target

    assert set(ARMS) == set(SOURCES) and st.POLICY == POLICY["training_policy"]
    manifest_path = contained(cohort, "subjects_manifest.json")
    _, split, store = st.parse_manifest(cohort, manifest_path, fold, "reverse_time")
    actual_digest = st.sha256(checkpoint) if checkpoint is not None else None
    if not scratch and source_report is None and actual_digest != SOURCES[arm]:
        raise ValueError("Source checkpoint differs from the selected control")
    device = torch.device(device)
    _seed(seed, device)
    initial = build_target(arm, checkpoint, source_report=source_report).to(device).eval()
    masks = _masks(initial)
    config = dict(
        configuration=arm,
        manifest_sha256=POLICY["manifest"],
        source_checkpoint_sha256=actual_digest,
        source_report_sha256=None if source_report is None else st.sha256(source_report),
        initialization="scratch" if scratch else "study" if source_report is None else "retrained",
        source_weights_loaded=not scratch,
        waveform_transform=store.transform,
        training_policy=st.POLICY,
        stages=STAGES,
        pooled_updated_parameters=sum(masks[0].values()),
        personal_updated_parameters=sum(masks[1].values()),
        initial_digest=st.full.state_digest(initial),
        fold=fold,
        seed=seed,
        verify_only=verify_only,
    )
    output.mkdir(parents=True, exist_ok=False)
    st.write_json(output / "config.json", config)
    status = dict(
        fold=fold,
        seed=seed,
        configuration=arm,
        manifest_sha256=POLICY["manifest"],
        test_predictions_generated=False,
    )

    def update(**values):
        status.update(values)
        st.write_json(output / "status.json", status)

    update(status="initializing")
    try:
        if verify_only:
            _preflight(initial, split, store, device, masks[1])
            update(status="verified_only", test_subject_data_opened=False)
            return status
        result = _train(initial, split, store, device, output, seed, update, masks, st.POLICY)
        assert st.sha256(manifest_path) == POLICY["manifest"]
        assert all(
            st.sha256(contained(cohort, store.records[s]["npz"])) == digest
            for s, digest in store.hashes.items()
        )
        update(status="complete", test_predictions_generated=True, **result)
        return status
    except Exception as exc:
        update(status="failed", error_type=type(exc).__name__)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "link-digest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(SOURCES), required=True)
    parser.add_argument("--fold", type=int, choices=POLICY["folds"], required=True)
    parser.add_argument("--seed", type=int, choices=POLICY["seeds"], required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--source-report", type=Path, help="Receipt for an independent source retraining"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-only", action="store_true")
    args = guard_cli(parser.parse_args())
    run_private(fit, **vars(args))
