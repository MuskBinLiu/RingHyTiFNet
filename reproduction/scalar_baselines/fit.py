"""Train the source-initialized scalar control on a single frozen Static fold and seed."""

import argparse
import csv
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "static"), str(ROOT / "core")]
from isolation import external, guard_cli, require_safe_runtime
from study import POLICY, check_cohort, contained, run_private

METHODS = ("NW_PDA", "NW_PDAF")


def predict_registration(pooled, subject, store, device, policy):
    """Retain the reference BP and grade, target HR and demographics in both stages."""
    import train_static as st

    indices = store.records[subject]["evaluation_indices"]
    pda = st.predict(pooled, subject, indices, store, device, no_waveform=True)
    individual, trace = st.personalized(pooled, subject, store, device, policy, no_waveform=True)
    pdaf = st.predict(individual, subject, indices, store, device, no_waveform=True)
    if not np.isfinite(pda).all() or not np.isfinite(pdaf).all():
        raise ValueError("Nonfinite scalar prediction")
    return pda, pdaf, trace, st.full.snapshot_trainable(individual)


def train_stages(source, split, store, device, output, seed, update, policy):
    import torch
    import train_static as st

    output = external(output)
    original = st.full.state_digest(source)
    pooled, selection = st.train_pooled(
        source,
        split,
        store,
        device,
        output / "no_waveform_pooled",
        seed,
        update,
        policy=policy,
        no_waveform=True,
    )
    if st.full.state_digest(source) != original or set(split["test"]) & set(store.cache):
        raise RuntimeError("Source changed or held-out data opened before selection")
    pooled_hash = st.full.state_digest(pooled)
    store.allowed.update(split["test"])
    update(status="personalizing", selected_epoch=selection["best_epoch"])
    states = output / "personal_states"
    states.mkdir()
    traces = []
    count = 0
    file = output / "model_predictions.csv"
    with file.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp"]
            + [m + "_" + b for m in METHODS for b in ("sbp", "dbp")]
        )
        for subject in split["test"]:
            record = store.records[subject]
            x = store.get(subject)
            a, b, trace, state = predict_registration(pooled, subject, store, device, policy)
            path = contained(states, subject + "_NW_PDAF.pt")
            torch.save(state, path)
            trace.update(
                method="NW_PDAF",
                personal_state_sha256=st.sha256(path),
                base_checkpoint_sha256=selection["selected_state_sha256"],
            )
            traces.append(trace)
            reference = x["bp"][record["reference_index"]]
            for j, i in enumerate(record["evaluation_indices"]):
                values = [*x["bp"][i], *reference, *a[j], *b[j]]
                writer.writerow([subject, int(x["window_id"][i]), *map(float, values)])
                count += 1
            update(test_subjects_completed=len(traces))
    expected = sum(len(store.records[s]["evaluation_indices"]) for s in split["test"])
    if (
        count != expected
        or st.full.state_digest(pooled) != pooled_hash
        or st.full.state_digest(source) != original
    ):
        raise RuntimeError("Base state changed or incomplete test coverage")
    st.write_json(output / "personalization_history.json", traces)
    return dict(
        test_predictions_generated=True, prediction_rows=count, predictions_sha256=st.sha256(file)
    )


def run(cohort, checkpoint, fold, seed, output, link_digest, verify_only=False):
    require_safe_runtime()
    cohort, checkpoint, output, link_digest = map(
        external, (cohort, checkpoint, output, link_digest)
    )
    check_cohort(cohort, link_digest)
    if cohort in output.parents or output.exists():
        raise ValueError("Use a new output outside controlled inputs")
    import torch
    import train_static as st

    manifest = contained(cohort, "subjects_manifest.json")
    if (
        st.POLICY != POLICY["training_policy"]
        or fold not in POLICY["folds"]
        or seed not in POLICY["seeds"]
        or st.sha256(manifest) != POLICY["manifest"]
    ):
        raise ValueError("Unexpected Static protocol")
    _, split, store = st.parse_manifest(cohort, manifest, fold, "reverse_time")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    status = dict(fold=fold, seed=seed)

    def update(**fields):
        status.update(fields)
        st.write_json(output / "status.json", status)

    try:
        update(status="initializing")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cpu" if verify_only else "cuda:0")
        if not verify_only:
            torch.cuda.manual_seed_all(seed)
        source = st.nw.NoWaveformModel()
        loaded = st.load_strict(source, checkpoint, "ema", POLICY["checkpoint"])
        if not loaded["strict_load"] or loaded["tensor_count"] != 113:
            raise ValueError("Unexpected source architecture")
        source = source.to(device).eval()
        config = dict(
            fold=fold,
            seed=seed,
            methods=list(METHODS),
            manifest_sha256=POLICY["manifest"],
            checkpoint_sha256=POLICY["checkpoint"],
            checkpoint_key="ema",
            verify_only=verify_only,
            waveform_transform=store.transform,
            training_policy=st.POLICY,
            device=str(device),
            source_pretraining_repeated=False,
            pooled_targets="calibration windows from training registrations",
            waveform_encoders="both bypassed",
            torch=torch.__version__,
            numpy=np.__version__,
        )
        st.write_json(output / "config.json", config)
        if verify_only:
            check = st.verify_training_subject(
                source, split["train"][0], store, device, no_waveform=True
            )
            if check["status"] != "passed" or set(split["test"]) & set(store.cache):
                raise RuntimeError("Training-only verification failed")
            update(status="verified_only", verification_passed=True, test_subject_data_opened=False)
            return
        report = train_stages(source, split, store, device, output, seed, update, st.POLICY)
        if st.sha256(manifest) != POLICY["manifest"] or any(
            st.sha256(contained(cohort, store.records[s]["npz"])) != h
            for s, h in store.hashes.items()
        ):
            raise RuntimeError("Input digest changed")
        update(status="complete", **report)
    except BaseException as exc:
        update(status="failed", error_type=type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cohort", "checkpoint", "output", "link-digest"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=POLICY["folds"])
    parser.add_argument("--seed", type=int, required=True, choices=POLICY["seeds"])
    parser.add_argument("--verify-only", action="store_true")
    run(**vars(guard_cli(parser.parse_args())))


if __name__ == "__main__":
    run_private(main)
