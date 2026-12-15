"""Run one frozen fold/seed using the existing Static CNN training primitives."""

import csv
import random
import sys
from pathlib import Path

import numpy as np
import argparse
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import external, guard_cli, require_safe_runtime
from study import POLICY as policy, check_cohort, run_private, source_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))


def predict_registration(source, pooled, subject, store, device, *, settings=None):
    """Predict later windows. Both personal updates start from independent base states."""
    import train_static as st

    settings = st.POLICY if settings is None else settings
    record = store.records[subject]
    indices = record["evaluation_indices"]
    ref_idx = record["reference_index"]
    ref = store.get(subject)["bp"][ref_idx]
    estimates = {
        "carry": np.broadcast_to(ref, (len(indices), 2)),
        "direct": st.predict(source, subject, indices, store, device),
        "pooled": st.predict(pooled, subject, indices, store, device),
    }
    pooled_ref = st.predict(pooled, subject, [ref_idx], store, device)[0]
    estimates["BC"] = estimates["pooled"] + ref - pooled_ref
    states, epochs = {}, {}
    for key, base in (("PF", source), ("personal", pooled)):
        individual, trace = st.personalized(base, subject, store, device, settings)
        estimates[key] = st.predict(individual, subject, indices, store, device)
        states[key] = st.full.snapshot_trainable(individual)
        epochs[key] = (trace["best_epoch"], trace["epochs_run"])
        del individual
    return estimates, states, epochs


def run(
    data,
    checkpoint,
    fold,
    seed,
    output,
    verify=False,
    *,
    link_digest,
    source_name="fresh",
    source_report=None,
    source_replay=None,
):
    require_safe_runtime()
    data, checkpoint = external(data), external(checkpoint)
    output, link_digest = external(output), external(link_digest)
    os.umask(0o077)
    binding = None
    if source_name == "refit":
        from refit import verify_receipts, check_loaded_source

        if source_report is None or source_replay is None:
            raise ValueError("An independent refit requires both the source report and replay")
        binding = verify_receipts(source_report, source_replay)
        expected_source = binding["checkpoint_sha256"]
    else:
        if source_report is not None or source_replay is not None:
            raise ValueError("Source receipts are reserved for --source refit")
        expected_source = source_digest(source_name)
    check_cohort(data, link_digest)
    if data.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError("Use a new output directory outside the clinical inputs")
    import torch
    import train_static as st

    manifest = data / "subjects_manifest.json"
    assert policy["training_policy"] == st.POLICY
    assert st.sha256(manifest) == policy["manifest"] and st.sha256(checkpoint) == expected_source
    assert fold in policy["folds"] and seed in policy["seeds"]
    _, split, store = st.parse_manifest(data, manifest, fold, "reverse_time")
    output.mkdir(parents=True, exist_ok=False)
    status = dict(
        fold=fold,
        seed=seed,
        manifest_sha256=policy["manifest"],
        checkpoint_sha256=expected_source,
        source=source_name,
        checkpoint_key="ema",
        waveform_transform="reverse_time",
        training_policy=st.POLICY,
        methods=policy["evaluation_methods"],
    )

    predictions = output / ("refit_predictions.csv" if binding else "predictions.csv")
    if binding:
        status["refit_evidence"] = binding

    def update(**fields):
        status.update(fields)
        st.write_json(output / "status.json", status)

    update(status="initializing")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cpu" if verify else "cuda:0")
    if not verify:
        torch.cuda.manual_seed_all(seed)
    source = st.build_model()
    report = st.load_strict(source, checkpoint, "ema", expected_source)
    assert report["strict_load"] and report["tensor_count"] == 113
    if binding:
        check_loaded_source(source, checkpoint, binding)
    st.write_json(output / "checkpoint_load.json", report)
    source = source.to(device).eval()
    original = st.full.state_digest(source)
    if verify:
        check = st.verify_training_subject(source, split["train"][0], store, device)
        assert check["status"] == "passed" and not set(split["test"]) & set(store.cache)
        update(status="verified", test_records_opened=False)
        return
    pooled, selection = st.train_pooled(
        source, split, store, device, output / "pooled", seed, update
    )
    assert st.full.state_digest(source) == original and not set(split["test"]) & set(store.cache)
    store.allowed.update(split["test"])
    update(status="personalizing", selected_epoch=selection["best_epoch"])
    heads = output / "personal_states"
    heads.mkdir()
    names = policy["methods"] + ["PF", "BC"]
    fields = ["id", "window", "group", "SBP", "DBP"] + [
        m + "_" + bp for m in names for bp in ("SBP", "DBP")
    ]
    pooled_digest = st.full.state_digest(pooled)
    traces = []
    count = 0
    with predictions.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for s in split["test"]:
            record = store.records[s]
            idx = record["evaluation_indices"]
            a = store.get(s)
            estimates, states, epochs = predict_registration(source, pooled, s, store, device)
            for key, subdir in (("personal", heads), ("PF", heads / "PF")):
                subdir.mkdir(exist_ok=True)
                torch.save(states[key], external(subdir / (s + ".pt")))
            traces.append(epochs)
            for j, i in enumerate(idx):
                writer.writerow(
                    [
                        s,
                        a["window_id"][i],
                        a["candidate_id"][i],
                        *a["bp"][i],
                        *(float(v) for name in names for v in estimates[name][j]),
                    ]
                )
                count += 1
            update(test_ids_completed=len(traces))
    assert count == sum(len(store.records[s]["evaluation_indices"]) for s in split["test"])
    assert st.sha256(manifest) == policy["manifest"]
    assert all(st.sha256(data / store.records[s]["npz"]) == v for s, v in store.hashes.items())
    assert (
        st.full.state_digest(source) == original and st.full.state_digest(pooled) == pooled_digest
    )
    summary = {}
    for key in ("PF", "personal"):
        epochs = np.asarray([t[key] for t in traces])
        summary[key] = {
            "n_selected": len(traces),
            "mean_best_epoch": float(epochs[:, 0].mean()),
            "mean_epochs_run": float(epochs[:, 1].mean()),
        }
    st.write_json(output / "personalization_summary.json", summary)
    update(status="complete", windows=count, predictions_sha256=st.sha256(predictions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "checkpoint", "output", "link-digest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=policy["folds"], required=True)
    parser.add_argument("--seed", type=int, choices=policy["seeds"], required=True)
    parser.add_argument("--source", choices=("fresh", "archived", "refit"), default="fresh")
    parser.add_argument("--source-report", type=Path)
    parser.add_argument("--source-replay", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    guard_cli(args)
    run_private(
        run,
        args.cohort,
        args.checkpoint,
        args.fold,
        args.seed,
        args.output,
        args.verify_only,
        link_digest=args.link_digest,
        source_name=args.source,
        source_report=args.source_report,
        source_replay=args.source_replay,
    )
