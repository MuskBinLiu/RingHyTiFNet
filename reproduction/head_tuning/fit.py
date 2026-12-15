"""Fit the 1,110 terminal regression parameters from a selected pooled Static CNN."""

import csv

import numpy as np

from terminal import POLICY, ROOT, cli, contained, external, inputs, pooled_state, sha
from personalization import train_heads_only as heads
from compare_methods import _fit


def evaluate(base, split, store, device, baseline, output):
    """Replay pooled estimates before each independent calibration-only update."""
    assert not store.cache
    store.allowed = set(split["test"])
    with baseline.open(encoding="utf-8-sig", newline="") as stream:
        reference = {}
        for row in csv.DictReader(stream):
            key = row["id"], int(row["window"])
            assert key not in reference
            reference[key] = [float(row["pooled_SBP"]), float(row["pooled_DBP"])]
    history, count, largest = [], 0, 0.0
    predictions = output / "model_predictions.csv"
    with predictions.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["subject_id", "window_id", "sbp", "dbp", "ref_sbp", "ref_dbp", "HO_F_sbp", "HO_F_dbp"]
        )
        for subject in split["test"]:
            record = store.records[subject]
            indices = record["evaluation_indices"]
            arrays = store.get(subject)
            ref = arrays["bp"][record["reference_index"]]
            windows = [int(arrays["window_id"][i]) for i in indices]
            expected = [reference.pop((subject, n)) for n in windows]
            prior = heads.predict(base, subject, indices, store, device)
            difference = float(np.max(abs(prior - expected)))
            assert 0 <= difference <= heads.PDA_ATOL
            largest = max(largest, difference)
            model, trace = heads.personalized(base, subject, store, device, expected_count=1110)
            history.append(trace)
            pred = heads.predict(model, subject, indices, store, device)
            assert pred.shape == (len(indices), 2) and np.isfinite(pred).all()
            for n, i, bp in zip(windows, indices, pred):
                writer.writerow([subject, n, *arrays["bp"][i], *ref, *map(float, bp)])
                count += 1
            del model
    assert not reference and set(store.cache) == set(split["test"])
    heads.write_json(output / "personalization_history.json", history)
    return dict(
        prediction_rows=count,
        predictions_sha256=sha(predictions),
        max_pooled_replay_difference=largest,
    )


def fit(cohort, link_digest, results, output, fold, seed, verify_only=False):
    """Fit one fold/seed from its existing VitalDB-only CNN pooled selection."""
    inputs(cohort, link_digest, results, output)
    cohort, output = external(cohort), external(output)
    assert fold in POLICY["folds"] and seed in POLICY["seeds"]
    state, digest = pooled_state(results, fold, seed)
    predictions, portable = _fit(results, "fresh", fold, seed, legacy=True)
    assert portable and heads.POLICY == POLICY["training_policy"]
    rt = heads.load_runtime(ROOT / "core")
    torch = rt.torch
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cpu" if verify_only else "cuda:0")
    if not verify_only:
        torch.cuda.manual_seed_all(seed)
    manifest = contained(cohort, "subjects_manifest.json")
    _, split, store = rt.st.parse_manifest(cohort, manifest, fold, "reverse_time")
    base = rt.st.build_model()
    base.load_state_dict(torch.load(state, map_location="cpu", weights_only=True), strict=True)
    base = base.to(device).eval()
    output.mkdir(parents=True, exist_ok=False)
    if verify_only:
        proof = heads.verify_training_subject(base, split["train"][0], store, device)
        assert proof["status"] == "passed" and not set(split["test"]) & set(store.cache)
        heads.write_json(output / "verification.json", proof)
        return
    original = rt.full.state_digest(base)
    info = evaluate(base, split, store, device, predictions, output)
    assert original == rt.full.state_digest(base)
    assert sha(manifest) == POLICY["manifest"] and sha(state) == digest
    assert all(
        sha(contained(cohort, store.records[s]["npz"])) == h for s, h in store.hashes.items()
    )
    status = dict(
        status="complete",
        fold=fold,
        seed=seed,
        manifest_sha256=POLICY["manifest"],
        checkpoint_sha256=digest,
        **info,
    )
    heads.write_json(output / "status.json", status)


if __name__ == "__main__":
    cli(fit, scoring=False)
