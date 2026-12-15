"""Small CPU integration test for the full RingHyTiFNet model.

No participant data or trained weights are read. This uses a random initializer,
one artificial split and a reduced optimization budget. All numerical checks
below concern software behavior only. Run with python -B examples/synthetic_pipeline.py.
"""

import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch

REPRODUCTION = Path(__file__).resolve().parents[1] / "reproduction"
sys.path[:0] = [str(REPRODUCTION / "core"), str(REPRODUCTION)]
from isolation import external, require_safe_runtime
import train_static as training


SEED = 2718
CPU = torch.device("cpu")
STAGES = ("carry", "direct", "pooled", "personal")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def fixture(folder):
    """Two calibration windows, then two later groups of unequal size."""
    folder.mkdir()
    rng = np.random.default_rng(SEED)
    ids = ["toy_" + letter for letter in "ABCDE"]
    records = []
    for i, name in enumerate(ids):
        path = folder / (name + ".npz")
        # Separate windows with synthetic 100 Hz traces and two harmonics.
        time = np.arange(1000) / 100
        rates = 64 + i + np.array([0, 1, 4, 5, -2])
        phase = 2 * np.pi * (rates[:, None] / 60) * time + rng.random((5, 1))
        ppg = 0.02 * (np.sin(phase) + 0.25 * np.sin(2 * phase) + rng.normal(0, 0.02, phase.shape))
        bp = np.array([[112, 72], [112, 72], [120, 76], [120, 76], [108, 70]], float) + i
        np.savez(
            path,
            ppg=ppg.astype(np.float32),
            bp=bp,
            hr=rates,
            grade=np.ones(5),
            di=np.tile([30 + i, 170, 65, 65 / 1.7**2, i % 2, 1 - i % 2], (5, 1)),
            window_id=np.arange(5),
            timestamp=[1, 1, 2, 2, 3],
            candidate_id=["a", "a", "b", "b", "c"],
            finger=["index"] * 5,
            position=["seated"] * 5,
        )
        records.append(
            dict(
                id=name,
                npz=path.name,
                npz_sha256=training.sha256(path),
                calibration_indices=[0, 1],
                reference_index=0,
                evaluation_indices=[2, 3, 4],
            )
        )
    split = dict(fold=0, train=ids[:2], validation=ids[2:3], test=ids[3:])
    manifest = folder / "subjects_manifest.json"
    manifest.write_text(json.dumps(dict(subjects=records, folds=[split])), encoding="utf-8")
    return training.parse_manifest(folder, manifest, 0, "reverse_time")[1:]


def check_update(base, fitted):
    """Both fitting routines leave the last clipped gradient on each active tensor."""
    original = dict(base.named_parameters())
    active = [(name, p) for name, p in fitted.named_parameters() if p.requires_grad]
    gradients = [p.grad for _, p in active if p.grad is not None]
    check(gradients and all(torch.isfinite(g).all() for g in gradients), "Invalid gradient")
    check(any(torch.count_nonzero(g) for g in gradients), "No gradient signal")
    check(any(not torch.equal(p, original[k]) for k, p in active), "No selected update")


def evaluate(subject, store, source, pooled, policy):
    record = store.records[subject]
    future = record["evaluation_indices"]
    data = store.get(subject)
    ref = data["bp"][record["reference_index"]]
    personal, trace = training.personalized(pooled, subject, store, CPU, policy)
    check(trace["calibration_windows"] == 2 and trace["epochs_run"] == 2, "Personal budget")
    check_update(pooled, personal)
    check(trace["frozen_tensors_verified"] > 0, "Missing frozen-state audit")

    predictions = [np.tile(ref, (len(future), 1))]
    for model in (source, pooled, personal):
        predictions.append(training.predict(model, subject, future, store, CPU))
    values = np.stack(predictions, axis=1)
    check(values.shape == (3, len(STAGES), 2) and np.isfinite(values).all(), "Predictions")

    # Average windows before taking the absolute error for a measurement group.
    group_ids = data["candidate_id"][future]
    errors = []
    for group in np.unique(group_ids):
        rows = group_ids == group
        truth = data["bp"][future][rows]
        check(np.all(truth == truth[0]), "Group label conflict")
        errors.append(abs(values[rows].mean(axis=0) - truth[0]))
    return np.mean(errors, axis=0)


def exercise(folder, synthetic_ema=None):
    folder = external(folder)
    split, store = fixture(folder / "fixture")
    policy = dict(training.POLICY, pooled_max_epochs=2, personal_max_epochs=2)
    source = training.build_model().to(CPU).eval()
    if synthetic_ema is not None:
        source.load_state_dict(synthetic_ema, strict=True)
    initial = training.full.state_digest(source)
    pooled, selection = training.train_pooled(
        source,
        split,
        store,
        CPU,
        folder / "fit",
        SEED,
        lambda **kwargs: None,
        policy,
    )
    check(selection["training_windows"] == 4 and selection["epochs_run"] == 2, "Pooled budget")
    check(training.full.state_digest(source) == initial, "Initializer mutated")
    check_update(source, pooled)
    check(not set(split["test"]) & (store.allowed | set(store.cache)), "Early test access")
    pooled_state = training.full.state_digest(pooled)
    store.allowed.update(split["test"])
    loss = np.stack([evaluate(s, store, source, pooled, policy) for s in split["test"]])
    check(training.full.state_digest(pooled) == pooled_state, "Shared state mutated")
    check(loss.shape == (2, 4, 2) and np.isfinite(loss).all(), "Missing paired errors")
    mean = loss.mean(axis=0)
    # The two later BP changes are (+8, +4) and (-4, -2), irrespective of window counts.
    np.testing.assert_allclose(mean[0], [6, 3])
    for i in range(len(STAGES)):
        for j in range(i):
            np.testing.assert_allclose((loss[:, i] - loss[:, j]).mean(axis=0), mean[i] - mean[j])
    return dict(
        check="synthetic CPU only",
        status="passed",
        initialization="random" if synthetic_ema is None else "synthetic_source_ema",
        stages=STAGES,
        train_examples=2,
        validation_examples=1,
        held_out_examples=2,
        pooled_epochs=selection["epochs_run"],
        personal_epochs_per_example=2,
        paired_contrasts_checked=6,
        outcomes=["SBP", "DBP"],
    )


def main():
    require_safe_runtime()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    # The production pooled helper creates a temporary checkpoint for selection.
    temp_root = Path(tempfile.gettempdir())
    external(temp_root / "synthetic_fit_preflight")
    with tempfile.TemporaryDirectory(prefix="synthetic_fit_", dir=temp_root) as tmp:
        result = exercise(external(tmp))
    check(not Path(tmp).exists(), "Temporary directory still exists")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
