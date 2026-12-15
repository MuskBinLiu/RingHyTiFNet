"""Read-only architecture-state and selection audit; no signal reads or forwards."""

import math
from pathlib import Path


def need(ok, message):
    if not ok:
        raise ValueError(message)


def near(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)


def replay_selection(history, score_key, maximum, patience):
    need(1 < len(history) <= maximum + 1, "Invalid training history length")
    need(
        [row["epoch"] for row in history] == list(range(len(history))),
        "Epoch0/gap/duplicate in history",
    )
    scores = [float(row[score_key]) for row in history]
    need(all(math.isfinite(x) for x in scores), "Nonfinite selection score")
    best, chosen, stale = scores[0], 0, 0
    for index, score in enumerate(scores[1:], 1):
        need(stale < patience, "Training continued beyond the first early-stop trigger")
        if score < best:
            best, chosen, stale = score, index, 0
        else:
            stale += 1
    need(stale == patience or len(scores) - 1 == maximum, "Training stopped before patience/cap")
    return {
        "epochs_run": len(scores) - 1,
        "best_epoch": chosen,
        "best_score": best,
        "initial_score": scores[0],
        "at_cap": len(scores) - 1 == maximum,
        "epoch0_selected": chosen == 0,
    }


def read_state(path, expected_hash, schema, evidence, torch):
    need(evidence.record(path) == expected_hash, "State file hash differs")
    state = torch.load(path, map_location="cpu", weights_only=True)
    need(isinstance(state, dict) and set(state) == set(schema), "State tensor names differ")
    for key, value in state.items():
        shape, dtype = schema[key]
        need(
            isinstance(value, torch.Tensor)
            and tuple(value.shape) == shape
            and value.dtype == dtype,
            "State tensor shape/type differs",
        )
        need(torch.isfinite(value).all().item(), "Nonfinite state tensor")
    return state


def audit_run(
    folder, config, status, split, records, model, evidence, torch, configure_personal, state_digest
):
    """Model is independently constructed and strictly loaded with actual initializer."""
    folder = Path(folder).resolve(strict=True)
    initial_path = folder / "initial_state.pt"
    schema = {key: (tuple(value.shape), value.dtype) for key, value in model.state_dict().items()}
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    need(
        sum(p.numel() for p in parameters.values()) == config["total_parameters"],
        "Independent total parameter count differs",
    )
    configure_personal(model)
    mask = {name for name, p in model.named_parameters() if p.requires_grad}
    shapes = {name: list(parameters[name].shape) for name in mask}
    need(
        shapes == config["personal_parameter_shapes"]
        and sum(parameters[name].numel() for name in mask) == config["personal_updated_parameters"],
        "Independent personal mask/count differs",
    )
    initial = read_state(initial_path, config["initial_state_sha256"], schema, evidence, torch)
    need(state_digest(model) == config["initial_state_digest"], "Initial tensor digest differs")
    need(
        status["initial_state_sha256"] == config["initial_state_sha256"],
        "Initial status binding differs",
    )
    selected = evidence.read_json(folder / "pooled/pooled_selection.json")
    history = evidence.read_json(folder / "pooled/pooled_training_history.json")
    replay = replay_selection(history, "validation_subject_balanced_mae", 200, 3)
    need(
        selected["epoch0_eligible"] is True
        and selected["test_labels_opened_before_selection"] is False,
        "Pooled selection leakage or epoch0 gate",
    )
    need(
        selected["best_epoch"] == replay["best_epoch"]
        and selected["epochs_run"] == replay["epochs_run"]
        and near(selected["initial_validation_subject_balanced_mae"], replay["initial_score"])
        and near(selected["best_validation_subject_balanced_mae"], replay["best_score"]),
        "Pooled selection/history mismatch",
    )
    budget = sum(len(records[person]["calibration_indices"]) for person in split["train"])
    need(
        selected["training_windows"] == config["training_windows"] == budget
        and selected["training_participants"] == len(split["train"]),
        "Pooled label budget differs",
    )
    need(
        set(selected["trainable_parameter_names"]) == set(parameters)
        and len(selected["trainable_parameter_names"]) == len(parameters)
        and selected["updated_parameters"] == config["total_parameters"],
        "Pooled parameter mask differs",
    )
    for row in history:
        scores = row["validation_sbp_dbp_mae"]
        need(
            len(scores) == 2
            and all(math.isfinite(v) and v >= 0 for v in scores)
            and near(sum(scores) / 2, row["validation_subject_balanced_mae"]),
            "Pooled validation outcome average mismatch",
        )
    pooled_sha = selected["selected_state_sha256"]
    need(status["pooled_state_sha256"] == pooled_sha, "Pooled status binding differs")
    pooled = read_state(
        folder / "pooled/pooled_selected_state.pt", pooled_sha, schema, evidence, torch
    )
    need(
        all(torch.equal(initial[name], pooled[name]) for name in buffers),
        "Pooled normalization buffer changed",
    )
    if replay["best_epoch"] == 0:
        need(
            all(torch.equal(initial[name], pooled[name]) for name in schema),
            "Selected pooled epoch0 differs from initializer",
        )
    traces = evidence.read_json(folder / "personalization_history.json")
    expected = {
        (person, method) for person in split["test"] for method in ("INITIAL_F", "POOLED_F")
    }
    need(len(traces) == len(expected) == status["personal_traces"], "Missing personal traces")
    seen = set()
    files = set()
    rollup = []
    overlay_schema = {name: schema[name] for name in mask}
    for trace in traces:
        key = (trace["subject_id"], trace["method"])
        need(
            key in expected
            and key not in seen
            and trace["configuration"] == config["configuration"],
            "Duplicate/wrong personal trace",
        )
        seen.add(key)
        person, method = key
        need(
            trace["calibration_windows"] == len(records[person]["calibration_indices"]),
            "Personal calibration budget differs",
        )
        need(
            set(trace["trainable_parameter_names"]) == mask
            and len(trace["trainable_parameter_names"]) == len(mask)
            and trace["updated_parameters"] == config["personal_updated_parameters"],
            "Personal trace mask differs",
        )
        # TCN legitimately has no frozen state tensors; exact zero is allowed.
        need(
            trace["frozen_tensors_verified"] == len(schema) - len(mask),
            "Frozen-state verification count differs",
        )
        chosen = replay_selection(trace["history"], "post_update_objective", 100, 3)
        need(
            trace["best_epoch"] == chosen["best_epoch"]
            and trace["epochs_run"] == chosen["epochs_run"]
            and near(trace["initial_calibration_objective"], chosen["initial_score"])
            and near(trace["best_calibration_objective"], chosen["best_score"]),
            "Personal selection/history mismatch",
        )
        for row in trace["history"]:
            need(
                math.isfinite(row["post_update_huber"]) and row["post_update_huber"] >= 0,
                "Invalid personal Huber score",
            )
        need(
            near(trace["initial_calibration_huber"], trace["history"][0]["post_update_huber"])
            and near(
                trace["best_calibration_huber"],
                trace["history"][chosen["best_epoch"]]["post_update_huber"],
            ),
            "Personal Huber history mismatch",
        )
        base, base_sha = (
            (initial, config["initial_state_sha256"])
            if method == "INITIAL_F"
            else (pooled, pooled_sha)
        )
        need(
            trace["base_checkpoint_sha256"] == base_sha
            and trace["checkpoint_kind"] == "trainable tensor overlay on specified base",
            "Personal base-state binding differs",
        )
        relative = f"personal_states/{person}_{method}.pt"
        need(trace["personal_state_file"] == relative, "Unexpected personal state location")
        path = (folder / relative).resolve(strict=True)
        need(folder in path.parents, "Personal state escaped its run root")
        files.add(path.name)
        overlay = read_state(path, trace["personal_state_sha256"], overlay_schema, evidence, torch)
        if chosen["best_epoch"] == 0:
            need(
                all(torch.equal(overlay[name], base[name]) for name in mask),
                "Selected personal epoch0 differs from base",
            )
        rollup.append(
            {
                "method": method,
                "epochs_run": chosen["epochs_run"],
                "best_epoch": chosen["best_epoch"],
                "at_cap": chosen["at_cap"],
                "epoch0_selected": chosen["epoch0_selected"],
                "updated_parameters": config["personal_updated_parameters"],
            }
        )
        del overlay
    need(
        seen == expected
        and {path.name for path in (folder / "personal_states").iterdir()} == files,
        "Missing/extra personal state files",
    )
    need(
        evidence.read_json(folder / "input_npz_hashes.json")
        == {key: row["npz_sha256"] for key, row in records.items()},
        "Actual opened NPZ set/hash differs from all184 participants",
    )
    return {
        "configuration": config["configuration"],
        "fold": config["fold"],
        "seed": config["seed"],
        "pooled": replay,
        "personal": rollup,
        "initial_tensor_digest": config["initial_state_digest"],
        "total_parameters": config["total_parameters"],
        "personal_updated_parameters": config["personal_updated_parameters"],
        "state_tensors": len(schema),
        "personal_tensor_count": len(mask),
        "frozen_tensor_count": len(schema) - len(mask),
    }
