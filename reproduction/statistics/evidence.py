"""Read-only metadata/prediction gates. No training imports or signal extraction."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from statistics_core import require

SEEDS = tuple(range(20261126, 20261131))
STATIC_MANIFEST = "5450fbddab187bebcc493862a3483cad4d56636904d62cb70d0e28ef65d897ce"
DYNAMIC_MANIFEST = "0b1bfc74ff62493eade1fabf5fedc6ea8e8470a5675a43c137143a17df54e4ea"
SOURCE = "26f4637dec60b1f68066e1ecb923bc5071da1472614bd31ce875418a79f02c7a"
STATIC_CONTRACT = "1fbdeda61a940d2894b9980651a90eeeb23597eea3b42018f011f1c88541bf0f"
HO_CONTRACT = "38e3a3cdad5d69fe45b91e5af9fe6f04c2642a617490889c58855c35ce24ce13"
DYNAMIC_PROTOCOL = "aa2d2722edee6a35946876715f7bd03a773b455ed4365f2cd5c666fa1d679f20"
NW_PROTOCOL = "7ee7429848f85bea307ec76a189104d82b074c2babef680260139f7d05e5ee9e"
METHODS = ("PDAF", "carry", "BC", "PDA", "NW_PDAF")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Evidence:
    def __init__(self):
        self.files = {}

    def record(self, path):
        path = Path(path).resolve(strict=True)
        if path not in self.files:
            self.files[path] = sha(path)
        return self.files[path]

    def read_json(self, path):
        self.record(path)
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def finish(self):
        require(
            all(sha(p) == value for p, value in self.files.items()),
            "An input file changed during analysis",
        )
        return {
            "input_files_unchanged": True,
            "files_checked": len(self.files),
            "sorted_input_hashes_sha256": canonical_sha(sorted(self.files.values())),
            "participant_filenames_or_identifiers_exported": False,
        }


def manifest(data_dir, kind, evidence):
    path = Path(data_dir) / "subjects_manifest.json"
    expected = STATIC_MANIFEST if kind == "static" else DYNAMIC_MANIFEST
    require(evidence.record(path) == expected, "Prepared manifest differs from frozen hash")
    value = evidence.read_json(path)
    people = {row["id"]: row for row in value["subjects"]}
    require(
        len(people) == len(value["subjects"]) == (184 if kind == "static" else 100),
        "Participant coverage mismatch",
    )
    folds = {row["fold"]: row for row in value["folds"]}
    require(set(folds) == set(range(5)), "Five folds required")
    all_test = []
    for fold in folds.values():
        sets = [set(fold[key]) for key in ("train", "validation", "test")]
        require(
            all(len(fold[key]) == len(s) for key, s in zip(("train", "validation", "test"), sets)),
            "Duplicate role person",
        )
        require(
            not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]),
            "Participant leakage across roles",
        )
        require(set.union(*sets) == set(people), "Fold missing participant")
        all_test.extend(fold["test"])
    require(
        len(all_test) == len(set(all_test)) == len(people) and set(all_test) == set(people),
        "Invalid OOF test coverage",
    )
    return value, people, folds


def gate_runs(root, kind, manifest_hash, folds, evidence):
    """Gate all 25 before opening any prediction CSV."""
    root = Path(root)
    expected_dirs = {f"fold{f}_seed{s}" for f in range(5) for s in SEEDS}
    actual_dirs = {
        p.name for p in (root / "models").iterdir() if p.is_dir() and p.name.startswith("fold")
    }
    require(actual_dirs == expected_dirs, "Missing or unexpected run directories")
    records = {}
    for fold in range(5):
        for seed in SEEDS:
            run = root / "models" / f"fold{fold}_seed{seed}"
            config, status = (
                evidence.read_json(run / name) for name in ("config.json", "status.json")
            )
            require(
                config["fold"] == fold
                and config["seed"] == seed
                and config["manifest_sha256"] == manifest_hash,
                "Run provenance mismatch",
            )
            require(
                status["status"] == "complete"
                and status["fold"] == fold
                and status["seed"] == seed,
                "Incomplete run or incorrect status identity",
            )
            require(
                status["test_subjects_completed"] == len(folds[fold]["test"]),
                "Incomplete test participants",
            )
            require(
                status["predictions_sha256"] == evidence.record(run / "model_predictions.csv"),
                "Changed predictions",
            )
            if kind == "ho":
                require(
                    config["contract_sha256"] == HO_CONTRACT
                    and config["prior_contract_sha256"] == STATIC_CONTRACT,
                    "HO contract changed",
                )
                require(
                    config["source_checkpoint_sha256"] == SOURCE
                    and config["personal_scope"] == "terminal_regression_heads_only",
                    "HO source or parameter scope changed",
                )
                expected_names = {
                    "bp_fc.sbp_fc_3.weight",
                    "bp_fc.sbp_fc_3.bias",
                    "bp_fc.dbp_fc_3.weight",
                    "bp_fc.dbp_fc_3.bias",
                }
                require(
                    config["updated_parameters"] == 1110
                    and set(config["trainable_parameter_names"]) == expected_names
                    and config["full_waveforms_retained"] is True,
                    "HO mask or waveform retention differs",
                )
                require(
                    config["prior_pda_reprediction_verified"]
                    and status["prior_pda_reprediction_verified"]
                    and config["prior_pda_reprediction_atol"] == 1e-5
                    and config["prior_pda_reprediction_rtol"] == 0,
                    "HO prior PDA agreement gate missing",
                )
            else:
                require(
                    config["checkpoint_sha256"] == SOURCE
                    and config["pooled_targets"] == "calibration_indices of train subjects only",
                    "Source checkpoint or label budget differs",
                )
                if kind == "static":
                    require(
                        config["contract_sha256"] == STATIC_CONTRACT,
                        "Static training contract changed",
                    )
                else:
                    require(
                        config["protocol_sha256"]
                        == (NW_PROTOCOL if kind == "nw" else DYNAMIC_PROTOCOL),
                        "Dynamic protocol changed",
                    )
                    require(config["checkpoint_key"] == "ema", "Wrong source branch")
                    if kind == "nw":
                        require(
                            config["waveform_control"] == "fusion_zero_gate",
                            "NW is not the verified fusion gate control",
                        )
            records[(fold, seed)] = (run, config, status)
    return records


def metadata(data_dir, value, people, kind, evidence):
    root = Path(data_dir).resolve(strict=True)
    output = {
        key: []
        for key in (
            "subject_id",
            "window_id",
            "truth",
            "ref",
            "timestamp",
            "candidate_id",
            "block_anchor",
        )
    }
    for person, record in sorted(people.items()):
        path = (root / record["npz"]).resolve(strict=True)
        require(
            root in path.parents and path.suffix == ".npz",
            "Prepared NPZ outside read-only input root",
        )
        require(evidence.record(path) == record["npz_sha256"], "Prepared NPZ changed")
        with np.load(path, allow_pickle=False) as archive:
            # Read only metadata/labels. Raw PPG is never extracted or exported.
            bp, ids, ts = (np.asarray(archive[k]) for k in ("bp", "window_id", "timestamp"))
            candidates = (
                np.asarray(archive["candidate_id"]).astype(str)
                if kind == "static"
                else np.full(len(bp), "")
            )
        ev = np.asarray(record["evaluation_indices"], dtype=int)
        cal = np.asarray(record["calibration_indices"], dtype=int)
        ref = int(record["reference_index"])
        n = len(bp)
        require(bp.shape == (n, 2) and ids.shape == ts.shape == (n,), "Malformed prepared arrays")
        require(
            len(ev) and len(cal) and len(set(ev)) == len(ev) and len(set(cal)) == len(cal),
            "Invalid calibration/evaluation indexes",
        )
        require(
            not set(ev) & set(cal)
            and ref in cal
            and min(ev.min(), cal.min()) >= 0
            and max(ev.max(), cal.max()) < n,
            "Calibration/evaluation overlap or out-of-range index",
        )
        require(
            len(set(ids)) == n and np.isfinite(bp).all() and np.isfinite(ts).all(),
            "Duplicate IDs or nonfinite metadata",
        )
        if kind == "static":
            require(
                set(candidates[ev]).isdisjoint(candidates[cal]) and len(set(candidates[cal])) == 1,
                "Candidate overlaps calibration and evaluation",
            )
            require(
                np.all(ts[ev] > ts[ref]) and np.all(bp[cal] == bp[ref]),
                "Invalid Static group ordering or calibration label",
            )
            anchor = 0.0
        else:
            duration = float(value["protocol"]["window_duration_raw_units"])
            width = float(value["protocol"]["calibration_duration_raw_units"])
            require(
                duration == 10000 and width == 30000 and np.all(np.diff(ts) > 0),
                "Unexpected Dynamic timing metadata",
            )
            anchor = float(ts.min() + width)
            require(
                np.all(ts[cal] + duration <= anchor) and np.all(ts[ev] >= anchor),
                "Dynamic calibration overlaps evaluation",
            )
        fields = (
            np.repeat(person, len(ev)),
            ids[ev],
            bp[ev].astype(float),
            np.repeat(bp[ref][None], len(ev), axis=0).astype(float),
            ts[ev],
            candidates[ev],
            np.repeat(anchor, len(ev)),
        )
        for key, field in zip(output, fields):
            output[key].append(field)
    data = {key: np.concatenate(values, axis=0) for key, values in output.items()}
    require(
        len(data["truth"]) == (4368 if kind == "static" else 15203),
        "Unexpected evaluation-window count",
    )
    if kind == "static":
        require(
            len(set(zip(data["subject_id"], data["candidate_id"]))) == 663,
            "Unexpected Static candidate count",
        )
    return data


def read_predictions(path, data, participants, columns, evidence):
    evidence.record(path)
    ix = np.flatnonzero(np.isin(data["subject_id"], participants))
    key_to_row = {(str(data["subject_id"][i]), int(data["window_id"][i])): i for i in ix}
    require(len(key_to_row) == len(ix), "Duplicate expected prediction key")
    result = {method: np.empty((len(ix), 2), dtype=float) for method in columns}
    local = {i: j for j, i in enumerate(ix)}
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["subject_id"], int(row["window_id"]))
            require(key in key_to_row and key not in seen, "Duplicate or unexpected CSV test key")
            seen.add(key)
            index = key_to_row[key]
            j = local[index]
            truth = np.asarray([float(row[k]) for k in ("sbp", "dbp")])
            ref = np.asarray([float(row[k]) for k in ("ref_sbp", "ref_dbp")])
            require(
                np.allclose(truth, data["truth"][index], atol=1e-6, rtol=0)
                and np.allclose(ref, data["ref"][index], atol=1e-6, rtol=0),
                "CSV truth/reference differs from prepared data",
            )
            for method, prefix in columns.items():
                result[method][j] = [float(row[prefix + "_sbp"]), float(row[prefix + "_dbp"])]
    require(seen == set(key_to_row), "CSV misses expected held-out rows")
    require(all(np.isfinite(a).all() for a in result.values()), "Nonfinite model predictions")
    return ix, result


def load_dataset(data_dir, model_root, other_root, kind, evidence):
    value, people, folds = manifest(data_dir, kind, evidence)
    expected = STATIC_MANIFEST if kind == "static" else DYNAMIC_MANIFEST
    models = gate_runs(model_root, kind, expected, folds, evidence)
    others = gate_runs(other_root, "ho" if kind == "static" else "nw", expected, folds, evidence)
    # Every source run is complete before any model CSV numerical value is read.
    if kind == "static":
        for key, (_, config, _) in others.items():
            run, _, _ = models[key]
            require(
                config["prior_config_sha256"] == evidence.record(run / "config.json"),
                "HO prior configuration is not this full run",
            )
            require(
                config["prior_status_sha256"] == evidence.record(run / "status.json"),
                "HO prior completion binding changed",
            )
            require(
                config["prior_selection_sha256"]
                == evidence.record(run / "full_pooled" / "pooled_selection.json"),
                "HO selection binding changed",
            )
            selection = evidence.read_json(run / "full_pooled" / "pooled_selection.json")
            require(
                config["prior_pooled_state_sha256"] == selection["selected_state_sha256"],
                "HO inherited a different pooled state",
            )
    data = metadata(data_dir, value, people, kind, evidence)
    methods = METHODS + (("HO_F",) if kind == "static" else ())
    predictions = []
    for seed in SEEDS:
        full = {m: np.empty_like(data["truth"]) for m in methods}
        covered = np.zeros(len(data["truth"]), dtype=int)
        for fold in range(5):
            columns = {"PDAF": "PDAF", "PDA": "PDA", "BC": "BC"}
            if kind == "static":
                columns["NW_PDAF"] = "NW_PDAF"
            path, config, status = models[(fold, seed)]
            ix, loaded = read_predictions(
                path / "model_predictions.csv", data, folds[fold]["test"], columns, evidence
            )
            require(status["prediction_rows"] == len(ix), "Model status row count differs from CSV")
            for method, array in loaded.items():
                full[method][ix] = array
            other_path, _, other_status = others[(fold, seed)]
            column = {"HO_F": "HO_F"} if kind == "static" else {"NW_PDAF": "PDAF"}
            ix_other, other = read_predictions(
                other_path / "model_predictions.csv", data, folds[fold]["test"], column, evidence
            )
            require(
                np.array_equal(ix, ix_other) and other_status["prediction_rows"] == len(ix),
                "Comparator test coverage differs",
            )
            for method, array in other.items():
                full[method][ix] = array
            full["carry"][ix] = data["ref"][ix]
            covered[ix] += 1
        require(np.all(covered == 1), "Each evaluation window must occur exactly once in OOF")
        predictions.append(full)
    return (
        data,
        predictions,
        {
            "manifest_sha256": expected,
            "source_checkpoint_sha256": SOURCE,
            "folds": list(range(5)),
            "seeds": list(SEEDS),
            "runs_per_configuration": 25,
            "participants": len(people),
            "source_windows": len(data["truth"]),
            "methods": list(methods),
            "source_models_retrained": False,
            "carry_definition": "Frozen first calibration BP pair, constructed directly from the verified manifest reference",
            "other_configuration": "terminal_heads_1110_parameter_F"
            if kind == "static"
            else "waveform_fusion_zero_gate",
            "dataset_protocol": value["protocol"],
        },
    )
