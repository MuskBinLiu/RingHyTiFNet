"""Prepare ordered VitalDB source pairs from locally supplied, trusted study inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import external, guard_cli, require_safe_runtime

ROLES = {"train": "train_subjects", "val": "val_subjects", "test": "test_subjects"}
REFERENCE_SEED = 42
REFERENCE = json.loads(Path(__file__).with_name("reference.json").read_text(encoding="utf-8"))


def run_cli(main):
    """Keep case filenames and clinical values out of shared console logs."""
    require_safe_runtime()
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"VitalDB {type(exc).__name__}. Check paths outside the repository, input schema, "
            "study signatures and runtime. Detailed exceptions remain local to "
            "direct Python calls to protect private inputs."
        ) from None


def source_args(parser):
    """Use the exact external paths checked by the path policy for all I/O."""
    args = parser.parse_args()
    guard_cli(args)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, external(value))
    return args


def member(directory, name):
    """Resolve a single case or cache file without following external links."""
    directory = external(directory)
    candidate = directory / name
    if candidate.parent != directory or candidate.is_symlink():
        raise ValueError("Expected a regular file directly in the input directory")
    resolved = external(candidate)
    if resolved.parent != directory:
        raise ValueError("Unsafe data file path")
    return resolved


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = external(path)
    text = json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text + "\n")
    os.replace(tmp.name, path)


def build_role(cache, role, files, clinical, data_dir):
    require_safe_runtime()
    cache, data_dir = external(cache), external(data_dir)
    if role not in ROLES:
        raise ValueError("Unknown split role")
    waves = member(cache, role + "_ppg.f32")
    values = []
    ids = []
    pairs = []
    samples = 0
    cases = 0
    totals = {
        "SQA_candidate_rows": 0,
        "target_rows_missing_original_fields": 0,
        "permuted_reference_rows_missing_required_fields": 0,
        "pairs_removed_by_original_dropna": 0,
        "pairs_after_source_loader": 0,
        "target_and_reference_indices_matching_source_loader": 0,
        "candidates_with_nonfinite_waveform": 0,
        "candidates_with_nonfinite_scalar_by_field": dict.fromkeys(
            ["sbp", "dbp", "hr", "grade"], 0
        ),
        "usable_pairs_with_nonfinite_actual_inputs": 0,
        "references_used_with_missing_own_hr": 0,
        "cases_below_five_eligible": 0,
    }
    with waves.open("xb") as dest:
        for rel in files:
            if rel.name != str(rel) or rel.suffix != ".pkl":
                raise ValueError("Unexpected fixed-split member")
            frame = pd.read_pickle(member(data_dir, rel))
            filtered = frame.loc[frame["signal_quality_10s"] < 1].reset_index(drop=True)
            count = len(filtered)
            if not count:
                raise ValueError("No eligible row for reference sampling")
            totals["cases_below_five_eligible"] += int(count < 5)
            totals["SQA_candidate_rows"] += count
            case_ids = filtered["subject_id"].astype("int64").to_numpy()
            (case_id,) = np.unique(case_ids)
            row = clinical.loc[int(case_id)]
            age = 90 if str(row.age) == ">89" else int(float(row.age))
            di = np.array(
                [age, row.height, row.weight, row.bmi, int(row.sex == "M"), int(row.sex == "F")],
                dtype="float32",
            )
            if row.sex not in ("M", "F") or not np.isfinite(di).all():
                raise ValueError("Invalid demographics")
            # The source loader overwrites these clinical columns before joining the permuted reference.
            filtered = filtered.assign(
                age=age, gender=row.sex, height=row.height, weight=row.weight, BMI=row.bmi
            )
            # Store each actual PPG once, exactly in prepared-file order.
            ppg = np.stack(filtered.ppg_filter_norm).astype("<f4")
            if ppg.shape != (count, 1000):
                raise ValueError("Incompatible candidate waveform shape")
            wave_ok = np.isfinite(ppg).all(axis=1)
            totals["candidates_with_nonfinite_waveform"] += int((~wave_ok).sum())
            ppg.tofile(dest)
            val = np.column_stack(
                [
                    filtered.sbp_median,
                    filtered.dbp_median,
                    filtered.ppg_hr,
                    filtered.bp_level,
                    np.broadcast_to(di, (count, 6)),
                ]
            ).astype("<f4")
            for col, key in enumerate(("sbp", "dbp", "hr", "grade")):
                totals["candidates_with_nonfinite_scalar_by_field"][key] += int(
                    (~np.isfinite(val[:, col])).sum()
                )
            values.append(val)
            ids.append(np.column_stack((case_ids, filtered.window_id.astype("int64"))))
            ref_cols = ["ppg_filter_norm", "sbp_median", "dbp_median", "bp_level", "window_id"]
            if role == "train":
                # Use the eligible source order, including every candidate when forming the permutation.
                shuffled = filtered[ref_cols].sample(frac=1.0, random_state=REFERENCE_SEED)
                permutation = shuffled.index.to_numpy()
                target_ok = filtered.notna().all(axis=1).to_numpy()
                ref_ok = shuffled.notna().all(axis=1).to_numpy()
                target = np.flatnonzero(target_ok & ref_ok)
                ref = permutation[target]
                totals["target_rows_missing_original_fields"] += int((~target_ok).sum())
                totals["permuted_reference_rows_missing_required_fields"] += int((~ref_ok).sum())
                totals["pairs_removed_by_original_dropna"] += count - len(target)
                # Independent check against the source concatenation and whole-row dropna.
                ref_copy = shuffled.reset_index(drop=True).rename(
                    columns=dict(
                        zip(
                            ref_cols,
                            [
                                "cal_ppg_filter_norm",
                                "cal_SBP",
                                "cal_DBP",
                                "cal_bp_level",
                                "cal_window_id",
                            ],
                        )
                    )
                )
                joined = pd.concat([filtered, ref_copy], axis=1).dropna()
                if not np.array_equal(target, joined.index.to_numpy()) or not np.array_equal(
                    filtered.window_id.to_numpy()[ref], joined.cal_window_id.to_numpy()
                ):
                    raise ValueError(
                        "Training pair indices differ from original full-row concat/dropna"
                    )
            else:
                # Preserve the exact source pandas tail semantics, including files shorter than five.
                target = filtered.tail(count - 5).index.to_numpy()
                rowref = filtered.head(5).sample(n=1, random_state=REFERENCE_SEED)
                ref = np.full(len(target), rowref.index[0], dtype="int64")
                targetcheck = filtered.tail(count - 5).window_id.to_numpy()
                if (
                    not np.array_equal(filtered.window_id.to_numpy()[target], targetcheck)
                    or not (filtered.window_id.to_numpy()[ref] == rowref.window_id.iloc[0]).all()
                ):
                    raise ValueError(
                        "Held-out pairing differs from original calibration-window selection"
                    )
            # Only these features reach the model or its target loss. A reference HR never does.
            use_target = (
                wave_ok[target]
                & np.isfinite(val[target, :3]).all(axis=1)
                & np.isfinite(val[target, 4:]).all(axis=1)
            )
            use_reference = (
                wave_ok[ref] & np.isfinite(val[ref, :2]).all(axis=1) & np.isfinite(val[ref, 3])
            )
            if not (use_target & use_reference).all():
                failed = [int((~use_target).sum()), int((~use_reference).sum())]
                raise ValueError(
                    f"Nonfinite fields in actual {role} target/reference pairs: {failed}"
                )
            totals["references_used_with_missing_own_hr"] += int((~np.isfinite(val[ref, 2])).sum())
            totals["pairs_after_source_loader"] += len(target)
            totals["target_and_reference_indices_matching_source_loader"] += len(target)
            pairs.append((np.column_stack((target, ref)) + samples).astype("<i8"))
            samples += count
            cases += 1
    arrays = {
        "values": np.concatenate(values),
        "ids": np.concatenate(ids).astype("<i8"),
        "pairs": np.concatenate(pairs),
    }
    for name, value in arrays.items():
        with member(cache, role + "_" + name + ".npy").open("xb") as dest:
            np.save(dest, value, allow_pickle=False)
    assert len(arrays["ids"]) == samples and len(arrays["values"]) == samples
    return {
        "cases": cases,
        "windows_including_calibration": samples,
        "pairs": len(arrays["pairs"]),
        "source_loader_pair_audit": totals,
        "sha256": {
            name: digest(member(cache, name))
            for name in REFERENCE["prepared_file_sha256"]
            if name.startswith(role + "_")
        },
    }


def fingerprint(hashes):
    raw = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def verify_cache(cache, allow_synthetic=False):
    require_safe_runtime()
    cache = external(cache)
    meta = json.loads(member(cache, "manifest.json").read_text(encoding="utf-8"))
    hashes = {name: digest(member(cache, name)) for name in REFERENCE["prepared_file_sha256"]}
    for role in ROLES:
        recorded = meta["roles"][role]["sha256"]
        if any(recorded.get(k) != v for k, v in hashes.items() if k.startswith(role + "_")):
            raise ValueError("Cache files differ from their preparation manifest")
    matches = hashes == REFERENCE["prepared_file_sha256"]
    if not allow_synthetic and (not matches or meta["synthetic"]):
        raise ValueError("The supplied inputs do not match the audited source pairs")
    return meta, matches, fingerprint(hashes)


def prepare(data_dir, clinical_file, split, output, synthetic=False):
    require_safe_runtime()
    data_dir, clinical_file, split, output = map(external, (data_dir, clinical_file, split, output))
    if data_dir in output.parents:
        raise ValueError("Keep the output cache outside the case directory")
    if output.exists():
        raise FileExistsError("Choose an unused cache destination")
    split_data = json.loads(split.read_text(encoding="utf-8"))["split"]
    files = {role: [Path(s) for s in split_data[role_key]] for role, role_key in ROLES.items()}
    flat = [f for members in files.values() for f in members]
    if not all(files.values()) or len({str(p).casefold() for p in flat}) != len(flat):
        raise ValueError("Provide three nonempty, disjoint lists of case files")
    clinical = pd.read_csv(clinical_file).set_index("caseid", verify_integrity=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        cache = Path(temp) / "cache"
        cache.mkdir(mode=0o700)
        meta = {
            "reference_seed": REFERENCE_SEED,
            "split_sha256": digest(split),
            "synthetic": synthetic,
            "roles": {},
        }
        for role, members in files.items():
            meta["roles"][role] = build_role(cache, role, members, clinical, data_dir)
        atomic_json(cache / "manifest.json", meta)
        verify_cache(cache, allow_synthetic=synthetic)
        cache.rename(output)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--clinical", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = source_args(parser)
    prepare(args.data_dir, args.clinical, args.split, args.output)


if __name__ == "__main__":
    run_cli(main)
