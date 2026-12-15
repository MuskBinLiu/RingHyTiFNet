"""Rebuild the registered Static cohort from controlled Parquet and screening records."""

import argparse
from collections import Counter, defaultdict
import hashlib
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import external, guard_cli, require_safe_runtime
from study import (
    check_cohort,
    contained,
    expected_link_digest,
    protocol_manifest,
    safe_alias,
    run_private,
)


def screen(source, prepared):
    require_safe_runtime()
    source, prepared = external(source), external(prepared)
    import pyarrow.parquet as pq

    mapping = json.loads(contained(prepared, "source_mapping_private.json").read_bytes())
    decisions = json.loads(contained(prepared, "window_decisions_private.json").read_bytes())
    aliases = {str(x["subject_id"]): safe_alias(k) for k, x in mapping.items()}
    rows = {}
    groups = defaultdict(dict)
    buckets = defaultdict(list)
    h = sha256()
    for f in sorted(source.glob("*.parquet")):
        f = contained(source, f.name)
        h.update(sha256(f.read_bytes()).hexdigest().encode())
        df = pq.read_table(
            f,
            columns=[
                "subject_id",
                "window_id",
                "timestamps",
                "finger",
                "sbp",
                "dbp",
                "sbp_fix",
                "dbp_fix",
                "ppg",
                "ppg_filter_norm",
            ],
        ).to_pandas()
        for r in df.itertuples(index=False):
            a = aliases[str(r.subject_id)]
            key = (a, int(r.window_id))
            ts = int(r.timestamps)
            rows[key] = (ts, str(r.finger), (r.sbp, r.dbp), (r.sbp_fix, r.dbp_fix))
            groups[a].setdefault(ts, []).append(key)
            for typ, field in [
                ("raw", np.asarray(r.ppg, "<f8")),
                ("model", np.asarray(r.ppg_filter_norm, "<f4")),
            ]:
                for half in (field[:500], field[500:]):
                    if np.ptp(half) > 0:
                        buckets[(typ, sha256(half.tobytes()).digest())].append(key)
    assert h.hexdigest() == "03df31b4db3e08fb01405a26f0bba28f1ec171bfde4755491eadadb3483d2050"
    cross = set()
    within = set()
    crosspairs = set()
    wpairs = set()
    for (typ, _), keys in buckets.items():
        for a, b in combinations(keys, 2):
            if a[0] != b[0]:
                cross.update([a, b])
                crosspairs.add(tuple(sorted([a, b])))
            elif typ == "raw" and rows[a][0] != rows[b][0] and rows[a][1] == rows[b][1]:
                within.update([a, b])
                wpairs.add(tuple(sorted([a, b])))
    assert len(rows) == 5815 and len(groups) == 187 and len(crosspairs) == 64
    flags = {(a, int(d["window_id"])): set(d["reasons"]) for a, v in decisions.items() for d in v}
    assert set(flags) == set(rows)
    return SimpleNamespace(
        source=source,
        prepared=prepared,
        mapping=mapping,
        decisions=decisions,
        aliases=aliases,
        groups=groups,
        rows=rows,
        cross=cross,
        within=within,
        crosspairs=crosspairs,
        flags=flags,
        h=h,
    )


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pack_subject(frame, selection, output):
    output = external(output)
    rows = selection["cal"] + selection["ev"]
    current = frame.loc[rows]
    hr = current.ppg_hr.to_numpy(dtype=np.float64)
    height = current.height.to_numpy(dtype=np.float64)
    weight = current.weight.to_numpy(dtype=np.float64)
    bmi = weight / (height / 100.0) ** 2
    gender = np.asarray([[1.0, 0.0] if v == "M" else [0.0, 1.0] for v in current.gender])
    di = np.column_stack([current.age.to_numpy(dtype=float), height, weight, bmi, gender])
    reference_grade = float(frame.at[selection["reference"], "bp_level"])
    arrays = {
        "ppg": np.stack(current.ppg_filter_norm.to_numpy()).astype(np.float32),
        "bp": current[["sbp_fix", "dbp_fix"]].to_numpy(dtype=np.float64),
        "raw_bp": current[["sbp", "dbp"]].to_numpy(dtype=np.float64),
        "hr": hr,
        "di": di,
        "grade": np.full(len(rows), reference_grade, dtype=np.float64),
        "window_id": current.window_id.to_numpy(dtype=np.int64),
        "timestamp": current.timestamps.to_numpy(dtype=np.int64),
        "candidate_id": current.cuff_id_candidate.to_numpy(dtype=str),
        "finger": current.finger.to_numpy(dtype=str),
        "position": current.position.to_numpy(dtype=str),
    }
    for name in ["ppg", "bp", "raw_bp", "hr", "di", "grade"]:
        check(np.isfinite(arrays[name]).all(), "nonfinite packed input")
    cal = np.arange(len(selection["cal"]))
    ev = np.arange(len(cal), len(rows))
    check(len(cal) >= 1 and len(ev) >= 1 and len(cal) <= 5, "invalid role sizes")
    check(np.all(arrays["bp"][cal] == arrays["bp"][0]), "calibration BP differs within group")
    check(
        set(arrays["candidate_id"][cal]).isdisjoint(arrays["candidate_id"][ev]),
        "candidate crosses calibration/evaluation",
    )
    check(np.all(arrays["timestamp"][ev] > arrays["timestamp"][0]), "timestamp ordering failure")
    with output.open("xb") as file:
        np.savez_compressed(file, **arrays)
    with np.load(output, allow_pickle=False) as restored:
        check(set(restored.files) == set(arrays), "NPZ fields mismatch")
        for key, value in arrays.items():
            check(np.array_equal(restored[key], value), "NPZ roundtrip mismatch")
    return cal.tolist(), ev.tolist(), bmi


def dump(path, value):
    with external(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(external(path).read_bytes()).hexdigest()


def materialize(audit, target, *, link_digest):
    require_safe_runtime()
    target, link_digest = external(target), external(link_digest)
    expected_link_digest(link_digest, target)
    source, prepared = external(audit.source), external(audit.prepared)
    if target.exists():
        raise FileExistsError("Frozen cohort already exists")
    if any(loc in target.parents for loc in (source, prepared)):
        raise ValueError("Use an output outside the controlled input directories")
    os.umask(0o077)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".prepare-") as staging:
        out = Path(staging) / "cohort"
        out.mkdir()
        _build(audit, source, prepared, out)
        check_cohort(out, link_digest)
        if target.exists():
            raise FileExistsError("Frozen cohort already exists")
        out.rename(target)
    print("Verified 187 registrations, 779 calibration windows and 4,581 later windows.")


def _build(audit, source, prepared, out):
    import pyarrow.parquet as pq

    parent = json.loads(contained(prepared, "subjects_manifest.json").read_bytes())
    assigned = {k: v["outer_fold"] for k, v in audit.mapping.items()}
    roles = ("train", "validation", "test")

    def role(subject, fold):
        k = assigned[subject]
        return "test" if k == fold else "validation" if k == (fold + 1) % 5 else "train"

    assert all(role(s, f["fold"]) == r for f in parent["folds"] for r in roles for s in f[r])
    links = sorted({tuple(sorted((a[0], b[0]))) for a, b in audit.crosspairs})
    assert len(links) == 2 and len(set(sum((list(v) for v in links), []))) == 4
    # The aliases were assigned by a seeded hash before this reanalysis.
    for first, second in links:
        assigned[second] = assigned[first]
    (out / "subjects").mkdir()
    subjects, ledger, strict = [], {}, set()
    sources, fold_counts = Counter(), []
    all_used = set()
    fingerprints = defaultdict(list)
    for path in sorted(source.glob("*.parquet")):
        path = contained(source, path.name)
        frame = pq.read_table(path).to_pandas().set_index("window_id", drop=False)
        assert frame.index.is_unique and frame.subject_id.nunique() == 1
        s = safe_alias(audit.aliases[str(frame.subject_id.iloc[0])])
        old = {d["window_id"]: d for d in audit.decisions[s]}
        frame["cuff_id_candidate"] = [old[int(w)]["candidate_id"] for w in frame.index]
        kept = {}
        details = {}
        for ts, keys in sorted(audit.groups[s].items()):
            raw = {audit.rows[k][2] for k in keys}
            corrected = {audit.rows[k][3] for k in keys}
            recoverable = len(raw) == 1 and all(np.isfinite(v).all() and v[0] > v[1] for v in raw)
            fallback = len(corrected) > 1 and recoverable
            sources["unique_raw_fallback_groups" if fallback else "other_groups"] += 1
            chosen = (
                next(iter(raw))
                if fallback
                else next(iter(corrected))
                if len(corrected) == 1
                else None
            )
            for k in keys:
                w = k[1]
                reasons = {r for r in audit.flags[k] if not r.startswith("participant_")}
                reasons.discard("unused_first_group_window")
                if recoverable:
                    reasons.discard("corrected_bp_conflict")
                if k not in audit.within:
                    reasons.discard("cross_timestamp_ppg_overlap")
                if k in audit.within:
                    reasons.add("shared_half_across_timestamps")
                if k in audit.cross:
                    reasons.add("shared_half_across_ids")
                details[w] = dict(
                    timestamp=ts,
                    finger=audit.rows[k][1],
                    original_raw=list(map(float, audit.rows[k][2])),
                    original_corrected=list(map(float, audit.rows[k][3])),
                    effective=list(map(float, chosen)) if chosen is not None else None,
                    source="unique_raw"
                    if fallback
                    else "consistent_corrected"
                    if len(corrected) == 1
                    else "unresolved",
                    flags=sorted(reasons),
                    role="excluded" if reasons else "unused",
                )
                if not reasons:
                    assert chosen and np.isfinite(chosen).all() and chosen[0] > chosen[1]
                    frame.loc[w, ["sbp_fix", "dbp_fix"]] = chosen
                    kept.setdefault(ts, []).append(w)
        first = min(kept)
        if first == min(audit.groups[s]):
            strict.add(s)
        first_rows = sorted(kept[first])
        finger = frame.at[first_rows[0], "finger"]
        cal = [w for w in first_rows if frame.at[w, "finger"] == finger][:5]
        ev = [w for t in sorted(kept) if t > first for w in sorted(kept[t])]
        rel = "subjects/" + s + ".npz"
        calidx, evidx, _ = pack_subject(frame, dict(cal=cal, ev=ev, reference=cal[0]), out / rel)
        for r, wins in [("calibration", cal), ("evaluation", ev)]:
            for w in wins:
                details[w]["role"] = r
                all_used.add((s, w))
                for field, dtype in [("ppg", "<f8"), ("ppg_filter_norm", "<f4")]:
                    wave = np.asarray(frame.at[w, field], dtype=dtype)
                    for half in (wave[:500], wave[500:]):
                        if np.ptp(half):
                            fingerprints[field, hashlib.sha256(half.tobytes()).digest()].append(
                                (s, r)
                            )
        assert frame.loc[ev].cuff_id_candidate.nunique() == len(kept) - 1
        record = dict(
            id=s,
            npz=rel,
            npz_sha256=digest(out / rel),
            outer_fold=assigned[s],
            reference_index=0,
            reference_alternative_index=calidx[-1],
            calibration_indices=calidx,
            evaluation_indices=evidx,
            calibration_finger=str(finger),
            rows=len(cal + ev),
            calibration_candidate=str(frame.at[cal[0], "cuff_id_candidate"]),
            evaluation_group_count=len(kept) - 1,
        )
        subjects.append(record)
        ledger[s] = details
    assert all(
        len({s for s, r in members}) == 1 and len({r for s, r in members}) == 1
        for members in fingerprints.values()
    )
    assert not (all_used & (audit.within | audit.cross))
    subjects.sort(key=lambda x: x["id"])
    assert len(subjects) == len(audit.mapping) == len({p["id"] for p in subjects}) == 187
    assert sources["unique_raw_fallback_groups"] == 39

    def totals(people):
        return [
            len(people),
            sum(len(p["calibration_indices"]) for p in people),
            sum(len(p["evaluation_indices"]) for p in people),
            sum(p["evaluation_group_count"] for p in people),
        ]

    restricted = [p for p in subjects if p["id"] in strict]
    assert totals(subjects) == [187, 779, 4581, 695] and totals(restricted) == [184, 765, 4507, 686]
    protocol = dict(
        protocol_id="Static187_first_eligible_20261209",
        grouping="Stored ID and timestamp; inferred groups",
        labels="Consistent corrected pair, otherwise unique finite ordered stored raw pair. Preserve both in ledger.",
        calibration="Earliest eligible timestamp, lowest window ID selects finger, up to five ascending windows.",
        reference_grade="Stored bp_level of first calibration window, held fixed within ID as in archived pipeline.",
        split="Original outer folds with linked pair coassigned to seeded lower alias; validation=(test+1)%5.",
    )
    manifests = {}
    for name, people in [("primary", subjects), ("strict_first", restricted)]:
        folds = [
            {"fold": i, **{r: [p["id"] for p in people if role(p["id"], i) == r] for r in roles}}
            for i in range(5)
        ]
        assert Counter(s for f in folds for s in f["test"]) == Counter(p["id"] for p in people)
        for f in folds:
            for a, b in links:
                assert role(a, f["fold"]) == role(b, f["fold"])
        folder = out if name == "primary" else out / name
        if folder != out:
            folder.mkdir()
            (folder / "subjects").symlink_to("../subjects", target_is_directory=True)
        dump(
            folder / "subjects_manifest.json",
            dict(protocol={**protocol, "population": name}, subjects=people, folds=folds),
        )
        manifests[name] = digest(folder / "subjects_manifest.json")
        if name == "primary":
            fold_counts = [len(f["test"]) for f in folds]
    dump(out / "decisions_private.json", ledger)
    dump(out / "linked_ids_private.json", links)
    summary = dict(
        order=["registered_ids", "calibration_windows", "later_windows", "later_inferred_groups"],
        primary=totals(subjects),
        strict_first=totals(restricted),
        raw_fallback_groups=sources["unique_raw_fallback_groups"],
        linked_id_pairs=len(links),
        ids_moved_to_linked_fold=sum(
            assigned[s] != r["outer_fold"] for s, r in audit.mapping.items()
        ),
        test_ids_per_fold=fold_counts,
        removed_cross_id_windows=len(audit.cross),
        cross_id_or_calibration_test_exact_half_matches_remaining=0,
        manifests=manifests,
        ledger_sha256=digest(out / "decisions_private.json"),
        source_tree_sha256=audit.h.hexdigest(),
    )
    dump(out / "verification.json", summary)
    assert manifests["primary"] == protocol_manifest()


def prepare(waveforms, prepared, output, *, link_digest):
    require_safe_runtime()
    waveforms, prepared = external(waveforms), external(prepared)
    output, link_digest = external(output), external(link_digest)
    expected_link_digest(link_digest, output)
    materialize(screen(waveforms, prepared), output, link_digest=link_digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("waveforms", "prepared", "output", "link-digest"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    guard_cli(args)
    run_private(prepare, args.waveforms, args.prepared, args.output, link_digest=args.link_digest)
