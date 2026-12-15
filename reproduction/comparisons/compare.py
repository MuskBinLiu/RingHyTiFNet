"""Paired comparisons of held-out Static controls at two matched training stages."""

import argparse
import csv
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "static"))
from isolation import external, guard_cli, require_safe_runtime
from study import POLICY, check_cohort, contained, run_private, source_digest
from static.score import read_targets, sha

CONTROLS = (
    "SCRATCH_FULL",
    "SCRATCH_RESNET",
    "SCRATCH_TCN",
    "NO_FREQ",
    "NO_DIFF",
    "VITALDB_PPG2BP",
    "VITALDB_BPCRNN",
    "VITALDB_TCN",
    "VITALDB_RESNET",
)
ENCODERS = {"FULL_TCN": "TCN", "FULL_RESNET": "RESNET"}
STNN = "VITALDB_STNN"
ARMS = (*CONTROLS, STNN, *ENCODERS)
STAGES = ("pooled", "personal")


def _source(arm):
    if arm == "CNN":
        return source_digest("fresh")
    if arm.startswith("SCRATCH_"):
        return None
    sources = json.loads((HERE / "sources.json").read_bytes())
    if arm in ("NO_DIFF", "NO_FREQ"):
        return sources.get(arm, source_digest("fresh"))
    value = sources[arm]
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("Missing source checkpoint fingerprint")
    return value


def _file(root, arm, fold, seed, source):
    folder = contained(root, f"fold{fold}_seed{seed}")
    status = json.loads(contained(folder, "status.json").read_bytes())
    assert status["status"] == "complete" and (status["fold"], status["seed"]) == (fold, seed)
    assert status.get("test_predictions_generated", True)
    assert status.get("manifest_sha256", POLICY["manifest"]) == POLICY["manifest"]
    compact = contained(folder, "predictions.csv")
    standard = contained(folder, "model_predictions.csv")
    if compact.is_file() == standard.is_file():
        raise ValueError("Each fit needs exactly one recognized prediction file")
    if compact.is_file():
        assert arm == "CNN" or arm in ENCODERS
        assert status["manifest_sha256"] == POLICY["manifest"]
        assert status["checkpoint_sha256"] == source
        load_path = contained(folder, "checkpoint_load.json")
        if load_path.is_file():
            load = json.loads(load_path.read_bytes())
            assert load["strict_load"] and load["checkpoint_key"] == "ema"
            assert load["checkpoint_sha256"] == source
        path = compact
    else:
        config = json.loads(contained(folder, "config.json").read_bytes())
        assert config["configuration"] == arm and not config.get("verify_only", False)
        assert (config["fold"], config["seed"]) == (fold, seed)
        assert config["manifest_sha256"] == POLICY["manifest"]
        if source is None:
            # The original scratch configuration records a comparison checkpoint
            # even though its weights were never loaded.
            assert not config.get("source_weights_loaded", False)
            if config.get("source_checkpoint_sha256"):
                sources = json.loads((HERE / "sources.json").read_bytes())
                assert config["source_checkpoint_sha256"] == sources[arm]
        else:
            assert config["source_checkpoint_sha256"] == source
            assert config.get("source_weights_loaded", True)
        init_path = contained(folder, "initialization.json")
        if init_path.is_file():
            init = json.loads(init_path.read_bytes())
            assert init.get("configuration", arm) == arm
            assert init.get("source_weights_loaded", source is not None) == (source is not None)
        path = standard
    if sha(path) != status["predictions_sha256"]:
        raise ValueError("Held-out predictions differ from the completed fit")
    return path, path == compact


def _losses(root, arm, folds, ids, expected):
    """Average within measurement groups, take absolute error, then average within ID."""
    source = _source(arm)
    losses = []
    for seed in POLICY["seeds"]:
        seen, groups = set(), {}
        for split in folds:
            path, compact = _file(root, arm, split["fold"], seed, source)
            members = set(split["test"])
            names = STAGES if compact else ("POOLED", "POOLED_F")
            bp = ("SBP", "DBP") if compact else ("sbp", "dbp")
            ref_prefix = "carry_" if compact else "ref_"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                assert reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
                for row in reader:
                    person = row["id" if compact else "subject_id"]
                    key = (person, int(row["window" if compact else "window_id"]))
                    assert person in members and key not in seen and key in expected
                    seen.add(key)
                    group, target, ref = expected[key]
                    if compact:
                        assert row["group"] == group
                    assert np.array_equal(target, [float(row[b]) for b in bp])
                    assert np.array_equal(ref, [float(row[ref_prefix + b]) for b in bp])
                    predictions = np.array([[float(row[m + "_" + b]) for b in bp] for m in names])
                    assert np.isfinite(predictions).all()
                    label, deltas = groups.setdefault((person, group), (target, []))
                    assert np.array_equal(label, target)
                    deltas.append(predictions - target)
        assert seen == expected.keys() and len(groups) == POLICY["population"][3]
        by_id = {s: [] for s in ids}
        for (s, _), (_, deltas) in groups.items():
            by_id[s].append(np.abs(np.mean(deltas, axis=0)))
        losses.append([np.mean(by_id[s], axis=0) for s in ids])
    loss = np.asarray(losses)
    assert loss.shape == (5, 187, 2, 2) and np.isfinite(loss).all()
    return loss


def _estimator(ids, links):
    positions = {name: i for i, name in enumerate(ids)}
    paired = set(chain.from_iterable(links))
    blocks = [[positions[name] for name in pair] for pair in links]
    blocks.extend([positions[name]] for name in ids if name not in paired)
    assert len(blocks) == 185 and sorted(chain.from_iterable(blocks)) == list(range(187))
    draw = np.random.default_rng(20261127).integers(185, size=(2000, 185))
    denom = np.asarray([len(b) for b in blocks])[draw].sum(axis=1)

    def estimate(loss):
        by_seed = loss.mean(axis=1)
        by_id = loss.mean(axis=0)
        total = np.array([by_id[block].sum(axis=0) for block in blocks])
        intervals = np.quantile(total[draw].sum(axis=1) / denom[:, None], [0.025, 0.975], axis=0)
        return {
            "mean": by_id.mean(axis=0).tolist(),
            "seed_SD": by_seed.std(axis=0, ddof=1).tolist(),
            "per_seed": by_seed.tolist(),
            "paired_cluster_percentiles": intervals.tolist(),
        }

    return estimate


def _score(cohort, cnn, roots, link_digest, output):
    require_safe_runtime()
    cohort, cnn, link_digest, output = map(external, (cohort, cnn, link_digest, output))
    roots = {arm: external(folder) for arm, folder in roots.items()}
    assert roots and set(roots) <= set(ARMS)
    if output.exists() or any(r in output.parents for r in (cohort, cnn, *roots.values())):
        raise ValueError("Choose a new summary file outside the input directories")
    manifest, links = check_cohort(cohort, link_digest)
    ids, expected = read_targets(cohort, manifest)
    estimate = _estimator(ids, links)
    cnn_loss = _losses(cnn, "CNN", manifest["folds"], ids, expected)
    metrics = {stage: {"CNN": estimate(cnn_loss[:, :, i])} for i, stage in enumerate(STAGES)}
    paired = {stage: {} for stage in STAGES}
    for arm, folder in roots.items():
        values = _losses(folder, arm, manifest["folds"], ids, expected)
        for i, stage in enumerate(STAGES):
            metrics[stage][arm] = estimate(values[:, :, i])
            difference = estimate(values[:, :, i] - cnn_loss[:, :, i])
            low, high = difference["paired_cluster_percentiles"]
            paired[stage][arm + "_minus_CNN"] = {
                "difference": difference["mean"],
                "lower": low,
                "upper": high,
                "seed_SD": difference["seed_SD"],
                "per_seed": difference["per_seed"],
            }
    result = {
        "dataset": POLICY["population"],
        "units": "mmHg",
        "metric_order": ["SBP", "DBP"],
        "metric": POLICY["metric"],
        "interval": POLICY["interval"],
        "clusters": len(ids) - len(links),
        "seeds": POLICY["seeds"],
        "folds": 5,
        "fits": 25 * (1 + len(roots)),
        "fits_per_model": 25,
        "draws": 2000,
        "bootstrap_seed": 20261127,
        "metrics": metrics,
        "paired": paired,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def compare(cohort, cnn, controls, stnn, encoders, link_digest, output):
    """Score the nine conventional controls, native STNN and two full encoder swaps."""
    roots = {arm: contained(controls, arm) for arm in CONTROLS}
    roots[STNN] = external(stnn)
    roots.update(
        {arm: contained(encoders, Path(folder) / "results") for arm, folder in ENCODERS.items()}
    )
    return _score(cohort, cnn, roots, link_digest, output)


def compare_one(cohort, cnn, arm, fit_root, link_digest, output):
    """Score one completed arm. Its root contains the 25 fold and seed directories."""
    return _score(cohort, cnn, {arm: fit_root}, link_digest, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort", "cnn", "link-digest", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("controls", "stnn", "encoders", "fit-root"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--arm", choices=ARMS)
    args = guard_cli(parser.parse_args())
    all_roots = (args.controls, args.stnn, args.encoders)
    if args.arm and args.fit_root and not any(all_roots):
        run_private(
            compare_one,
            args.cohort,
            args.cnn,
            args.arm,
            args.fit_root,
            args.link_digest,
            args.output,
        )
    elif all(all_roots) and not args.arm and not args.fit_root:
        run_private(compare, args.cohort, args.cnn, *all_roots, args.link_digest, args.output)
    else:
        parser.error("Provide --arm and --fit-root together, or all three comparison directories")
