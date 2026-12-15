"""Fit the five-cuff Daily model and make later-date predictions."""

import copy
import csv
import hashlib
import json

import numpy as np
import torch

from daily_data import (
    FIELDS,
    METHODS,
    ROOT,
    SEED,
    audit,
    calibration_indices,
    destination,
    digest,
    execute,
    external,
    member,
    require,
    save_json,
)
import train_static as training

SOURCE_DIGEST = json.loads((ROOT / "static" / "protocol.json").read_bytes())["checkpoint"]


class Store:
    """One calibration set, five anchors. Future BP and grades are masked."""

    def __init__(self, path, with_followup):
        with np.load(external(path), allow_pickle=False) as archive:
            roles = archive["role"]
            groups = calibration_indices(roles)
            cal = np.concatenate(groups)
            later = np.flatnonzero(roles == -1) if with_followup else np.empty(0, dtype=int)
            selected = np.concatenate((cal, later))
            self.data = {
                k: archive[k][selected] for k in ("ppg", "hr", "di", "grade", "bp", "day", "event")
            }
        a = self.data
        a["ppg"] = a["ppg"][:, ::-1].copy()
        ends = np.cumsum([len(g) for g in groups])[:-1]
        self.groups = [g.tolist() for g in np.split(np.arange(len(cal)), ends)]
        self.records = {
            j: dict(reference_index=g[0], calibration_indices=g) for j, g in enumerate(self.groups)
        }
        self.test = list(range(len(cal), len(selected)))
        self.truth = a["bp"][self.test].copy()
        for key in ("grade", "bp"):
            a[key] = a[key].astype("float64", copy=False)
            a[key][self.test] = np.nan
        for g in self.groups:
            require(
                np.all(a["bp"][g] == a["bp"][g[0]]) and np.all(a["event"][g] == a["event"][g[0]]),
                "Conflicting calibration readings",
            )
        if with_followup:
            require(
                self.test
                and min(a["day"][self.test]) > max(a["day"][: len(cal)])
                and min(a["event"][self.test]) > max(a["event"][: len(cal)]),
                "Invalid later date",
            )

    def get(self, _):
        return self.data

    def calibration_pairs(self, device):
        # Each target retains its own cuff label, even with a different anchor.
        rows = [(anchor, index) for anchor in range(5) for group in self.groups for index in group]
        features = training.feature_batch(rows, self, device)
        labels = torch.as_tensor(
            np.stack([self.data["bp"][i] for _, i in rows]), dtype=torch.float32, device=device
        )
        require(
            all(torch.isfinite(v).all() for v in (*features.values(), labels)),
            "Nonfinite training inputs",
        )
        return features, labels


def pooled_batch(files, device):
    blocks = [Store(path, False).calibration_pairs(device) for path in files]
    features = {key: torch.cat([x[key] for x, _ in blocks]) for key in blocks[0][0]}
    return features, torch.cat([labels for _, labels in blocks])


def train_pooled(source, batch, folder, policy):
    """Only post-update epochs are candidates. Selection uses the calibration loss."""
    folder = external(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    features, labels = batch
    model = training.full.configure_pooled(copy.deepcopy(source))
    old = training.full.state_digest(model)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=policy["lr"], weight_decay=policy["weight_decay"])
    rng = np.random.default_rng(SEED)
    best, stale = float("inf"), 0
    path = member(folder, "selected.pt")

    def objective(indices):
        x = {k: v[indices] for k, v in features.items()}
        return training.full.objective(model, x, labels[indices], policy)[0]

    with member(folder, "history.csv").open("x", newline="") as h:
        w = csv.writer(h)
        w.writerow(["epoch", "post_update_calibration_objective"])
        for epoch in range(1, policy["pooled_max_epochs"] + 1):
            order = rng.permutation(len(labels))
            step = policy["pooled_batch_size"]
            for pos in range(0, len(order), step):
                optimizer.zero_grad(set_to_none=True)
                objective(order[pos : pos + step]).backward()
                torch.nn.utils.clip_grad_norm_(
                    params, policy["gradient_clip"], error_if_nonfinite=True
                )
                optimizer.step()
            with torch.no_grad():
                total = 0.0
                for pos in range(0, len(labels), 128):
                    stop = min(pos + 128, len(labels))
                    total += float(objective(slice(pos, stop))) * (stop - pos)
            value = total / len(labels)
            w.writerow([epoch, value])
            if value < best:
                best, best_epoch, stale = value, epoch, 0
                torch.save(training.full.cpu_state(model), path)
            else:
                stale += 1
            if stale >= policy["patience"]:
                break
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    require(training.full.state_digest(model) != old, "Pooled weights unchanged")
    return model.eval(), dict(
        best_epoch=best_epoch, epochs=epoch, selection_objective=best, selected_sha256=digest(path)
    )


def personalize(base, store, device, policy):
    """Start independently from the pooled model. Epoch zero remains eligible."""
    x, y = store.calibration_pairs(device)
    model = copy.deepcopy(base).to(device)
    training.full.configure_personal(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=policy["lr"], weight_decay=policy["weight_decay"])
    with torch.no_grad():
        best = float(training.full.objective(model, x, y, policy)[0])
    state = training.full.snapshot_trainable(model)
    stale = 0
    for _ in range(policy["personal_max_epochs"]):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = training.full.objective(model, x, y, policy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, policy["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            score = float(training.full.objective(model, x, y, policy)[0])
        if score < best:
            best, stale = score, 0
            state = training.full.snapshot_trainable(model)
        else:
            stale += 1
        if stale >= policy["patience"]:
            break
    training.full.restore_trainable(model, state)
    training.full.assert_personal_frozen(base, model)
    return model.eval()


def predict(source, pooled, personal, store, device):
    branches = {key: [] for key in ("pooled", "personal", "direct", "bc")}
    refs = []
    for j, group in enumerate(store.groups):
        i = group[0]
        refs.append(store.data["bp"][i])
        for key, model in (("pooled", pooled), ("personal", personal), ("direct", source)):
            branches[key].append(training.predict(model, j, store.test, store, device))
        at_reference = training.predict(pooled, j, [i], store, device)[0]
        branches["bc"].append(branches["pooled"][-1] + (refs[-1] - at_reference))
    values = {k: np.mean(v, axis=0, dtype=np.float64) for k, v in branches.items()}
    values["carry"] = np.broadcast_to(refs[-1], store.truth.shape)
    values["mean"] = np.broadcast_to(np.mean(refs, axis=0), store.truth.shape)
    require(all(np.isfinite(v).all() for v in values.values()), "Missing predictions")
    return values


def save_predictions(output, store, values):
    events = store.data["event"][store.test]
    dates = store.data["day"][store.test]
    with external(output).open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for event in np.unique(events):
            mask = events == event
            truth = store.truth[mask]
            days = dates[mask]
            require(
                np.all(truth == truth[0]) and np.all(days == days[0]), "Conflicting follow-up data"
            )
            writer.writerow(
                [
                    int(event),
                    int(days[0]),
                    int(mask.sum()),
                    *truth[0],
                    *[v for m in METHODS for v in values[m][mask].mean(axis=0, dtype=np.float64)],
                ]
            )


def train(study, checkpoint, output):
    study, checkpoint = external(study), external(checkpoint)
    output = destination(output, study, checkpoint)
    device = torch.device("cuda:0")
    require(torch.cuda.is_available(), "CUDA is required for the study fit")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    files, hashes, counts = audit(study)
    signature = hashlib.sha256(
        json.dumps([hashes, "cuff5", 5], sort_keys=True).encode()
    ).hexdigest()
    source = training.build_model()
    training.load_strict(source, checkpoint, "ema", SOURCE_DIGEST)
    source = source.to(device).eval()
    batch = pooled_batch(files, device)
    require(len(batch[1]) == counts["training_pairs"], "Incorrect calibration pair count")
    folder = output / "fits" / "cuff5"
    pooled, selection = train_pooled(source, batch, folder, training.POLICY)
    del batch
    report = dict(
        budget="cuff5",
        users=len(files),
        unique_windows=counts["calibration_windows"],
        calibration_readings=counts["calibration_readings"],
        training_pairs=counts["training_pairs"],
        persons_by_reading_count={"5": len(files)},
        input_signature=signature,
        seed=SEED,
        source_sha256=SOURCE_DIGEST,
        future_labels_used=False,
        **selection,
    )
    save_json(member(folder, "selection.json"), report)
    before = training.full.state_digest(pooled)
    dest = output / "predictions" / "cuff5"
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for path in files:
        require(digest(path) == hashes[path.name], "Study input changed")
        store = Store(path, True)
        model = personalize(pooled, store, device, training.POLICY)
        values = predict(source, pooled, model, store, device)
        save_predictions(member(dest, path.stem + ".csv"), store, values)
        del model
    require(training.full.state_digest(pooled) == before, "Pooled model mutated")
    return report


if __name__ == "__main__":
    execute(train, __doc__, "checkpoint")
