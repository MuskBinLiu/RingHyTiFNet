"""Actual tensor/overlay audit fixtures; CPU torch is mandatory in remote QA."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None
from metrics import Evidence, sha
from state_audit import audit_run


@unittest.skipIf(
    torch is None, "Bundled local Python has no torch; mandatory remote CPU QA runs these tests"
)
class TensorAuditTests(unittest.TestCase):
    def fixture(self, folder, all_trainable=False):
        model = (
            torch.nn.Sequential(torch.nn.Linear(1, 1))
            if all_trainable
            else torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.BatchNorm1d(1))
        )
        model.eval()

        def configure(value):
            for name, p in value.named_parameters():
                p.requires_grad_(all_trainable or name.startswith("0."))
            return value

        def digest(value):
            return hashlib.sha256(
                b"".join(
                    name.encode() + tensor.detach().numpy().tobytes()
                    for name, tensor in value.state_dict().items()
                )
            ).hexdigest()

        def write(name, value):
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(value))

        state = {n: v.clone() for n, v in model.state_dict().items()}
        torch.save(state, folder / "initial_state.pt")
        (folder / "pooled").mkdir()
        torch.save(state, folder / "pooled/pooled_selected_state.pt")
        initial_sha, pooled_sha = (
            sha(folder / "initial_state.pt"),
            sha(folder / "pooled/pooled_selected_state.pt"),
        )
        configure(model)
        mask = {n: p for n, p in model.named_parameters() if p.requires_grad}
        config = {
            "configuration": "FIXTURE",
            "fold": 0,
            "seed": 1,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "personal_parameter_shapes": {n: list(p.shape) for n, p in mask.items()},
            "personal_updated_parameters": sum(p.numel() for p in mask.values()),
            "initial_state_sha256": initial_sha,
            "initial_state_digest": digest(model),
            "training_windows": 1,
        }
        records = {p: {"calibration_indices": [0], "npz_sha256": p} for p in ("t", "v", "e")}
        split = {"train": ["t"], "validation": ["v"], "test": ["e"]}
        status = {
            "initial_state_sha256": initial_sha,
            "pooled_state_sha256": pooled_sha,
            "personal_traces": 2,
        }
        history = [
            {
                "epoch": i,
                "validation_subject_balanced_mae": float(i + 1),
                "validation_sbp_dbp_mae": [i + 1.0, i + 1.0],
            }
            for i in range(4)
        ]
        selection = {
            "epoch0_eligible": True,
            "test_labels_opened_before_selection": False,
            "best_epoch": 0,
            "epochs_run": 3,
            "initial_validation_subject_balanced_mae": 1.0,
            "best_validation_subject_balanced_mae": 1.0,
            "training_windows": 1,
            "training_participants": 1,
            "trainable_parameter_names": [n for n, _ in model.named_parameters()],
            "updated_parameters": config["total_parameters"],
            "selected_state_sha256": pooled_sha,
        }
        write("pooled/pooled_selection.json", selection)
        write("pooled/pooled_training_history.json", history)
        (folder / "personal_states").mkdir()
        traces = []
        for method, base_sha in [("INITIAL_F", initial_sha), ("POOLED_F", pooled_sha)]:
            path = folder / f"personal_states/e_{method}.pt"
            torch.save({n: state[n].clone() for n in mask}, path)
            traces.append(
                {
                    "subject_id": "e",
                    "method": method,
                    "configuration": "FIXTURE",
                    "calibration_windows": 1,
                    "trainable_parameter_names": list(mask),
                    "updated_parameters": config["personal_updated_parameters"],
                    "frozen_tensors_verified": len(state) - len(mask),
                    "history": [
                        {"epoch": i, "post_update_objective": i + 1.0, "post_update_huber": i + 1.0}
                        for i in range(4)
                    ],
                    "best_epoch": 0,
                    "epochs_run": 3,
                    "initial_calibration_objective": 1.0,
                    "best_calibration_objective": 1.0,
                    "initial_calibration_huber": 1.0,
                    "best_calibration_huber": 1.0,
                    "base_checkpoint_sha256": base_sha,
                    "checkpoint_kind": "trainable tensor overlay on specified base",
                    "personal_state_file": f"personal_states/e_{method}.pt",
                    "personal_state_sha256": sha(path),
                }
            )
        write("personalization_history.json", traces)
        write("input_npz_hashes.json", {p: p for p in records})
        return config, status, split, records, model, configure, digest, traces

    def run_audit(self, folder, fixture):
        config, status, split, records, model, configure, digest, _ = fixture
        return audit_run(
            folder, config, status, split, records, model, Evidence(), torch, configure, digest
        )

    def test_valid_frozen_state_and_valid_zero_frozen_tcn_case(self):
        for all_trainable in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                value = self.fixture(folder, all_trainable)
                result = self.run_audit(folder, value)
                self.assertEqual(result["frozen_tensor_count"], 0 if all_trainable else 5)

    def test_overlay_extra_tensor_and_epoch0_wrong_weight_rejected(self):
        for extra in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                value = self.fixture(folder)
                path = folder / "personal_states/e_INITIAL_F.pt"
                overlay = torch.load(path, weights_only=True)
                if extra:
                    overlay["1.running_mean"] = torch.zeros(1)
                else:
                    overlay["0.weight"] += 1
                torch.save(overlay, path)
                value[-1][0]["personal_state_sha256"] = sha(path)
                (folder / "personalization_history.json").write_text(json.dumps(value[-1]))
                with self.assertRaises(ValueError):
                    self.run_audit(folder, value)

    def test_pooled_buffer_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            value = self.fixture(folder)
            path = folder / "pooled/pooled_selected_state.pt"
            state = torch.load(path, weights_only=True)
            state["1.running_mean"] += 1
            torch.save(state, path)
            selection_path = folder / "pooled/pooled_selection.json"
            selection = json.loads(selection_path.read_text())
            selection["selected_state_sha256"] = sha(path)
            selection_path.write_text(json.dumps(selection))
            value[1]["pooled_state_sha256"] = sha(path)
            with self.assertRaisesRegex(ValueError, "buffer changed"):
                self.run_audit(folder, value)


if __name__ == "__main__":
    unittest.main()
