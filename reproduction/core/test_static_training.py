"""Scientific data-flow checks using artificial fixtures, not experiment evidence."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import train_static as training


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_encoder = nn.Sequential(
            nn.Linear(1000, 4), nn.BatchNorm1d(4), nn.Dropout(0.5)
        )
        self.frequency_encoder = nn.Linear(1000, 3)
        self.bp_fc = nn.Linear(17, 2)

    def forward(self, ppg, reference_ppg, reference_bp, hr, grade, di):
        temporal = self.temporal_encoder(ppg) - self.temporal_encoder(reference_ppg)
        feature = torch.cat(
            [temporal, self.frequency_encoder(ppg), reference_bp, hr[:, None], grade[:, None], di],
            dim=1,
        )
        return self.bp_fc(feature), temporal, temporal


class StaticTrainingContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(179)
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="static_training_contract_")
        self.root = Path(self.temp.name)
        records = []
        for number in range(3):
            subject = "S%04d" % (number + 1)
            path = self.root / (subject + ".npz")
            rng = np.random.default_rng(number)
            bp = np.array([[120, 75], [120, 75], [125, 78], [130, 82]], dtype=float) + number
            di = np.tile([35, 170, 70, 70 / (1.7**2), 1, 0], (4, 1))
            np.savez(
                path,
                ppg=rng.normal(size=(4, 1000)).astype(np.float32),
                bp=bp,
                hr=np.array([70, 72, 74, 76], dtype=float),
                di=di,
                grade=np.ones(4),
                window_id=np.array([10, 11, 20, 21]),
                timestamp=np.array([100, 100, 200, 200]),
                candidate_id=np.array(["g0", "g0", "g1", "g1"]),
                finger=np.array(["leftindex", "leftindex", "leftindex", "rightindex"]),
                position=np.array(["sit", "sit", "stand", "stand"]),
            )
            records.append(
                {
                    "id": subject,
                    "npz": path.name,
                    "npz_sha256": training.sha256(path),
                    "calibration_indices": [0, 1],
                    "evaluation_indices": [2, 3],
                    "reference_index": 0,
                }
            )
        self.split = {"fold": 0, "train": ["S0001"], "validation": ["S0002"], "test": ["S0003"]}
        self.manifest = {
            "subjects": records,
            "folds": [self.split],
            "protocol": {"scope": "test_fixture"},
        }
        self.path = self.root / "subjects_manifest.json"
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        _, _, self.store = training.parse_manifest(self.root, self.path, 0, "reverse_time")
        self.model = TinyModel().eval()
        self.device = torch.device("cpu")
        self.policy = dict(training.POLICY, pooled_max_epochs=2, personal_max_epochs=3)

    def tearDown(self):
        self.temp.cleanup()

    def test_group_timestamps_are_not_misread_as_window_start_seconds(self):
        data = self.store.get("S0001")
        self.assertEqual(data["timestamp"].tolist(), [100, 100, 200, 200])
        with np.load(self.root / "S0001.npz", allow_pickle=False) as original:
            np.testing.assert_array_equal(data["ppg"], original["ppg"][:, ::-1])
            np.testing.assert_array_equal(data["bp"], original["bp"])
        self.assertAlmostEqual(data["di"][0, 3], 70 / (1.7**2))

    def test_test_person_data_is_locked_even_if_cache_were_present(self):
        with self.assertRaisesRegex(ValueError, "locked"):
            self.store.get("S0003")
        self.store.cache["S0003"] = {}
        with self.assertRaisesRegex(ValueError, "locked"):
            self.store.get("S0003")

    def test_overlapping_or_duplicate_subject_roles_rejected(self):
        self.manifest["folds"][0]["test"].append("S0001")
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            training.parse_manifest(self.root, self.path, 0, "reverse_time")

    def test_future_bp_grade_do_not_enter_features_personal_fit_or_selection(self):
        result = training.verify_training_subject(
            self.model, "S0001", self.store, self.device, self.policy
        )
        self.assertFalse(result["future_bp_grade_mutation_changes_predictions_or_selection"])
        self.assertTrue(result["source_unchanged"])
        self.assertTrue(result["epoch0_recorded"])
        self.assertNotIn("S0003", self.store.cache)

    def test_optimization_rejects_later_labels(self):
        with self.assertRaisesRegex(ValueError, "outside calibration"):
            training.calibration_batch([("S0001", 2)], self.store, self.device)

    def test_no_improvement_personalization_retains_epoch_zero(self):
        before = training.full.state_digest(self.model)
        personal, trace = training.personalized(
            self.model, "S0001", self.store, self.device, dict(self.policy, lr=0.0)
        )
        self.assertEqual(trace["best_epoch"], 0)
        self.assertEqual(
            trace["best_calibration_objective"], trace["initial_calibration_objective"]
        )
        self.assertEqual(trace["epochs_run"], 3)
        self.assertEqual(before, training.full.state_digest(personal))

    def test_nonimproving_pooled_validation_retains_initial_state_without_test_access(self):
        before = training.full.state_digest(self.model)
        scores = [(1.0, [1.0, 1.0]), (2.0, [2.0, 2.0]), (3.0, [3.0, 3.0])]
        with patch.object(training, "validation_score", side_effect=scores):
            fitted, record = training.train_pooled(
                self.model,
                self.split,
                self.store,
                self.device,
                self.root / "pooled_zero",
                42,
                lambda **kw: None,
                self.policy,
            )
        self.assertEqual(record["best_epoch"], 0)
        self.assertEqual(record["training_windows"], 2)
        self.assertEqual(training.full.state_digest(fitted), before)
        self.assertNotIn("S0003", self.store.cache)

    def test_training_person_later_labels_cannot_change_pooled_fit(self):
        first, one = training.train_pooled(
            self.model,
            self.split,
            self.store,
            self.device,
            self.root / "fit_one",
            42,
            lambda **kw: None,
            self.policy,
        )
        self.store.get("S0001")["bp"][2:] += 5000
        self.store.get("S0001")["grade"][2:] += 100
        second, two = training.train_pooled(
            self.model,
            self.split,
            self.store,
            self.device,
            self.root / "fit_two",
            42,
            lambda **kw: None,
            self.policy,
        )
        self.assertEqual(one["best_epoch"], two["best_epoch"])
        self.assertEqual(
            one["best_validation_subject_balanced_mae"], two["best_validation_subject_balanced_mae"]
        )
        self.assertEqual(training.full.state_digest(first), training.full.state_digest(second))
        self.assertNotIn("S0003", self.store.cache)

    def test_personalization_is_independent_and_preserves_frequency_and_buffers(self):
        before = training.full.state_digest(self.model)
        first, one = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        training.personalized(self.model, "S0002", self.store, self.device, self.policy)
        repeated, two = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        self.assertEqual(before, training.full.state_digest(self.model))
        self.assertEqual(training.full.state_digest(first), training.full.state_digest(repeated))
        self.assertEqual(one, two)
        self.assertGreater(training.full.assert_personal_frozen(self.model, first), 0)

    def test_no_waveform_model_ignores_waveforms_and_only_updates_head(self):
        model = training.nw.NoWaveformModel().eval()
        features, labels = training.calibration_batch(
            [("S0001", 0), ("S0001", 1)], self.store, self.device, True
        )
        self.assertIsNone(features["ppg"])
        self.assertIsNone(features["reference_ppg"])
        first = training.full.forward(model, features)
        features["ppg"] = object()
        features["reference_ppg"] = object()
        second = training.full.forward(model, features)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        loss, _ = training.full.objective(model, features, labels, self.policy)
        loss.backward()
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(names and all(n.startswith("bp_fc.") for n in names))
        self.assertTrue(
            all(
                p.grad is None
                for n, p in model.named_parameters()
                if n.startswith(("frequency_encoder.", "temporal_encoder."))
            )
        )
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 15798)
        before = training.full.state_digest(model)
        fitted, trace = training.personalized(
            model, "S0001", self.store, self.device, dict(self.policy, lr=0.0), True
        )
        self.assertEqual(trace["best_epoch"], 0)
        self.assertEqual(before, training.full.state_digest(fitted))


if __name__ == "__main__":
    unittest.main()
