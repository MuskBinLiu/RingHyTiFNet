"""CPU data-flow/selection tests; artificial fixtures are never experiment evidence.

Run inside the new sandbox with frozen /training_code available. No local torch
installation is required to prepare or syntax-check this test file.
"""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import train_heads_only as training


class TinyHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm = nn.LayerNorm(4)
        self.bp_fc_2 = nn.Linear(4, 2)
        self.sbp_fc_3 = nn.Linear(15, 1)
        self.dbp_fc_3 = nn.Linear(15, 1)

    def forward(self, temporal, frequency, reference_bp, hr, grade, di):
        fused = self.bp_fc_2(self.layer_norm(temporal))
        values = torch.cat([fused, frequency, reference_bp, hr[:, None], grade[:, None], di], dim=1)
        return torch.cat([self.sbp_fc_3(values), self.dbp_fc_3(values)], dim=1)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_encoder = nn.Sequential(
            nn.Linear(1000, 4), nn.BatchNorm1d(4), nn.Dropout(0.5)
        )
        self.frequency_encoder = nn.Linear(1000, 3)
        self.bp_fc = TinyHeads()

    def forward(self, ppg, reference_ppg, reference_bp, hr, grade, di):
        temporal = self.temporal_encoder(ppg) - self.temporal_encoder(reference_ppg)
        frequency = self.frequency_encoder(ppg)
        return self.bp_fc(temporal, frequency, reference_bp, hr, grade, di), temporal, temporal


class HeadsOnlyContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = training.load_runtime(Path(__file__).resolve().parents[1] / "core")

    def setUp(self):
        torch.manual_seed(179)
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="heads_only_contract_")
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
                    "npz_sha256": training.sha(path),
                    "calibration_indices": [0, 1],
                    "evaluation_indices": [2, 3],
                    "reference_index": 0,
                }
            )
        self.store = self.rt.st.StaticStore(self.root, records, "reverse_time", allowed={"S0001"})
        self.model = TinyModel().eval()
        self.device = torch.device("cpu")
        self.policy = dict(training.POLICY, personal_max_epochs=3)

    def tearDown(self):
        self.temp.cleanup()

    def test_mask_freezes_encoders_differential_layernorm_and_buffers(self):
        base_digest = self.rt.full.state_digest(self.model)
        personal, trace = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        self.assertEqual(set(trace["trainable_parameter_names"]), set(training.HEAD_NAMES))
        self.assertEqual(trace["updated_parameters"], 32)
        self.assertFalse(personal.bp_fc.layer_norm.weight.requires_grad)
        self.assertFalse(personal.bp_fc.bp_fc_2.weight.requires_grad)
        self.assertGreater(self.rt.full.assert_personal_frozen(self.model, personal), 0)
        self.assertEqual(self.rt.full.state_digest(self.model), base_digest)
        self.assertTrue(all(not p.requires_grad for p in personal.temporal_encoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in personal.frequency_encoder.parameters()))
        self.assertTrue(all(not module.training for module in personal.modules()))

    def test_real_architecture_has_exactly_1110_terminal_head_parameters(self):
        model = self.rt.st.build_model()
        names = training.configure_heads(model, expected_count=1110)
        self.assertEqual(set(names), set(training.HEAD_NAMES))
        self.assertFalse(model.bp_fc.layer_norm.weight.requires_grad)

    def test_epoch_zero_is_retained_when_updates_do_not_improve(self):
        before = self.rt.full.state_digest(self.model)
        personal, trace = training.personalized(
            self.model, "S0001", self.store, self.device, dict(self.policy, lr=0.0)
        )
        self.assertEqual(trace["best_epoch"], 0)
        self.assertEqual(trace["epochs_run"], 3)
        self.assertEqual(
            trace["best_calibration_objective"], trace["initial_calibration_objective"]
        )
        self.assertEqual(self.rt.full.state_digest(personal), before)

    def test_saved_selection_matches_recomputed_calibration_objective(self):
        personal, trace = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        features, labels = self.rt.st.calibration_batch(
            [("S0001", 0), ("S0001", 1)], self.store, self.device, False
        )
        with torch.no_grad():
            score, huber = self.rt.full.objective(personal, features, labels, self.policy)
        self.assertAlmostEqual(float(score), trace["best_calibration_objective"], places=6)
        self.assertAlmostEqual(float(huber), trace["best_calibration_huber"], places=6)
        self.assertEqual(
            trace["best_epoch"],
            min(
                range(len(trace["history"])),
                key=lambda i: trace["history"][i]["post_update_objective"],
            ),
        )

    def test_future_bp_and_grade_cannot_change_inputs_selection_or_predictions(self):
        features = self.rt.st.feature_batch(
            [("S0001", 2), ("S0001", 3)], self.store, self.device, False
        )
        first, one = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        predictions = training.predict(first, "S0001", [2, 3], self.store, self.device)
        self.store.get("S0001")["bp"][2:] += 5000
        self.store.get("S0001")["grade"][2:] += 100
        changed = self.rt.st.feature_batch(
            [("S0001", 2), ("S0001", 3)], self.store, self.device, False
        )
        second, two = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        self.assertTrue(all(torch.equal(features[k], changed[k]) for k in features))
        self.assertEqual(one, two)
        self.assertEqual(self.rt.full.state_digest(first), self.rt.full.state_digest(second))
        np.testing.assert_array_equal(
            predictions, training.predict(second, "S0001", [2, 3], self.store, self.device)
        )

    def test_future_calibration_target_and_other_people_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside calibration"):
            self.rt.st.calibration_batch([("S0001", 2)], self.store, self.device, False)
        for subject in ("S0002", "S0003"):
            with self.assertRaisesRegex(ValueError, "locked"):
                self.store.get(subject)
        self.assertEqual(set(self.store.cache), set())

    def test_actual_forward_keeps_waveforms_and_calls_both_encoders(self):
        model = copy.deepcopy(self.model)
        training.configure_heads(model)
        features = self.rt.st.feature_batch(
            [("S0001", 2), ("S0001", 3)], self.store, self.device, False
        )
        with (
            patch.object(
                model.temporal_encoder, "forward", wraps=model.temporal_encoder.forward
            ) as temporal,
            patch.object(
                model.frequency_encoder, "forward", wraps=model.frequency_encoder.forward
            ) as frequency,
        ):
            first = self.rt.full.forward(model, features)
            self.assertEqual(temporal.call_count, 2)
            self.assertEqual(frequency.call_count, 1)
        changed = dict(features, ppg=features["ppg"] * 4 + 2)
        self.assertFalse(torch.equal(first, self.rt.full.forward(model, changed)))
        self.assertIsNotNone(features["reference_ppg"])

    def test_personalization_is_independent_and_never_mutates_pooled_base(self):
        self.store.allowed.add("S0002")
        before = self.rt.full.state_digest(self.model)
        first, one = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        training.personalized(self.model, "S0002", self.store, self.device, self.policy)
        repeated, two = training.personalized(
            self.model, "S0001", self.store, self.device, self.policy
        )
        self.assertEqual(self.rt.full.state_digest(self.model), before)
        self.assertEqual(self.rt.full.state_digest(first), self.rt.full.state_digest(repeated))
        self.assertEqual(one, two)

    def test_prior_pda_gate_requires_identical_keys_and_absolute_tolerance(self):
        archived = {("S0001", 20): [120.0, 75.0], ("S0001", 21): [125.0, 78.0]}
        values = np.array([[120.0, 75.0], [125.0, 78.0]])
        self.assertEqual(training.check_prior_prediction(values, "S0001", [20, 21], archived), 0)
        with self.assertRaisesRegex(ValueError, "beyond"):
            training.check_prior_prediction(values + 1e-4, "S0001", [20, 21], archived)
        with self.assertRaisesRegex(ValueError, "keys"):
            training.check_prior_prediction(values, "S0001", [20, 22], archived)


if __name__ == "__main__":
    unittest.main()
