"""Architecture/data-flow QA with artificial fixtures; no experiment evidence."""

import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import train_architecture as training


class ArchitectureContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = training.load_runtime(
            Path(
                os.environ.get(
                    "ARCH_TRAINING_CODE", str(Path(__file__).resolve().parents[1] / "core")
                )
            )
        )
        cls.rt.torch.set_num_threads(1)

    def setUp(self):
        rt = self.rt
        torch = rt.torch
        np = rt.np
        torch.manual_seed(175)
        self.temp = tempfile.TemporaryDirectory(prefix="architecture_qa_")
        self.root = Path(self.temp.name)
        self.records = []
        for number in range(3):
            subject = "S%04d" % (number + 1)
            path = self.root / (subject + ".npz")
            rng = np.random.default_rng(number)
            np.savez(
                path,
                ppg=rng.normal(size=(4, 1000)).astype(np.float32),
                bp=np.array([[120, 75], [120, 75], [125, 78], [130, 82]], dtype=float) + number,
                hr=np.array([70, 72, 74, 76], dtype=float),
                di=np.tile([35, 170, 70, 70 / (1.7**2), 1, 0], (4, 1)),
                grade=np.ones(4),
                window_id=np.array([10, 11, 20, 21]),
                timestamp=np.array([100, 100, 200, 200]),
                candidate_id=np.array(["g0", "g0", "g1", "g1"]),
                finger=np.array(["leftindex", "leftindex", "leftindex", "rightindex"]),
                position=np.array(["sit", "sit", "stand", "stand"]),
            )
            self.records.append(
                {
                    "id": subject,
                    "npz": path.name,
                    "npz_sha256": training.sha(path),
                    "calibration_indices": [0, 1],
                    "evaluation_indices": [2, 3],
                    "reference_index": 0,
                }
            )
        self.split = {"fold": 0, "train": ["S0001"], "validation": ["S0002"], "test": ["S0003"]}
        self.store = rt.st.StaticStore(self.root, self.records, "reverse_time", {"S0001", "S0002"})
        self.device = torch.device("cpu")
        self.features, self.labels = rt.st.calibration_batch(
            [("S0001", 0), ("S0001", 1)], self.store, self.device
        )
        self.policy = dict(training.POLICY, pooled_max_epochs=1, personal_max_epochs=1)

    def tearDown(self):
        self.temp.cleanup()

    def model(self, configuration):
        if configuration in ("NO_FREQ", "NO_DIFF"):
            return self.rt.models.ablate(self.rt.model.build_model().eval(), configuration)
        return self.rt.models.scratch(configuration, self.rt.model)

    def tiny(self):
        torch = self.rt.torch
        nn = torch.nn

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.temporal_encoder = nn.Sequential(nn.Linear(1000, 4), nn.BatchNorm1d(4))
                self.frequency_encoder = nn.Linear(1000, 3)
                self.bp_fc = nn.Linear(21, 2)

            def forward(self, ppg, ref, bp, hr, grade, di):
                target = self.temporal_encoder(ppg)
                reference = self.temporal_encoder(ref)
                features = torch.cat(
                    [
                        target,
                        reference,
                        self.frequency_encoder(ppg),
                        bp,
                        hr[:, None],
                        grade[:, None],
                        di,
                    ],
                    dim=1,
                )
                return self.bp_fc(features), reference, target

        return Tiny().eval()

    def test_all_five_parameter_counts_and_personal_masks(self):
        rt = self.rt
        for configuration in training.CONFIGURATIONS:
            with self.subTest(configuration=configuration):
                model = self.model(configuration)
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()),
                    training.EXPECTED_TOTAL_PARAMETERS[configuration],
                )
                normalization_ids = {
                    id(p)
                    for m in model.modules()
                    if isinstance(m, rt.full.NORMALIZATIONS)
                    for p in m.parameters(recurse=False)
                }
                expected = {
                    n
                    for n, p in model.named_parameters()
                    if n.startswith(("temporal_encoder.", "bp_fc."))
                    and id(p) not in normalization_ids
                }
                actual = set(rt.full.configure_personal(model))
                self.assertEqual(actual, expected)
                self.assertTrue(all(not m.training for m in model.modules()))
                if configuration == "NO_FREQ":
                    self.assertFalse(hasattr(model, "frequency_encoder"))
                    self.assertEqual(
                        sum(p.numel() for p in model.parameters() if p.requires_grad), 105654
                    )
                if configuration == "NO_DIFF":
                    self.assertFalse(hasattr(model.bp_fc, "layer_norm"))
                    self.assertEqual(
                        sum(p.numel() for p in model.parameters() if p.requires_grad), 102326
                    )
                if configuration.startswith("SCRATCH_") and configuration != "SCRATCH_FULL":
                    self.assertFalse(hasattr(model, "frequency_encoder"))
                    self.assertFalse(model.bp_fc.use_diff)
                    self.assertFalse(hasattr(model.bp_fc, "layer_norm"))
                rt.full.configure_pooled(model)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_sliced_models_equal_independent_full_representation_zero_oracles(self):
        rt = self.rt
        source = rt.model.build_model().eval()
        before = rt.full.state_digest(source)
        for configuration in ("NO_FREQ", "NO_DIFF"):
            derived = rt.models.ablate(source, configuration)
            report = rt.models.verify_state_mapping(source, derived, configuration)
            self.assertTrue(report["all_retained_tensors_exactly_verified"])
            self.assertEqual(report["source_tensor_count"], 113)
            oracle = rt.models.verify_slice(source, derived, configuration, self.features)
            self.assertEqual(oracle["status"], "passed")
        self.assertEqual(rt.full.state_digest(source), before)

    def test_incorrect_frequency_slice_is_detected(self):
        rt = self.rt
        source = rt.model.build_model().eval()
        derived = rt.models.ablate(source, "NO_FREQ")
        with rt.torch.no_grad():
            derived.bp_fc.sbp_fc_3.weight[0, -1] += 1
        with self.assertRaisesRegex(ValueError, "initialization differs"):
            rt.models.verify_state_mapping(source, derived, "NO_FREQ")
        with self.assertRaisesRegex(ValueError, "representation-zero oracle"):
            rt.models.verify_slice(source, derived, "NO_FREQ", self.features)

    def test_baselines_use_reference_pair_and_all_ten_scalars(self):
        rt = self.rt
        for configuration in ("SCRATCH_RESNET", "SCRATCH_TCN"):
            model = self.model(configuration)
            features = {
                k: v.detach().clone().requires_grad_(True) for k, v in self.features.items()
            }
            prediction = rt.full.forward(model, features)
            prediction.sum().backward()
            for key in ("ppg", "reference_ppg", "reference_bp", "hr", "grade", "di"):
                self.assertIsNotNone(features[key].grad, (configuration, key))
                self.assertGreater(float(features[key].grad.abs().sum()), 0, (configuration, key))
            self.assertEqual(tuple(model.bp_fc.sbp_fc_3.weight.shape), (1, 42))

    def test_tcn_weight_norm_preserves_forward_and_allows_independent_deepcopy(self):
        rt = self.rt
        from baseline_backbones import TemporalConvNet

        rt.torch.manual_seed(90)
        legacy = TemporalConvNet(
            1, [16, 32, 64, 128], kernel_size=2, dropout=0.2, num_classes=2
        ).eval()
        legacy.fc = rt.torch.nn.Identity()
        rt.torch.manual_seed(90)
        adapted = self.model("SCRATCH_TCN")
        named = list(adapted.named_parameters(remove_duplicate=False))
        self.assertEqual(len(named), len({id(parameter) for _, parameter in named}))
        with rt.torch.no_grad():
            expected = legacy(self.features["ppg"])
            actual = adapted.temporal_encoder.backbone(self.features["ppg"])
        rt.torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        cloned = copy.deepcopy(adapted)
        self.assertEqual(rt.full.state_digest(adapted), rt.full.state_digest(cloned))
        rt.torch.testing.assert_close(
            rt.full.forward(adapted, self.features),
            rt.full.forward(cloned, self.features),
            rtol=0,
            atol=0,
        )

    def test_personal_updates_use_architecture_specific_mask_and_preserve_frozen_states(self):
        rt = self.rt
        for configuration in training.CONFIGURATIONS:
            with self.subTest(configuration=configuration):
                base = self.model(configuration)
                before = rt.full.state_digest(base)
                personal, trace = rt.st.personalized(
                    base, "S0001", self.store, self.device, self.policy
                )
                self.assertEqual(rt.full.state_digest(base), before)
                trainable_names = {
                    name
                    for name, parameter in personal.named_parameters()
                    if parameter.requires_grad
                }
                expected_frozen = set(base.state_dict()) - trainable_names
                self.assertEqual(
                    rt.full.assert_personal_frozen(base, personal), len(expected_frozen)
                )
                if configuration == "SCRATCH_TCN":
                    self.assertEqual(
                        len(expected_frozen), 0
                    )  # No BN/IN buffers or frequency module.
                else:
                    self.assertGreater(len(expected_frozen), 0)
                self.assertEqual(
                    trace["updated_parameters"],
                    sum(p.numel() for p in personal.parameters() if p.requires_grad),
                )
                self.assertLessEqual(
                    trace["best_calibration_objective"], trace["initial_calibration_objective"]
                )
                with rt.torch.no_grad():
                    score, _ = rt.full.objective(personal, self.features, self.labels, self.policy)
                self.assertAlmostEqual(float(score), trace["best_calibration_objective"], places=5)

    def test_future_labels_do_not_change_each_model_inputs_or_personal_selection(self):
        rt = self.rt
        for configuration in training.CONFIGURATIONS:
            with self.subTest(configuration=configuration):
                base = self.model(configuration)
                first, one = rt.st.personalized(base, "S0001", self.store, self.device, self.policy)
                prediction = rt.st.predict(first, "S0001", [2, 3], self.store, self.device)
                a = self.store.get("S0001")
                bp = a["bp"].copy()
                grade = a["grade"].copy()
                try:
                    a["bp"][2:] += 500
                    a["grade"][2:] += 100
                    second, two = rt.st.personalized(
                        base, "S0001", self.store, self.device, self.policy
                    )
                    self.assertEqual(one, two)
                    self.assertEqual(rt.full.state_digest(first), rt.full.state_digest(second))
                    rt.np.testing.assert_array_equal(
                        prediction, rt.st.predict(second, "S0001", [2, 3], self.store, self.device)
                    )
                finally:
                    a["bp"][:] = bp
                    a["grade"][:] = grade

    def test_test_person_signals_locked_and_future_targets_rejected(self):
        with self.assertRaisesRegex(ValueError, "locked"):
            self.store.get("S0003")
        with self.assertRaisesRegex(ValueError, "outside calibration"):
            self.rt.st.calibration_batch([("S0001", 2)], self.store, self.device)

    def test_pooled_training_rejects_test_access_and_training_future_label_influence(self):
        rt = self.rt
        base = self.tiny()
        first, one = rt.st.train_pooled(
            base,
            self.split,
            self.store,
            self.device,
            self.root / "fit1",
            42,
            lambda **kw: None,
            self.policy,
        )
        self.store.get("S0001")["bp"][2:] += 1000
        self.store.get("S0001")["grade"][2:] += 100
        second, two = rt.st.train_pooled(
            base,
            self.split,
            self.store,
            self.device,
            self.root / "fit2",
            42,
            lambda **kw: None,
            self.policy,
        )
        self.assertEqual(rt.full.state_digest(first), rt.full.state_digest(second))
        self.assertEqual(one, two)
        self.assertNotIn("S0003", self.store.cache)

    def test_nonimproving_epoch0_is_kept_for_personal_and_pooled(self):
        rt = self.rt
        base = self.tiny()
        before = rt.full.state_digest(base)
        personal, info = rt.st.personalized(
            base, "S0001", self.store, self.device, dict(self.policy, lr=0.0, personal_max_epochs=3)
        )
        self.assertEqual(info["best_epoch"], 0)
        self.assertEqual(rt.full.state_digest(personal), before)
        with patch.object(
            rt.st, "validation_score", side_effect=[(1.0, [1.0, 1.0]), (2.0, [2.0, 2.0])]
        ):
            pooled, selected = rt.st.train_pooled(
                base,
                self.split,
                self.store,
                self.device,
                self.root / "zero",
                42,
                lambda **kw: None,
                self.policy,
            )
        self.assertEqual(selected["best_epoch"], 0)
        self.assertEqual(rt.full.state_digest(pooled), before)

    def test_personal_subject_order_does_not_carry_weights(self):
        rt = self.rt
        base = self.tiny()
        first, one = rt.st.personalized(base, "S0001", self.store, self.device, self.policy)
        rt.st.personalized(base, "S0002", self.store, self.device, self.policy)
        second, two = rt.st.personalized(base, "S0001", self.store, self.device, self.policy)
        self.assertEqual(one, two)
        self.assertEqual(rt.full.state_digest(first), rt.full.state_digest(second))


if __name__ == "__main__":
    unittest.main()
