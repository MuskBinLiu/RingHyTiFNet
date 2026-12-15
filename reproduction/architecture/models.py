"""Five fixed architecture controls; no baseline checkpoint is borrowed.

Common-source ablations structurally slice retained weights after strict full
EMA loading. They are not independently source-pretrained architectures.
"""

import copy
import torch
from torch import nn
from baseline_backbones import Net1D, TemporalConvNet

CONFIGURATIONS = ("SCRATCH_FULL", "SCRATCH_RESNET", "SCRATCH_TCN", "NO_FREQ", "NO_DIFF")
FREQUENCY_COLUMNS = tuple(range(40, 552))
RETAIN_NO_FREQUENCY_COLUMNS = tuple(range(40)) + (552, 553)
RETAIN_NO_DIFFERENCE_COLUMNS = tuple(range(128))


class ReferenceModel(nn.Module):
    """Full waveform pair, shared temporal encoder and ten scalar inputs."""

    def __init__(self, encoder, head, frequency=None):
        super().__init__()
        self.temporal_encoder = encoder
        self.bp_fc = head
        if frequency is not None:
            self.frequency_encoder = frequency

    def forward(self, target, reference, reference_bp, hr, grade, demographics):
        if target.ndim == 2:
            target = target.unsqueeze(1)
            reference = reference.unsqueeze(1)
        frequency = self.frequency_encoder(target) if hasattr(self, "frequency_encoder") else None
        target_features = self.temporal_encoder(target)
        reference_features = self.temporal_encoder(reference)
        bp = self.bp_fc(
            target_features,
            reference_features,
            reference_bp,
            hr.unsqueeze(1),
            grade.unsqueeze(1),
            demographics,
            frequency,
        )
        return bp, reference_features, target_features


class ProjectedBackbone(nn.Module):
    def __init__(self, backbone, width):
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Linear(width, 64)

    def forward(self, x):
        return self.projection(self.backbone(x))


def _slice_linear(module, columns):
    """No random retained head: assign every weight and bias from source."""
    columns = torch.tensor(columns, dtype=torch.long, device=module.weight.device)
    result = nn.Linear(
        len(columns),
        module.out_features,
        bias=module.bias is not None,
        device=module.weight.device,
        dtype=module.weight.dtype,
    )
    with torch.no_grad():
        result.weight.copy_(module.weight.index_select(1, columns))
        if module.bias is not None:
            result.bias.copy_(module.bias)
    return result


def ablate(source, configuration):
    if configuration not in ("NO_FREQ", "NO_DIFF"):
        raise ValueError("Ablation must be NO_FREQ or NO_DIFF")
    model = copy.deepcopy(source)
    head = model.bp_fc
    if tuple(head.fc1.weight.shape) != (64, 194) or tuple(head.sbp_fc_3.weight.shape) != (1, 554):
        raise ValueError("Unexpected full source head layout")
    if configuration == "NO_FREQ":
        head.sbp_fc_3 = _slice_linear(head.sbp_fc_3, RETAIN_NO_FREQUENCY_COLUMNS)
        head.dbp_fc_3 = _slice_linear(head.dbp_fc_3, RETAIN_NO_FREQUENCY_COLUMNS)
        head.use_freq = False
        return ReferenceModel(model.temporal_encoder, head).eval()
    head.fc1 = _slice_linear(head.fc1, RETAIN_NO_DIFFERENCE_COLUMNS)
    head.use_diff = False
    del head.layer_norm
    return ReferenceModel(model.temporal_encoder, head, model.frequency_encoder).eval()


def scratch(configuration, full_module):
    if configuration == "SCRATCH_FULL":
        return full_module.build_model().eval()
    if configuration == "SCRATCH_RESNET":
        backbone = Net1D(
            in_channels=1,
            base_filters=64,
            ratio=1.0,
            filter_list=[64, 128, 256, 512],
            m_blocks_list=[2, 2, 2, 2],
            kernel_size=7,
            stride=2,
            groups_width=16,
            n_classes=2,
            verbose=False,
        )
        backbone.fc = nn.Identity()
        encoder = ProjectedBackbone(backbone, 512)
    elif configuration == "SCRATCH_TCN":
        backbone = TemporalConvNet(
            num_inputs=1, num_channels=[16, 32, 64, 128], kernel_size=2, dropout=0.2, num_classes=2
        )
        backbone.fc = nn.Identity()
        # TemporalBlock.forward uses net, downsample and relu only. Its conv1 /
        # conv2 attributes additionally register the very same net modules under
        # duplicate names; frozen state auditing needs one canonical state path.
        for block in backbone.network:
            for alias in (
                "conv1",
                "chomp1",
                "relu1",
                "dropout1",
                "conv2",
                "chomp2",
                "relu2",
                "dropout2",
            ):
                delattr(block, alias)
        # Legacy weight_norm keeps a non-leaf computed Tensor attribute, which
        # cannot be deep-copied by the frozen independent-person training loop.
        # Preserve the same parameterization/effective initialization while using
        # the supported property-based parameterization that permits deepcopy.
        for module in backbone.modules():
            if hasattr(module, "weight_g") and hasattr(module, "weight_v"):
                old_g = module.weight_g.detach().clone()
                old_v = module.weight_v.detach().clone()
                torch.nn.utils.remove_weight_norm(module)
                torch.nn.utils.parametrizations.weight_norm(module)
                with torch.no_grad():
                    module.parametrizations.weight.original0.copy_(old_g)
                    module.parametrizations.weight.original1.copy_(old_v)
        encoder = ProjectedBackbone(backbone, 128)
    else:
        raise ValueError("Unknown scratch configuration")
    head = full_module.RegressionHead(
        freq_dim=512, use_di=1, use_bp_level=1, use_hr=1, use_diff=0, use_freq=0, use_subnet=1
    )
    del head.layer_norm  # Unused when use_diff=0; no inactive trainable tensors.
    return ReferenceModel(encoder, head).eval()


def verify_slice(source, derived, configuration, features, tolerance=1e-5):
    """Independent full-model zero-representation oracle, including scalar order."""
    handles = []
    if configuration == "NO_FREQ":
        handles.append(
            source.frequency_encoder.register_forward_hook(
                lambda module, inputs, output: torch.zeros_like(output)
            )
        )
    elif configuration == "NO_DIFF":

        def omit_explicit_difference(module, inputs):
            value = inputs[0].clone()
            value[:, 128:] = 0
            return (value,)

        handles.append(source.bp_fc.fc1.register_forward_pre_hook(omit_explicit_difference))
    else:
        raise ValueError("Not an ablation")
    args = [features[k] for k in ("ppg", "reference_ppg", "reference_bp", "hr", "grade", "di")]
    try:
        with torch.no_grad():
            expected = source(*args)[0]
            actual = derived(*args)[0]
        difference = float(torch.max(torch.abs(expected - actual)))
        if not torch.allclose(expected, actual, rtol=0, atol=tolerance):
            raise ValueError("Structural slice differs from full-model representation-zero oracle")
    finally:
        for handle in handles:
            handle.remove()
    return {
        "status": "passed",
        "max_abs_difference": difference,
        "atol": tolerance,
        "rtol": 0,
        "retained_weights_copied_without_random_head_reinitialization": True,
    }


def verify_state_mapping(source, derived, configuration):
    """Check every resulting state tensor against its exact source subset."""
    before = source.state_dict()
    mapped = {}
    for name, tensor in derived.state_dict().items():
        original = before[name]
        columns = None
        if configuration == "NO_FREQ" and name in (
            "bp_fc.sbp_fc_3.weight",
            "bp_fc.dbp_fc_3.weight",
        ):
            columns = RETAIN_NO_FREQUENCY_COLUMNS
        elif configuration == "NO_DIFF" and name == "bp_fc.fc1.weight":
            columns = RETAIN_NO_DIFFERENCE_COLUMNS
        expected = original[:, list(columns)] if columns is not None else original
        if not torch.equal(tensor, expected):
            raise ValueError("Retained initialization differs: " + name)
        mapped[name] = {
            "source_tensor": name,
            "retained_columns": list(columns) if columns is not None else None,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
    removed = sorted(set(before) - set(derived.state_dict()))
    allowed = (
        (lambda n: n.startswith("frequency_encoder."))
        if configuration == "NO_FREQ"
        else (lambda n: n in ("bp_fc.layer_norm.weight", "bp_fc.layer_norm.bias"))
    )
    if not removed or not all(allowed(name) for name in removed):
        raise ValueError("Unexpected removed source tensors")
    return {
        "all_retained_tensors_exactly_verified": True,
        "source_tensor_count": len(before),
        "derived_tensor_count": len(mapped),
        "mapping": mapped,
        "removed_source_tensors": removed,
    }
