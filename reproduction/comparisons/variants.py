"""Build each study comparison without borrowing weights across architectures."""

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "core"), str(ROOT / "architecture")]
from isolation import external, require_safe_runtime
from checkpoint import load_strict
import model as full
import models as controls
from baselines import ConvolutionalGRU, Spatiotemporal, TargetReadout

SOURCES = json.loads((HERE / "sources.json").read_bytes())
ARMS = tuple(sorted(SOURCES))
PRETRAINED = tuple(x for x in ARMS if x.startswith(("FULL_", "VITALDB_")))


def build_source(name):
    """Construct the untrained network with the study's parameter order."""
    require_safe_runtime()
    if name not in PRETRAINED:
        raise ValueError("This configuration does not have an independent source fit.")
    family = name.split("_", 1)[1]
    if family in ("TCN", "RESNET"):
        if name.startswith("FULL_"):
            network = full.build_model()
            network.temporal_encoder = controls.scratch("SCRATCH_" + family, full).temporal_encoder
            return network
        return controls.scratch("SCRATCH_" + family, full)
    trunk = {"PPG2BP": full.CNN_FC, "STNN": Spatiotemporal, "BPCRNN": ConvolutionalGRU}[family]()
    return TargetReadout(trunk)


def state_signature(network):
    sig = hashlib.sha256()
    for name, t in sorted(network.state_dict().items()):
        sig.update(name.encode())
        sig.update(t.detach().cpu().contiguous().numpy().tobytes())
    return sig.hexdigest()


def build_target(arm, checkpoint=None, *, source_report=None):
    """Initialize one fold. An independently retrained model needs its replay report."""
    require_safe_runtime()
    if arm not in ARMS:
        raise ValueError("Unknown control")
    if arm.startswith("SCRATCH_"):
        if checkpoint is not None or source_report is not None:
            raise ValueError("Training from scratch cannot accept an initialization file")
        return controls.scratch(arm, full).eval()
    if checkpoint is None:
        raise ValueError("A source EMA is required")
    path = external(checkpoint)
    if arm in ("NO_DIFF", "NO_FREQ"):
        if source_report is not None:
            raise ValueError("These common-source controls require the study CNN")
        original = full.build_model().eval()
        load_strict(original, path, "ema", SOURCES[arm])
        derived = controls.ablate(original, arm)
        controls.verify_state_mapping(original, derived, arm)
        return derived.eval()
    network = build_source(arm)
    expected = SOURCES[arm]
    if source_report is not None:
        report = json.loads(external(source_report).read_bytes())
        if (
            report.get("architecture") != arm
            or report.get("training_seed") != 20261126
            or report.get("replay_passed") is not True
            or not report.get("checkpoint_sha256")
        ):
            raise ValueError("Independent training report or replay invalid")
        expected = report["checkpoint_sha256"]
    load_strict(network, path, "ema", expected)
    if source_report is not None and state_signature(network) != report.get("ema_tensor_sha256"):
        raise ValueError("Independent EMA does not match replay")
    return network.eval()
