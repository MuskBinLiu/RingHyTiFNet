"""Strict checkpoint loading. No unsafe-pickle fallback or random-weight result path."""

from pathlib import Path
import hashlib
import json
import numpy as np
import torch


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_key(key):
    tokens = key.split(".")
    while tokens and tokens[0] in ("module", "_orig_mod"):
        tokens.pop(0)
    if not tokens:
        raise ValueError("Empty normalized checkpoint key")
    return ".".join(tokens)


def load_strict(model, path, key="ema", expected_sha256=None):
    digest = sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Checkpoint hash mismatch")
    # This candidate checkpoint has inspected NumPy scalar/dtype metadata.
    # These are the only additional globals accepted, with weights_only=True.
    allowed = [
        np.core.multiarray.scalar,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
    ]
    with torch.serialization.safe_globals(allowed):
        archive = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(archive, dict) or key not in archive:
        raise ValueError("Requested explicit state dictionary is absent")
    original = archive[key]
    if not isinstance(original, dict) or not original:
        raise ValueError("Invalid checkpoint state dictionary")
    state = {}
    for name, value in original.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("Non-tensor item in state dictionary")
        normalized = normalize_key(name)
        if normalized in state:
            raise ValueError("Prefix normalization creates duplicate keys")
        if not torch.isfinite(value).all():
            raise ValueError("Checkpoint has nonfinite tensor")
        state[normalized] = value
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError(
            "Checkpoint key mismatch: missing=%s unexpected=%s"
            % (sorted(set(expected) - set(state)), sorted(set(state) - set(expected)))
        )
    for name in expected:
        if state[name].shape != expected[name].shape or state[name].dtype != expected[name].dtype:
            raise ValueError("Shape/dtype mismatch: " + name)
    model.load_state_dict(state, strict=True)
    return {
        "checkpoint_sha256": digest,
        "checkpoint_bytes": Path(path).stat().st_size,
        "checkpoint_key": key,
        "strict_load": True,
        "loader": "weights_only=True; inspected numpy scalar/float32/float64 dtype allowlist",
        "prefix_rule": "strip repeated leading module or _orig_mod tokens only",
        "source_keys": sorted(original),
        "loaded_state": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in state.items()
        },
        "tensor_count": len(state),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def main():
    import argparse
    from model import build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-key", choices=["model", "ema"], default="ema")
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isolation import guard_cli

    args = guard_cli(
        parser.parse_args(),
        code_paths=("training_code", "frozen_code_dir", "architecture_code_dir", "contract_file"),
    )
    model = build_model()
    report = load_strict(model, args.checkpoint, args.checkpoint_key, args.expected_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ["strict_load", "tensor_count", "parameters", "checkpoint_sha256"]
            }
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            f"Study command stopped ({type(exc).__name__}). Check the protected paths and protocol inputs."
        ) from None
