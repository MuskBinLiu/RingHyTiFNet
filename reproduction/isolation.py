"""Path policy for the paper code. Keep study material in a private workspace."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def require_safe_runtime():
    """Study scripts rely on assertions for protocol checks."""
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("Run study commands without Python optimization flags.")
    if os.name == "posix":
        os.umask(0o077)


def external(path):
    """Check both the named path and its canonical destination, even for new files."""
    require_safe_runtime()
    value = Path(path)
    absolute = Path(os.path.abspath(value))
    canonical = value.resolve(strict=False)
    for candidate in (absolute, canonical):
        if candidate == ROOT or ROOT in candidate.parents or candidate in ROOT.parents:
            raise ValueError(
                "Use a dedicated private input or output location outside the code directory."
            )
    return canonical


def guard_cli(args, *, code_paths=()):
    """Validate parsed study files. Exceptions must be read-only source arguments."""
    require_safe_runtime()
    for key, value in vars(args).items():
        if key in code_paths:
            continue
        if isinstance(value, Path):
            setattr(args, key, external(value))
        elif isinstance(value, (tuple, list)):
            setattr(
                args, key, type(value)(external(v) if isinstance(v, Path) else v for v in value)
            )
    return args
