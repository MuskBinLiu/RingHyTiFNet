"""Run local, CPU-only checks on generated data."""

from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from isolation import external, require_safe_runtime


def main():
    require_safe_runtime()
    root = Path(__file__).resolve().parent
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        PYTHONUTF8="1",
    )
    checks = []
    for name in (
        "core",
        "personalization",
        "architecture",
        "architecture_metrics",
        "statistics",
        "static",
        "comparisons",
        "head_tuning",
        "scalar_baselines",
        "daily",
        "tracking",
        "vitaldb_source",
        ".",
    ):
        checks.append(
            (name, root / name, ["-m", "unittest", "discover", "-s", ".", "-p", "test_*.py", "-v"])
        )
    checks.append(("baseline_metrics", root / "core", ["metrics_baselines.py", "self-test"]))
    checks.append(("target_pipeline", root.parent, ["examples/synthetic_pipeline.py"]))
    with TemporaryDirectory(prefix="synthetic-checks-") as work:
        work = external(work)
        env["MPLCONFIGDIR"] = str(work / "matplotlib")
        checks.append(
            (
                "source_training",
                root / "vitaldb_source",
                ["smoke.py", "--work-dir", str(work / "source")],
            )
        )
        for name, cwd, arguments in checks:
            print(json.dumps({"check": name, "status": "starting"}), flush=True)
            subprocess.run([sys.executable, "-B", *arguments], cwd=cwd, env=env, check=True)
            print(json.dumps({"check": name, "status": "passed"}), flush=True)


if __name__ == "__main__":
    main()
