"""Check the release boundary with temporary files and artificial paths only."""

from argparse import Namespace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from isolation import ROOT, external, guard_cli


class IsolationTests(unittest.TestCase):
    def test_repository_and_parents(self):
        for path in (
            ROOT,
            ROOT.parent,
            ROOT / "inputs" / "example.csv",
            ROOT / "work" / ".." / "personal.pt",
            ROOT / "README.md",
        ):
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                external(path)

    def test_nested_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "private" / "new"
            self.assertEqual(guard_cli(Namespace(out=good)).out, good.resolve())
            with self.assertRaises(ValueError):
                guard_cli(Namespace(paths=[good, ROOT / "results"]))

    def test_indirect_destinations(self):
        # Emulate both symlink directions without requesting symlink privileges.
        with tempfile.TemporaryDirectory() as tmp:
            safe = Path(tmp) / "temporary"
            unsafe = ROOT / "nested"
            with patch.object(Path, "resolve", return_value=unsafe), self.assertRaises(ValueError):
                external(safe)
            with patch.object(Path, "resolve", return_value=safe), self.assertRaises(ValueError):
                external(unsafe)

    def test_optimized_runtime(self):
        result = subprocess.run(
            [
                sys.executable,
                "-O",
                "-B",
                "-c",
                "from isolation import require_safe_runtime; require_safe_runtime()",
            ],
            cwd=ROOT / "reproduction",
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"optimization flags", result.stderr)

    def test_executed_sources(self):
        for directory in ("core", "architecture"):
            base = ROOT / "reproduction" / directory
            entries = json.loads((base / "code_manifest.json").read_text(encoding="utf-8"))
            for name, checksum in entries.items():
                self.assertEqual(Path(name).name, name)
                self.assertEqual(hashlib.sha256((base / name).read_bytes()).hexdigest(), checksum)


if __name__ == "__main__":
    unittest.main()
