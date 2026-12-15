"""Study bindings for the fixed 187-registration analysis.

The linkage digest comes from a controlled reference, separate from study outputs.
"""

import hashlib
import hmac
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import external, require_safe_runtime

require_safe_runtime()
POLICY = json.loads(Path(__file__).with_name("protocol.json").read_bytes())


def source_digest(name):
    """The two approved initializations are distinct checkpoints of the same architecture."""
    if name not in ("fresh", "archived") or POLICY["checkpoint"] == POLICY["archived_checkpoint"]:
        raise ValueError("Invalid source selection")
    return POLICY["checkpoint" if name == "fresh" else "archived_checkpoint"]


def protocol_manifest():
    return POLICY["manifest"]


def contained(root, relative):
    """Resolve a data file, including links, within a controlled directory."""
    root = external(root)
    child = external(root / relative)
    if root not in child.parents:
        raise ValueError("A study file resolves outside the expected directory")
    return child


def safe_alias(alias):
    if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", alias):
        raise ValueError("Invalid registration alias")
    return alias


def expected_link_digest(reference, cohort):
    """Accept one independently supplied hexadecimal SHA-256 value."""
    reference, cohort = external(reference), external(cohort)
    if reference == cohort or cohort in reference.parents:
        raise ValueError("Provide the linkage checksum separately from the cohort")
    if not reference.is_file() or reference.stat().st_size > 128:
        raise ValueError("Missing or invalid linkage checksum file")
    digest = reference.read_bytes().strip()
    if not re.fullmatch(rb"[0-9a-fA-F]{64}", digest):
        raise ValueError("Expected a single SHA-256 value in the checksum file")
    return digest.decode("ascii").lower()


def validate_roles(manifest, links):
    """Verify two disjoint linked pairs and all five train/validation/test splits."""
    ids = [safe_alias(record["id"]) for record in manifest["subjects"]]
    people = set(ids)
    if len(people) != POLICY["population"][0] or len(ids) != len(people):
        raise ValueError("Registration count or uniqueness differs from the protocol")
    if (
        not isinstance(links, list)
        or len(links) != 2
        or any(not isinstance(pair, list) or len(pair) != 2 for pair in links)
    ):
        raise ValueError("Expected two registration pairs")
    members = {safe_alias(s) for pair in links for s in pair}
    if len(members) != 4 or not members <= people:
        raise ValueError("Invalid paired-registration membership")
    if sorted(fold["fold"] for fold in manifest["folds"]) != POLICY["folds"]:
        raise ValueError("Fold set differs from the protocol")
    tested = []
    for fold in manifest["folds"]:
        groups = [fold[role] for role in ("train", "validation", "test")]
        all_ids = [s for group in groups for s in group]
        if not all(groups) or set(all_ids) != people or len(all_ids) != len(ids):
            raise ValueError("Invalid fold partition")
        if any(not any(a in group and b in group for group in groups) for a, b in links):
            raise ValueError("Linked registrations have different fold roles")
        tested.extend(fold["test"])
    if sorted(tested) != sorted(ids):
        raise ValueError("Expected one test fold per registration")


def check_cohort(cohort, link_digest):
    require_safe_runtime()
    cohort = external(cohort)
    expected = expected_link_digest(link_digest, cohort)
    manifest = contained(cohort, "subjects_manifest.json").read_bytes()
    links = contained(cohort, "linked_ids_private.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != protocol_manifest() or not hmac.compare_digest(
        hashlib.sha256(links).hexdigest(), expected
    ):
        raise ValueError("Manifest or paired-registration linkage differs from the study input")
    data, pairs = json.loads(manifest), json.loads(links)
    validate_roles(data, pairs)
    for record in data["subjects"]:
        contained(cohort, record["npz"])
    return data, pairs


def run_private(fn, *args, **kwargs):
    """Do not expose file paths, aliases or record contents in CLI tracebacks."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        raise SystemExit(
            f"{fn.__name__} failed ({type(exc).__name__}). "
            "Check the controlled inputs, protocol, output location and runtime."
        ) from None
