"""Synthetic regressions for runtime git provenance; no experiment execution."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.eval.provenance import (
    DirtyWorktreeError,
    manifest_fields,
    require_clean_runtime,
    runtime_git_snapshot,
    validate_dirty_owner_override,
)


class FakeGit:
    def __init__(self, diff=b"", untracked=b""):
        self.diff = diff
        self.untracked = untracked
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        output = self.diff if command[1] == "diff" else self.untracked
        return SimpleNamespace(returncode=0, stdout=output, stderr=b"")


class ProvenanceTests(unittest.TestCase):
    def test_clean_snapshot_has_stable_empty_diff_hash(self):
        with tempfile.TemporaryDirectory(dir="tests", prefix="provenance_fixture_") as folder:
            root = Path(folder)
            (root / "src").mkdir()
            (root / "scripts").mkdir()
            snapshot = runtime_git_snapshot(root, runner=FakeGit())
        self.assertFalse(snapshot["git_dirty"])
        self.assertEqual(snapshot["git_diff_sha256"], hashlib.sha256(b"").hexdigest())
        self.assertEqual(snapshot["untracked_runtime_sha256"], {})
        require_clean_runtime(snapshot)

    def test_diff_and_untracked_files_are_hashed_and_require_override(self):
        with tempfile.TemporaryDirectory(dir="tests", prefix="provenance_fixture_") as folder:
            root = Path(folder)
            (root / "src").mkdir()
            (root / "scripts").mkdir()
            source = root / "src/new_runtime.py"
            script = root / "scripts/new_runner.py"
            source.write_bytes(b"source fixture\n")
            script.write_bytes(b"runner fixture\n")
            diff = b"diff --git a/src/a.py b/src/a.py\n+changed\n"
            fake = FakeGit(diff, b"src/new_runtime.py\0scripts/new_runner.py\0")
            snapshot = runtime_git_snapshot(root, runner=fake)
        self.assertTrue(snapshot["git_dirty"])
        self.assertEqual(snapshot["git_diff_sha256"], hashlib.sha256(diff).hexdigest())
        self.assertEqual(snapshot["untracked_runtime_sha256"]["src/new_runtime.py"],
                         hashlib.sha256(b"source fixture\n").hexdigest())
        self.assertEqual(snapshot["untracked_runtime_sha256"]["scripts/new_runner.py"],
                         hashlib.sha256(b"runner fixture\n").hexdigest())
        with self.assertRaises(DirtyWorktreeError):
            require_clean_runtime(snapshot)
        require_clean_runtime(snapshot, "owner-approved synthetic fixture")

    def test_untracked_path_escape_fails_closed(self):
        with tempfile.TemporaryDirectory(dir="tests", prefix="provenance_fixture_") as folder:
            root = Path(folder)
            (root / "src").mkdir()
            (root / "scripts").mkdir()
            with self.assertRaisesRegex(RuntimeError, "escaped"):
                runtime_git_snapshot(root, runner=FakeGit(untracked=b"src/../../escape.py\0"))

    def test_override_and_manifest_field_validation(self):
        self.assertEqual(validate_dirty_owner_override("owner-approved 2026-10-05"),
                         "owner-approved 2026-10-05")
        for invalid in ("", " ", "*", "x" * 129):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    validate_dirty_owner_override(invalid)
        snapshot = {"git_dirty": False, "git_diff_sha256": "abc",
                    "untracked_runtime_sha256": {}, "git_dirty_scope": ["src/", "scripts/"]}
        fields = manifest_fields(snapshot, "start")
        self.assertFalse(fields["git_dirty_start"])
        self.assertEqual(fields["git_diff_sha256_start"], "abc")
        with self.assertRaises(ValueError):
            manifest_fields(snapshot, "middle")


if __name__ == "__main__":
    unittest.main()
