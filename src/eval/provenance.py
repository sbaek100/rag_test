"""Fail-closed runtime source provenance for experiment manifests."""
from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence


RUNTIME_PATHS = ("src/", "scripts/")
OWNER_OVERRIDE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .:_/-]{0,127}")


class DirtyWorktreeError(RuntimeError):
    """Raised before execution when runtime sources differ from HEAD."""


def _git_output(root: Path, args: Sequence[str], runner: Callable[..., Any]) -> bytes:
    completed = runner(
        ["git"] + list(args),
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("git provenance command failed: {}".format(" ".join(args[:2])))
    output = completed.stdout
    if not isinstance(output, bytes):
        raise RuntimeError("git provenance command returned non-bytes output")
    return output


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_git_snapshot(root: Path, runner: Callable[..., Any] = subprocess.run) -> Dict[str, Any]:
    """Hash tracked diffs and untracked files under ``src/`` and ``scripts/``.

    Git output and every untracked path are validated before file content is
    read. A missing repository, undecodable name, symlink escape, or vanished
    file is an error rather than a clean snapshot.
    """
    project = Path(root).resolve()
    diff = _git_output(
        project, ["diff", "--binary", "HEAD", "--", "src/", "scripts/"], runner
    )
    raw_names = _git_output(
        project,
        ["ls-files", "--others", "--exclude-standard", "-z", "--", "src/", "scripts/"],
        runner,
    )
    try:
        names = [value.decode("utf-8") for value in raw_names.split(b"\0") if value]
    except UnicodeDecodeError:
        raise RuntimeError("untracked runtime path is not UTF-8") from None
    if len(names) != len(set(names)):
        raise RuntimeError("git returned duplicate untracked runtime paths")

    allowed_roots = [(project / name.rstrip("/")).resolve() for name in RUNTIME_PATHS]
    untracked: Dict[str, str] = {}
    for name in sorted(names):
        relative = Path(name)
        if relative.is_absolute():
            raise RuntimeError("untracked runtime path is absolute")
        candidate = (project / relative).resolve()
        if not any(candidate == base or base in candidate.parents for base in allowed_roots):
            raise RuntimeError("untracked runtime path escaped src/scripts")
        if not candidate.is_file():
            raise RuntimeError("untracked runtime file is missing or not regular")
        untracked[relative.as_posix()] = _file_sha256(candidate)

    return {
        "git_dirty": bool(diff or untracked),
        "git_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "untracked_runtime_sha256": untracked,
        "git_dirty_scope": list(RUNTIME_PATHS),
    }


def validate_dirty_owner_override(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or OWNER_OVERRIDE_RE.fullmatch(value) is None:
        raise ValueError("dirty owner override must be an explicit 1..128 character label")
    return value


def require_clean_runtime(snapshot: Dict[str, Any], owner_override: Optional[str] = None) -> None:
    label = validate_dirty_owner_override(owner_override)
    if snapshot.get("git_dirty") and label is None:
        raise DirtyWorktreeError(
            "runtime worktree under src/scripts is dirty; explicit owner override required"
        )


def manifest_fields(snapshot: Dict[str, Any], phase: str) -> Dict[str, Any]:
    if phase not in ("start", "finish"):
        raise ValueError("provenance phase must be start or finish")
    return {
        "git_dirty_" + phase: bool(snapshot["git_dirty"]),
        "git_diff_sha256_" + phase: str(snapshot["git_diff_sha256"]),
        "untracked_runtime_sha256_" + phase: dict(snapshot["untracked_runtime_sha256"]),
        "git_dirty_scope": list(snapshot["git_dirty_scope"]),
    }
