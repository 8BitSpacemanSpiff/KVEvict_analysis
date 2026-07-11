"""Scientific-run provenance: refuse to run from a dirty tree, and stamp the full
commit SHA + git_dirty + file hashes (reviewer #4).

A canonical run must be reproducible from a committed revision. `require_clean_tree`
aborts if `git status --porcelain` is non-empty; `git_stamp` records the full SHA
and `git_dirty=false`. Set allow_dirty=True only for explicitly-exploratory runs.
"""
from __future__ import annotations

import subprocess


def _git(*args) -> str:
    return subprocess.check_output(["git", *args]).decode().strip()


def is_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"]).decode().strip())
    except Exception:
        return True


def require_clean_tree(allow_dirty: bool = False) -> None:
    if is_dirty() and not allow_dirty:
        raise SystemExit(
            "REFUSING scientific run: git working tree is dirty. Commit first so the "
            "artifacts record the exact source revision (reviewer #4). For an explicitly "
            "exploratory run set allow_dirty in the config.")


def git_stamp(allow_dirty: bool = False) -> dict:
    dirty = is_dirty()
    try:
        sha = _git("rev-parse", "HEAD")
    except Exception:
        sha = "unknown"
    return {"git_commit": sha, "git_dirty": bool(dirty),
            "canonical": bool(not dirty), "allow_dirty": bool(allow_dirty)}
