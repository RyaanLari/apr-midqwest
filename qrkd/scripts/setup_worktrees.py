#!/usr/bin/env python3
"""Prepare isolated Git worktrees for native Codex agents; never orchestrate LLMs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROLES = (
    "reproduction", "tensor_networks", "classical_baselines",
    "quantum_extensions", "experiments", "reviewer", "reporter",
)


class SetupError(RuntimeError):
    """An unsafe or unsupported existing layout needs human inspection."""


def _git(root: Path, *args: str, check: bool = True, input_text: str | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, input=input_text,
    )
    if check and result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise SetupError(f"git {' '.join(args)} failed: {detail}")
    return result


def _registered_worktrees(root: Path) -> dict[Path, dict[str, str]]:
    records = {}
    raw = _git(root, "worktree", "list", "--porcelain", "-z").stdout
    for block in raw.split("\0\0"):
        fields = {}
        for item in block.split("\0"):
            if item:
                key, _, value = item.partition(" ")
                fields[key] = value
        if "worktree" in fields:
            records[Path(fields["worktree"]).resolve()] = fields
    return records


def _initial_commit(root: Path) -> None:
    # Enumerate Git-eligible files first: passing an explicitly ignored directory
    # as an exclusion pathspec can still make `git add` fail. NUL-delimited,
    # literal paths also preserve spaces, newlines, and pathspec metacharacters.
    candidates = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").stdout
    cache_dirs = {"__pycache__", ".venv", "venv", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    files = []
    for filename in candidates.split("\0"):
        if not filename:
            continue
        parts = Path(filename).parts
        if parts[0] == "artifacts" or any(part in cache_dirs for part in parts):
            continue
        if filename.endswith((".pyc", ".pyo")):
            continue
        files.append(filename)
    if files:
        _git(root, "--literal-pathspecs", "add", "--all", "--pathspec-from-file=-",
             "--pathspec-file-nul", input_text="\0".join(files) + "\0")
    identity = []
    for key, fallback in (
        ("user.name", "QRKD Research Agent"),
        ("user.email", "qrkd-agent@localhost"),
    ):
        configured = _git(root, "config", "--get", key, check=False)
        if not configured.stdout.strip():
            identity.extend(("-c", f"{key}={fallback}"))
    # Command-scoped identity only: do not write local or global Git config.
    _git(root, *identity, "commit", "--allow-empty", "-m", "Initialize QRKD research starter")


def setup_worktrees(root: Path | str, *, init_git: bool = False) -> dict:
    """Return a JSON-serializable manifest; refuse collisions and dirty workers.

    An existing coordinator checkout may be dirty. Its files and index are
    untouched. Existing worker checkouts must be clean and on their named branch.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise SetupError(f"Repository directory does not exist: {root}")
    worktree_root = root.parent / f"{root.name}-worktrees"
    if worktree_root.is_symlink() or (worktree_root.exists() and not worktree_root.is_dir()):
        raise SetupError(f"Unsafe worktree container: {worktree_root}")
    destinations = {role: worktree_root / role for role in ROLES}
    marker = root / ".git"
    initialized = False
    if not marker.exists() and not marker.is_symlink():
        if not init_git:
            raise SetupError("No .git directory or file here. Re-run with --init-git to initialize the starter.")
        ancestor = _git(root, "rev-parse", "--show-toplevel", check=False)
        if ancestor.returncode == 0:
            raise SetupError("The requested root is inside another Git checkout; choose that checkout's root.")
        for destination in destinations.values():
            if destination.exists() or destination.is_symlink():
                raise SetupError(f"Refusing an existing unregistered destination: {destination}")
        _git(root, "init", "--initial-branch=main")
        initialized = True
        _initial_commit(root)
    else:
        actual_root = Path(_git(root, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
        if actual_root != root:
            raise SetupError("--root must identify the top level of the checkout.")
        if _git(root, "rev-parse", "--verify", "HEAD", check=False).returncode:
            raise SetupError("This existing repository has no commit. Commit its starter files, then re-run.")

    records = _registered_worktrees(root)
    plan = {}
    # Preflight every destination before creating any worker checkouts.
    for role, destination in destinations.items():
        branch = f"agents/{role}"
        ref = f"refs/heads/{branch}"
        record = records.get(destination.resolve())
        if destination.is_symlink():
            raise SetupError(f"Refusing a symlink destination: {destination}")
        if destination.exists():
            if record is None:
                raise SetupError(f"Refusing an existing unregistered destination: {destination}")
            if record.get("branch") != ref:
                raise SetupError(f"Worktree has the wrong branch: {destination}; expected {branch}")
            actual = Path(_git(destination, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
            if actual != destination.resolve():
                raise SetupError(f"Destination is not its registered checkout: {destination}")
            if _git(destination, "status", "--porcelain", "--untracked-files=all").stdout.strip():
                raise SetupError(f"Existing worker contains changes; preserve or commit them first: {destination}")
            plan[role] = (destination, branch, True, True)
            continue
        if record is not None:
            raise SetupError(f"A missing destination is still registered; inspect it manually: {destination}")
        for registered_path, registered in records.items():
            if registered.get("branch") == ref:
                raise SetupError(f"Branch {branch} is already checked out at {registered_path}")
        branch_exists = _git(root, "show-ref", "--verify", "--quiet", ref, check=False).returncode == 0
        plan[role] = (destination, branch, False, branch_exists)

    worktree_root.mkdir(exist_ok=True)
    manifest = {}
    for role, (destination, branch, reused, branch_exists) in plan.items():
        if not reused:
            if branch_exists:
                _git(root, "worktree", "add", str(destination), branch)
            else:
                _git(root, "worktree", "add", "-b", branch, str(destination), "HEAD")
        manifest[role] = {
            "branch": branch, "path": str(destination), "reused": reused,
            "head_commit": _git(destination, "rev-parse", "HEAD").stdout.strip(),
        }
    return {
        "root": str(root), "worktree_root": str(worktree_root),
        "initialized": initialized,
        "base_commit": _git(root, "rev-parse", "HEAD").stdout.strip(),
        "worktrees": manifest,
    }


def inspect_registered(root: Path) -> dict:
    """Inspect named role worktrees created by the desktop app without modifying them."""
    root = root.expanduser().resolve()
    records = _registered_worktrees(root)
    if root not in records:
        raise SetupError("--root must identify a registered checkout.")
    roles = {}
    for role in ROLES:
        branch = f"agents/{role}"
        matches = [path for path, record in records.items()
                   if record.get("branch") == f"refs/heads/{branch}"]
        if len(matches) != 1 or matches[0] == root:
            raise SetupError(f"Expected a separate registered checkout for {branch}.")
        path = matches[0]
        if not path.is_dir() or Path(_git(path, "rev-parse", "--show-toplevel").stdout.strip()).resolve() != path:
            raise SetupError(f"Missing or inconsistent checkout for {branch}: {path}")
        roles[role] = {"branch": branch, "path": str(path),
                       "head_commit": _git(path, "rev-parse", "HEAD").stdout.strip(),
                       "dirty": bool(_git(path, "status", "--porcelain").stdout.strip())}
    return {"root": str(root), "base_commit": _git(root, "rev-parse", "HEAD").stdout.strip(),
            "mode": "inspect_registered", "worktrees": roles}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init-git", action="store_true", help="Initialize and commit an unversioned starter only.")
    mode.add_argument("--inspect-registered", action="store_true",
                      help="Read existing agents/<role> worktrees wherever the desktop app created them.")
    args = parser.parse_args(argv)
    try:
        manifest = (inspect_registered(args.root) if args.inspect_registered
                    else setup_worktrees(args.root, init_git=args.init_git))
        print(json.dumps(manifest, indent=2))
    except (SetupError, OSError) as error:
        print(f"Worktree setup stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
