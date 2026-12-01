"""Canonical path matching and execution identities for approval."""

from __future__ import annotations

import fnmatch
import glob
import os
import stat
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ApprovedPathAbsent:
    """Approval-time proof that the target did not exist."""


@dataclass(frozen=True, slots=True)
class ApprovedPathExisting:
    """Approval-time identity of an existing target."""

    identity: tuple[int, int]


ApprovedPathState = ApprovedPathAbsent | ApprovedPathExisting


@dataclass(frozen=True, slots=True)
class ApprovedPathExecution:
    """Canonical target and stable directory root approved for a file tool call."""

    target: str
    root: str
    root_identity: tuple[int, int]
    target_state: ApprovedPathState


@dataclass(frozen=True, slots=True)
class ApprovedCwdExecution:
    """Canonical working directory approved for a child shell call."""

    cwd: str
    identity: tuple[int, int]


ApprovedExecution = ApprovedPathExecution | ApprovedCwdExecution

def _canonical_path(value: str, cwd: str | None) -> str:
    """Resolve a file-tool path, allowing only genuinely absent components."""

    expanded = os.path.expanduser(value)
    if not value or "\0" in value or expanded.startswith("~"):
        raise ValueError("invalid approval path")
    if not os.path.isabs(expanded):
        cwd = os.getcwd() if cwd is None else cwd
        if not os.path.isabs(cwd) or not os.path.isdir(cwd):
            raise ValueError("invalid approval cwd")
        expanded = os.path.join(cwd, expanded)
    # File tools normalize lexically before opening the path.
    return _resolve_existing_ancestor(os.path.normpath(expanded))


def _resolve_existing_ancestor(candidate: str) -> str:
    missing: list[str] = []
    while True:
        try:
            canonical = os.path.realpath(candidate, strict=True)
        except FileNotFoundError:
            try:
                os.lstat(candidate)
            except FileNotFoundError:
                parent, name = os.path.split(candidate)
                if parent == candidate:
                    raise
                missing.append(name)
                candidate = parent
                continue
            raise  # The name exists but its symlink target is missing.
        return os.path.join(canonical, *reversed(missing))


def _canonical_path_pattern(pattern: str, cwd: str | None) -> str:
    """Resolve literal directory components, not a partial glob component."""

    magic = min(
        (pattern.find(character) for character in "*?[" if character in pattern),
        default=len(pattern),
    )
    if magic == len(pattern):
        return glob.escape(_canonical_path(pattern, cwd))
    split = pattern.rfind(os.sep, 0, magic) + 1
    prefix, suffix = pattern[:split], pattern[split:]
    if ".." in suffix.split(os.sep) or "\0" in suffix:
        raise ValueError("invalid approval path glob")
    canonical = glob.escape(_canonical_path(prefix or ".", cwd))
    return os.path.join(canonical, suffix)


def _match_path_pattern(
    pattern: str,
    target: str | None,
    rule_cwd: str | None,
    raw: str | None,
    restrictive: bool,
) -> bool | None:
    # A wildcard can name an alias that disappears on resolution.
    if restrictive and raw is not None and _matches_restrictive_path(raw, pattern):
        return True
    if target is None:
        return None
    try:
        canonical = _canonical_path_pattern(pattern, rule_cwd)
    except (OSError, ValueError, RecursionError):
        return None
    if restrictive:
        return _matches_restrictive_path(target, canonical)
    return fnmatch.fnmatchcase(target, canonical)


def _matches_restrictive_path(value: str, pattern: str) -> bool:
    # Folding a negated character class must not erase an existing veto.
    return fnmatch.fnmatchcase(value, pattern) or fnmatch.fnmatchcase(
        value.casefold(), pattern.casefold()
    )


def _bind_approved_path(target: str) -> ApprovedPathExecution | None:
    """Capture from the canonical spelling without following a swapped component."""
    parent, leaf = os.path.split(target)
    if not leaf:
        return None
    root = os.path.sep
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(root, flags)
    except OSError:
        return None
    try:
        for component in parent.split(os.path.sep):
            if not component:
                continue
            try:
                child = os.open(component, flags, dir_fd=fd)
            except FileNotFoundError:
                break
            os.close(fd)
            fd = child
            root = os.path.join(root, component)
        root_stat = os.fstat(fd)
        target_state: ApprovedPathState = ApprovedPathAbsent()
        if root == parent:
            try:
                target_stat = os.stat(leaf, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if stat.S_ISLNK(target_stat.st_mode):
                    return None
                target_state = ApprovedPathExisting((target_stat.st_dev, target_stat.st_ino))
        return ApprovedPathExecution(target, root, (root_stat.st_dev, root_stat.st_ino), target_state)
    except OSError:
        return None
    finally:
        os.close(fd)


def _bind_approved_cwd(cwd: str) -> ApprovedCwdExecution | None:
    try:
        cwd_stat = os.stat(cwd, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISDIR(cwd_stat.st_mode):
        return None
    return ApprovedCwdExecution(cwd, (cwd_stat.st_dev, cwd_stat.st_ino))
