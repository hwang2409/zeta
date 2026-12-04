"""Canonical path matching and execution identities for approval."""

from __future__ import annotations

import fnmatch
import functools
import glob
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from ..bash_commands import _bash_subjects

_GLOB_MAGIC_RE = re.compile(r"[*?[]")


@dataclass(frozen=True, slots=True)
class ApprovedPathExecution:
    """Canonical target and stable directory root approved for a file tool call."""

    target: str
    root: str
    root_identity: tuple[int, int]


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

    match = _GLOB_MAGIC_RE.search(pattern)
    if match is None:
        return glob.escape(_canonical_path(pattern, cwd))
    magic = match.start()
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
        return ApprovedPathExecution(target, root, (root_stat.st_dev, root_stat.st_ino))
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


_GLOB_CHARS = frozenset("*?[")


def _compile_glob_matcher(
    patterns: set[str | None],
) -> Callable[[str], bool] | Literal["*"] | None:
    """Compile a set of fnmatchcase glob patterns into a fast predicate."""

    if not patterns:
        return None
    if None in patterns:
        return "*"
    exact: set[str] = set()
    prefixes: list[str] = []
    complex_patterns: list[str] = []
    for pattern in patterns:
        assert pattern is not None
        if not any(ch in _GLOB_CHARS for ch in pattern):
            exact.add(pattern)
        elif pattern.endswith("*") and not any(
            ch in _GLOB_CHARS for ch in pattern[:-1]
        ):
            prefixes.append(pattern[:-1])
        else:
            complex_patterns.append(pattern)
    exact_fs = frozenset(exact)
    prefix_tuple = tuple(prefixes)
    regex_match = (
        re.compile(
            "|".join(fnmatch.translate(p) for p in complex_patterns)
        ).match
        if complex_patterns
        else None
    )
    if not exact_fs and regex_match is None:
        return lambda subject, p=prefix_tuple: subject.startswith(p)
    if not prefix_tuple and regex_match is None:
        return exact_fs.__contains__
    if not exact_fs and not prefix_tuple and regex_match is not None:
        return lambda subject, m=regex_match: m(subject) is not None

    def _match(
        subject: str,
        _exact: frozenset[str] = exact_fs,
        _prefixes: tuple[str, ...] = prefix_tuple,
        _regex: Callable[[str], object] | None = regex_match,
    ) -> bool:
        if _exact and subject in _exact:
            return True
        if _prefixes and subject.startswith(_prefixes):
            return True
        return _regex is not None and _regex(subject) is not None

    return _match


@functools.lru_cache(maxsize=1024)
def _cached_bash_subjects(
    command: str, restrictive: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    subjects, allow_subjects = _bash_subjects(command, restrictive=restrictive)
    return tuple(subjects), tuple(allow_subjects)
