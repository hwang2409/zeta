"""Mechanical rollback tree calculation for a first-parent merge range on main.

Computes the exact git tree produced by reverting every landed merge commit in
the contiguous first-parent range ``(good_commit, red_commit]`` (or only the
given merge commits of its history, such as member merges inside a train
merge) onto ``main_tip`` (which must include ``red_commit`` on its
first-parent chain).

Each merge commit in the range is reverted in reverse chronological order as an
atomic unit against its first parent using ``git merge-tree --write-tree
--merge-base``. Intermediate steps may write disposable commit objects via
``git commit-tree``, but no refs, index, or worktree files are ever modified.

Production callers use this same primitive for both revert-PR generation and
merge-time tree verification, passing a ``git(*args) -> (code, stdout)``
callable compatible with ``merge_gate.Gate.git``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

DEFAULT_MAX_COMMITS = 20

_OID_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_DISPOSABLE_AUTHOR_NAME = "macos-revert-tree"
_DISPOSABLE_AUTHOR_EMAIL = "macos-revert-tree@invalid"


class GitRunner(Protocol):
    """Callable matching ``merge_gate.Gate.git(*args) -> (returncode, stdout)``."""

    def __call__(self, *args: str) -> tuple[int, str]: ...


class RevertTreeError(Exception):
    """Base error raised when a mechanical rollback tree cannot be computed."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        commit: str | None = None,
        conflicts: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.commit = commit
        self.conflicts = conflicts


class RevertRangeError(RevertTreeError):
    """Raised when the requested commit range or refs are invalid or unsupported."""


class RevertConflictError(RevertTreeError):
    """Raised when reverse-applying a merge commit produces an unresolved conflict."""


@dataclass(frozen=True)
class RevertTreeResult:
    """Deterministic result of a clean mechanical rollback calculation."""

    tree: str
    merge_commits: tuple[str, ...]
    good_commit: str
    red_commit: str
    main_tip: str


@dataclass(frozen=True)
class _CommitParents:
    oid: str
    parents: tuple[str, ...]


def _is_valid_oid(value: str) -> bool:
    return bool(_OID_RE.fullmatch(value))


def _validate_ref_syntax(ref: str, label: str) -> None:
    if not isinstance(ref, str) or not ref or ref != ref.strip():
        raise RevertRangeError(f"invalid {label} ref: {ref!r}", reason="invalid_ref")
    if ref.startswith("-") or "\x00" in ref or any(ch.isspace() for ch in ref) or ".." in ref:
        raise RevertRangeError(f"invalid {label} ref: {ref!r}", reason="invalid_ref")


def _resolve_commit(git: GitRunner, ref: str, label: str) -> str:
    _validate_ref_syntax(ref, label)
    code, out = git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    oid = out.strip()
    if code != 0 or not _is_valid_oid(oid):
        raise RevertRangeError(f"cannot resolve {label} commit {ref!r}", reason="invalid_ref")
    return oid


def _resolve_tree(git: GitRunner, commit_oid: str) -> str:
    code, out = git("rev-parse", "--verify", "--end-of-options", f"{commit_oid}^{{tree}}")
    tree_oid = out.strip()
    if code != 0 or not _is_valid_oid(tree_oid):
        raise RevertTreeError(
            f"cannot resolve tree for commit {commit_oid}",
            reason="git_error",
            commit=commit_oid,
        )
    return tree_oid


def _is_ancestor(git: GitRunner, older: str, newer: str) -> bool:
    code, _ = git("merge-base", "--is-ancestor", older, newer)
    if code == 0:
        return True
    if code == 1:
        return False
    raise RevertTreeError(
        f"git merge-base failed comparing {older} and {newer}",
        reason="git_error",
    )


def _parse_parents_output(out: str) -> list[_CommitParents]:
    entries: list[_CommitParents] = []
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if not all(_is_valid_oid(part) for part in parts):
            raise RevertTreeError(
                f"unexpected git rev-list output: {line!r}",
                reason="git_error",
            )
        entries.append(_CommitParents(oid=parts[0], parents=tuple(parts[1:])))
    return entries


def _walk_first_parent_range(
    git: GitRunner,
    *,
    older: str,
    newer: str,
    older_label: str,
    newer_label: str,
    max_commits: int | None = None,
) -> list[_CommitParents]:
    """Return the exact contiguous first-parent commits in ``(older, newer]`` (newest first)."""
    if not _is_ancestor(git, older, newer):
        raise RevertRangeError(
            f"{older_label} ({older}) is not an ancestor of {newer_label} ({newer})",
            reason="not_on_first_parent",
        )

    args = ["rev-list", "--first-parent", "--parents"]
    if max_commits is not None:
        args.append(f"--max-count={max_commits + 1}")
    args.append(f"{older}..{newer}")

    code, out = git(*args)
    if code != 0:
        raise RevertTreeError(
            f"git rev-list failed for {older}..{newer}",
            reason="git_error",
        )

    entries = _parse_parents_output(out)
    if max_commits is not None and len(entries) > max_commits:
        raise RevertRangeError(
            f"rollback range ({older_label}..{newer_label}) exceeds max_commits={max_commits}",
            reason="range_too_long",
        )

    if not entries:
        raise RevertRangeError(
            f"{older_label} ({older}) is not on the first-parent chain of {newer_label} ({newer})",
            reason="not_on_first_parent",
        )

    expected = newer
    for entry in entries:
        if entry.oid != expected or not entry.parents:
            raise RevertRangeError(
                f"{older_label} ({older}) is not on the first-parent chain of {newer_label} ({newer})",
                reason="not_on_first_parent",
            )
        expected = entry.parents[0]

    if expected != older:
        raise RevertRangeError(
            f"{older_label} ({older}) is not on the first-parent chain of {newer_label} ({newer})",
            reason="not_on_first_parent",
        )

    return entries


def _range_merges(git: GitRunner, good_oid: str, red_oid: str, merges) -> list[_CommitParents]:
    """The commits named by merges, newest first: each a 2-parent commit of good_oid..red_oid."""
    wanted = {_resolve_commit(git, ref, "merge") for ref in merges}
    if not wanted:
        raise RevertRangeError("no merge commit to revert", reason="empty_range")
    code, out = git("rev-list", "--topo-order", "--parents", f"{good_oid}..{red_oid}")
    if code != 0:
        raise RevertTreeError(f"git rev-list failed for {good_oid}..{red_oid}", reason="git_error")
    entries = [entry for entry in _parse_parents_output(out) if entry.oid in wanted]
    missing = wanted - {entry.oid for entry in entries}
    if missing:
        outside = min(missing)
        raise RevertRangeError(f"commit {outside} is not in the rollback range", reason="not_in_range", commit=outside)
    for entry in entries:
        if len(entry.parents) != 2:
            raise RevertRangeError(
                f"commit {entry.oid} has {len(entry.parents)} parent(s); only 2-parent merge commits are supported",
                reason="unsupported_commit",
                commit=entry.oid,
            )
    return entries


def compute_revert_tree(
    git: GitRunner,
    *,
    good_commit: str,
    red_commit: str,
    main_tip: str,
    max_commits: int = DEFAULT_MAX_COMMITS,
    merges: tuple[str, ...] | list[str] | None = None,
) -> RevertTreeResult:
    """Compute the rollback tree for ``(good_commit, red_commit]`` onto ``main_tip``.

    Returns ``RevertTreeResult`` containing the resulting tree OID and the
    reverted merge commit OIDs in reverse chronological (application) order.
    With ``merges``, only those 2-parent merge commits of the range's history
    (``good_commit..red_commit``, e.g. the member merges inside a train merge)
    are reverted, newest first, each against its own first parent.
    """
    if isinstance(max_commits, bool) or not isinstance(max_commits, int) or max_commits < 1:
        raise RevertRangeError(
            f"max_commits must be a positive integer, got {max_commits!r}",
            reason="invalid_limit",
        )

    good_oid = _resolve_commit(git, good_commit, "good_commit")
    red_oid = _resolve_commit(git, red_commit, "red_commit")
    tip_oid = _resolve_commit(git, main_tip, "main_tip")

    if good_oid == red_oid:
        raise RevertRangeError(
            f"empty rollback range: good_commit and red_commit both resolve to {good_oid}",
            reason="empty_range",
        )

    if red_oid != tip_oid:
        _walk_first_parent_range(
            git,
            older=red_oid,
            newer=tip_oid,
            older_label="red_commit",
            newer_label="main_tip",
        )

    entries = _walk_first_parent_range(
        git,
        older=good_oid,
        newer=red_oid,
        older_label="good_commit",
        newer_label="red_commit",
        max_commits=max_commits,
    )

    for entry in entries:
        if len(entry.parents) != 2:
            raise RevertRangeError(
                f"commit {entry.oid} in rollback range has {len(entry.parents)} parent(s); "
                "only 2-parent merge commits are supported",
                reason="unsupported_commit",
                commit=entry.oid,
            )

    if merges is not None:
        entries = _range_merges(git, good_oid, red_oid, merges)

    tip_tree = _resolve_tree(git, tip_oid)
    current = tip_oid
    final_tree = ""

    for idx, entry in enumerate(entries):
        first_parent = entry.parents[0]
        code, out = git(
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--no-messages",
            "--merge-base",
            entry.oid,
            current,
            first_parent,
        )
        lines = [line for line in out.splitlines() if line]
        if code == 1:
            conflicts = tuple(lines[1:]) if len(lines) > 1 else ()
            conflict_suffix = f" ({', '.join(conflicts)})" if conflicts else ""
            raise RevertConflictError(
                f"unresolved conflict reverting merge commit {entry.oid}{conflict_suffix}",
                reason="conflict",
                commit=entry.oid,
                conflicts=conflicts,
            )
        if code != 0 or not lines or not _is_valid_oid(lines[0].strip()):
            raise RevertTreeError(
                f"git merge-tree failed reverting merge commit {entry.oid}",
                reason="git_error",
                commit=entry.oid,
            )

        tree_oid = lines[0].strip()
        final_tree = tree_oid

        if idx + 1 < len(entries):
            c_code, c_out = git(
                "-c",
                f"user.name={_DISPOSABLE_AUTHOR_NAME}",
                "-c",
                f"user.email={_DISPOSABLE_AUTHOR_EMAIL}",
                "commit-tree",
                tree_oid,
                "-p",
                current,
                "-m",
                f"revert {entry.oid}",
            )
            next_commit = c_out.strip()
            if c_code != 0 or not _is_valid_oid(next_commit):
                raise RevertTreeError(
                    f"git commit-tree failed after reverting {entry.oid}",
                    reason="git_error",
                    commit=entry.oid,
                )
            current = next_commit

    if final_tree == tip_tree:
        raise RevertRangeError(
            "empty rollback: resulting tree is identical to main_tip",
            reason="empty_rollback",
        )

    return RevertTreeResult(
        tree=final_tree,
        merge_commits=tuple(entry.oid for entry in entries),
        good_commit=good_oid,
        red_commit=red_oid,
        main_tip=tip_oid,
    )
