"""Deny agent tool calls that mutate this process's live session tree.

Defense in depth, not a boundary: the 2026-12-06 root death was an agent's
`cp -al` of a live session. Zeta's own storage writes never pass through
approval, so only model tool calls are checked here.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Mapping
from fnmatch import fnmatchcase
from itertools import pairwise
from pathlib import PurePath
from typing import Protocol

from ..bash_commands import _BASH_COMMAND_SEPARATORS, _parse_bash_commands
from ._path import _canonical_path

SESSIONS_PROTECTED = (
    "zeta session files are protected; use scripts/bench/replay_session.py "
    "to copy or replay a session, or the zeta CLI to manage sessions"
)

_WRITE_TOOLS = frozenset({"write", "edit"})
_WRITERS = frozenset({
    "rm", "rmdir", "unlink", "mv", "ln", "link", "shred", "truncate", "touch", "tee",
    "chmod", "chown", "chflags", "mkdir", "install",
})
_COPIERS = frozenset({"cp", "rsync", "ditto"})
_WRAPPERS = frozenset({"sudo", "env", "nohup", "nice", "time", "command", "exec"})
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
_FIND_ACTIONS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir"})
_REDIRECT = re.compile(r"(?<![<>])[0-9&]?>>?\|?[ \t]*(?!&)([^ \t;&|<>()]+)")


class _Capability(Protocol):
    tool: str
    binding: object
    subject_value: object
    arguments: Mapping[str, object]
    path_cwd: str | None


def guarded_root(sessions_dir: str | os.PathLike[str]) -> str:
    """Resolve the home, not the tree: session files are touched only through directory fds."""
    head, name = os.path.split(os.path.abspath(sessions_dir))
    return os.path.join(os.path.realpath(head), name)


def capability_mutates_sessions(capability: _Capability, cwd: str | None, sessions: str) -> bool:
    """Check shell commands and write targets; `cwd` is a delegated child's effective cwd."""
    kind = str(capability.binding)
    value = capability.subject_value
    if kind not in ("path", "cwd"):
        return False
    if cwd is None:
        cwd = capability.path_cwd
        requested = capability.arguments.get("cwd") if kind == "cwd" else None
        if isinstance(requested, str) and requested:
            requested = os.path.expanduser(requested)
            cwd = requested if cwd is None else os.path.join(cwd, requested)
    if kind == "path":
        return (capability.tool in _WRITE_TOOLS and isinstance(value, str)
                and path_in_sessions(value, cwd, sessions))
    # A BashApprovalBatch carries one command per inline shell span.
    commands = (value,) if isinstance(value, str) else getattr(value, "commands", ())
    return any(
        isinstance(command, str) and command_mutates_sessions(command, cwd, sessions)
        for command in commands
    )


def path_in_sessions(word: str, cwd: str | None, sessions: str) -> bool:
    """Report whether a path is the guarded root, inside it, or contains it."""
    try:
        target = _canonical_path(word, cwd)
    except (OSError, ValueError, RecursionError):
        return False
    # Missing glob components stay literal; zip compares the shared prefix, so a
    # sibling such as `~/.zeta/scratch` differs at its last component.
    return all(
        fnmatchcase(root.casefold(), part.casefold())
        for part, root in zip(PurePath(target).parts, PurePath(sessions).parts)
    )


def command_mutates_sessions(command: str, cwd: str | None, sessions: str) -> bool:
    """Classify each simple command, tracking `cd` for later relative paths."""
    for argv, redirects in _simple_commands(command, sessions):
        if any(path_in_sessions(target, cwd, sessions) for target in redirects):
            return True
        if argv and argv[0] == "cd" and len(argv) == 2 and argv[1] != "-":
            try:
                cwd = _canonical_path(argv[1], cwd)
            except (OSError, ValueError, RecursionError):
                pass
        elif argv and _argv_mutates(argv, cwd, sessions):
            return True
    return False


def _simple_commands(
    command: str, sessions: str
) -> list[tuple[list[str], tuple[str, ...]]]:
    parsed = _parse_bash_commands(command)
    if parsed is not None:
        return [(argv, ()) for argv in parsed]
    # shortcut: quote-blind segments with home variables expanded; other
    # variables, `xargs`, and interpreters stay accepted gaps.
    home = os.path.dirname(sessions)
    user = os.path.expanduser("~")
    commands: list[tuple[list[str], tuple[str, ...]]] = []
    for segment in _BASH_COMMAND_SEPARATORS.split(command):
        for name, value in (("ZETA_HOME", home), ("HOME", user)):
            segment = segment.replace("${" + name + "}", value).replace("$" + name, value)
        redirects = tuple(target.strip("'\"") for target in _REDIRECT.findall(segment))
        try:
            argv = shlex.split(_REDIRECT.sub(" ", segment).rstrip(" \t\\"))
        except ValueError:
            argv = []
        commands.append((argv, redirects))
    return commands


def _argv_mutates(argv: list[str], cwd: str | None, sessions: str) -> bool:
    words = list(argv)
    while words and (
        os.path.basename(words[0]) in _WRAPPERS
        or (words[0][:1].isalpha() and "=" in words[0])
        or (len(words) < len(argv) and words[0].startswith("-"))
    ):
        words.pop(0)
    if not words:
        return False
    name = os.path.basename(words[0])
    args = words[1:]
    if name == "zeta":
        return False  # zeta's own CLI keeps the storage invariants.

    def guarded(word: str) -> bool:
        return path_in_sessions(word, cwd, sessions)

    if name in _SHELLS:
        for flag, script in pairwise(args):
            if flag.startswith("-") and not flag.startswith("--") and "c" in flag:
                return command_mutates_sessions(script, cwd, sessions)
        return False
    paths = [arg for arg in args if not arg.startswith("-")]
    if name in _WRITERS:
        return any(guarded(path) for path in paths)
    if name == "dd":
        return any(arg.startswith("of=") and guarded(arg[3:]) for arg in args)
    if name == "find":
        roots = []
        for arg in args:
            if arg.startswith(("-", "(", "!")):
                break
            roots.append(arg)
        return bool(_FIND_ACTIONS.intersection(args)) and any(guarded(root) for root in roots)
    if name not in _COPIERS:
        return False
    options = [arg for arg in args if arg.startswith("-")]
    values = [arg.split("=", 1)[1] for arg in options if arg.startswith("--") and "=" in arg]
    destinations = [paths[-1]] if len(paths) >= 2 else []
    destinations += [value for flag, value in pairwise(args) if flag == "-t"]
    destinations += [
        arg.split("=", 1)[1] for arg in options if arg.startswith("--target-directory=")
    ]
    if any(guarded(path) for path in destinations):
        return True
    links_source = any(
        arg == "--link" or arg.startswith(("--link-dest", "--remove-source-files"))
        or (name == "cp" and not arg.startswith("--") and "l" in arg)
        for arg in options
    )
    return links_source and any(guarded(path) for path in (*paths, *values))
