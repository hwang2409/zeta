"""Deny agent tool calls that mutate this process's live session tree.

Defense in depth, not a boundary: the 2026-12-06 root death was an agent's
`cp -al` of a live session. Zeta's own storage writes never pass through
approval, so only tool calls (model, `!cmd`, custom-command spans) are checked.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from itertools import pairwise
from pathlib import PurePath
from typing import Protocol

from ..bash_commands import (
    _BASH_COMMAND_SEPARATORS,
    _SHELL_NAMES,
    BASH_WRAPPERS,
    _parse_bash_commands,
)
from ._path import _canonical_path
from ._shell_words import SimpleCommand, simple_commands

SESSIONS_PROTECTED = (
    "zeta session files are protected: delete a session with `zeta session delete <id>`, "
    "copy or replay one with scripts/bench/replay_session.py; a terminal outside zeta "
    "is not guarded"
)

_WRITE_TOOLS = frozenset({"write", "edit"})
_FIND_ACTIONS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir"})
# Used only when the command cannot be lexed; quote-blind, so it over-denies.
_REDIRECT = re.compile(r"(?<![<>])[0-9&]?>>?\|?[ \t]*(?!&)([^ \t;&|<>()]+)")
_SCRIPT_READERS = _SHELL_NAMES | {".", "source"}
# Commands that never run their input or arguments as code; a lexed reading of
# text fed only to these (and no file writes) is trusted over the quote-blind scan.
_DATA_COMMANDS = frozenset({
    ":", "basename", "cat", "cd", "cmp", "column", "comm", "cut", "date", "diff", "dirname",
    "du", "echo", "egrep", "fgrep", "file", "false", "grep", "head", "jq", "ls", "nl", "od",
    "printf", "pwd", "readlink", "realpath", "rev", "seq", "sleep", "sort", "stat", "tac",
    "tail", "tr", "true", "wc", "xxd",
})
# Python reads `>` as a comparison; it reaches a shell only through identifiers
# naming these. A name joined to `-` is a path part (`popen-gw0`), not Python.
_PYTHON = re.compile(r"python[0-9.]*")
_PYTHON_RUNS_SHELL = re.compile(
    r"(?<![\w-])(\w*(system|popen|spawn|exec|eval)\w*|subprocess|compile|pty|ctypes"
    r"|__import__|importlib|getattr|globals|builtins|commands)(?![\w-])",
    re.IGNORECASE,
)
_DEVICE = re.compile(r"/dev/(null|stdout|stderr|tty|fd/[0-9]+)")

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
        if isinstance(requested, str) and requested and cwd is not None:
            # shortcut: mirrors tools/_shared/sandbox.resolve_shell_cwd, which core
            # cannot import (core never imports tools); move it to core if a third owner appears.
            cwd = os.path.abspath(os.path.join(cwd, os.path.expanduser(requested)))
    if kind == "path":
        values = value if isinstance(value, tuple) else (value,)
        return capability.tool in _WRITE_TOOLS and any(
            isinstance(path, str) and path_in_sessions(path, cwd, sessions) for path in values
        )
    # A BashApprovalBatch carries one command per inline shell span.
    commands = (value,) if isinstance(value, str) else getattr(value, "commands", ())
    return any(
        isinstance(command, str) and command_mutates_sessions(command, cwd, sessions)
        for command in commands
    )


def path_in_sessions(word: str, cwd: str | None, sessions: str, *, ancestor: bool = True) -> bool:
    """Report whether a path is the guarded root or inside it, or (`ancestor`) contains it."""
    try:
        parts = PurePath(_canonical_path(word, cwd)).parts
    except (OSError, ValueError, RecursionError):
        return False
    root = PurePath(sessions).parts
    if not ancestor and len(parts) < len(root):
        return False
    # Missing glob components stay literal; zip compares the shared prefix, so a
    # sibling such as `~/.zeta/scratch` differs at its last component.
    return all(
        fnmatchcase(name.casefold(), part.casefold()) for part, name in zip(parts, root)
    )


def command_mutates_sessions(command: str, cwd: str | None, sessions: str) -> bool:
    """Classify each simple command, tracking `cd` for later relative paths."""
    return any(
        _commands_mutate(commands, cwd, sessions) for commands in _readings(command, sessions)
    )


def _commands_mutate(commands: list[SimpleCommand], cwd: str | None, sessions: str) -> bool:
    for argv, redirects in commands:
        # A redirect writes one file, so only the root or a path inside it counts.
        if any(path_in_sessions(target, cwd, sessions, ancestor=False) for target in redirects):
            return True
        if argv and argv[0] == "cd":
            cwd = _cd(argv[1:], cwd)
        elif argv and _argv_mutates(argv, cwd, sessions):
            return True
    return False


def _cd(args: list[str], cwd: str | None) -> str | None:
    """Follow `cd [-L|-P] [--] [dir]`; a bare `cd` goes home, other forms keep the cwd."""
    while args and args[0] in ("-L", "-P"):
        args = args[1:]
    if args[:1] == ["--"]:
        args = args[1:]
    target = args[0] if args else "~"
    if len(args) > 1 or target == "-":
        return cwd
    try:
        return _canonical_path(target, cwd)
    except (OSError, ValueError, RecursionError):
        return cwd


def _readings(command: str, sessions: str) -> list[list[SimpleCommand]]:
    """Return the readings to check; the command mutates if any reading does.

    The quote-blind scan treats every `>` and every heredoc line as code, so it
    over-denies read-only commands. The lexer reading replaces it only when it
    proves the hidden text is data: every command is a data command and no file
    outside `/dev` is written. Otherwise both readings are checked.
    """
    parsed = _parse_bash_commands(command)
    if parsed is not None:
        return [[(argv, ()) for argv in parsed]]
    # shortcut: only the home variables expand; other variables stay literal.
    home = {"ZETA_HOME": os.path.dirname(sessions), "HOME": os.path.expanduser("~")}
    quote_blind = _quote_blind_commands(command, home)
    try:
        lexed = simple_commands(command, home, _reads_script)
    except (ValueError, RecursionError):
        return [quote_blind]
    if _only_data(lexed, command):
        return [lexed]
    return [quote_blind, lexed]


def _only_data(commands: list[SimpleCommand], command: str) -> bool:
    """Report whether no command can run text as code or write a file it could run later."""
    for argv, redirects in commands:
        if any(not _DEVICE.fullmatch(target) for target in redirects):
            return False
        words = _command_words(argv)
        if not words:
            continue
        if words[0] not in _DATA_COMMANDS and not _PYTHON.fullmatch(words[0]):
            return False
        if words[0] == "printf" and "-v" in words:
            return False  # `printf -v 'a[$(cmd)]'` runs the subscript
        if _PYTHON.fullmatch(words[0]) and _PYTHON_RUNS_SHELL.search(command):
            return False
    return True


def _quote_blind_commands(command: str, home: Mapping[str, str]) -> list[SimpleCommand]:
    """Fail closed on text Bash may still run: any `>` counts as a redirect."""
    commands: list[SimpleCommand] = []
    for segment in _BASH_COMMAND_SEPARATORS.split(command):
        for name, value in home.items():
            segment = segment.replace("${" + name + "}", value).replace("$" + name, value)
        redirects = tuple(target.strip("'\"") for target in _REDIRECT.findall(segment))
        try:
            argv = shlex.split(_REDIRECT.sub(" ", segment).rstrip(" \t\\"))
        except ValueError:
            argv = []
        commands.append((argv, redirects))
    return commands


def _command_words(argv: list[str]) -> list[str]:
    """Drop wrappers (`sudo`, `env X=1`) and their options before the command name."""
    words = list(argv)
    while words and (
        os.path.basename(words[0]) in BASH_WRAPPERS
        or (words[0][:1].isalpha() and "=" in words[0])
        or (len(words) < len(argv) and words[0].startswith("-"))
    ):
        words.pop(0)
    return words


def _reads_script(argv: list[str]) -> bool:
    """A shell fed by a heredoc (`bash <<E`, `cat <<E | sh`) runs the body."""
    words = _command_words(argv)
    return bool(words) and os.path.basename(words[0]) in _SCRIPT_READERS


def _argv_mutates(argv: list[str], cwd: str | None, sessions: str) -> bool:
    words = _command_words(argv)
    if not words:
        return False
    family = _FAMILIES.get(os.path.basename(words[0]))
    if family is None:
        return False  # includes `zeta`: its own CLI keeps the storage invariants.
    return family(_Command(os.path.basename(words[0]), words[1:], cwd, sessions))


@dataclass(frozen=True, slots=True)
class _Command:
    name: str
    args: list[str]
    cwd: str | None
    sessions: str

    def guarded(self, word: str) -> bool:
        return path_in_sessions(word, self.cwd, self.sessions)


def _writer(command: _Command) -> bool:
    return any(command.guarded(arg) for arg in command.args if not arg.startswith("-"))


def _dd(command: _Command) -> bool:
    return any(arg.startswith("of=") and command.guarded(arg[3:]) for arg in command.args)


def _find(command: _Command) -> bool:
    args, guarded = command.args, command.guarded
    start = 0
    while start < len(args) and args[start] in ("-H", "-L", "-P"):
        start += 1
    roots = []
    for arg in args[start:]:
        if arg.startswith(("-", "(", "!")):
            break
        roots.append(arg)
    # GNU find searches `.` when no root is given.
    return bool(_FIND_ACTIONS.intersection(args)) and any(guarded(root) for root in roots or ["."])


def _copier(command: _Command) -> bool:
    args, guarded = command.args, command.guarded
    paths = [arg for arg in args if not arg.startswith("-")]
    options = [arg for arg in args if arg.startswith("-")]
    values = [arg.split("=", 1)[1] for arg in options if arg.startswith("--") and "=" in arg]
    destinations = [paths[-1]] if len(paths) >= 2 else []
    destinations += [value for flag, value in pairwise(args) if flag == "-t"]
    if command.name == "cp":
        # GNU cp bundles `-t` (`-rt DIR`, `-tDIR`); rsync's `-t` keeps times instead.
        for flag, value in pairwise([*args, ""]):
            if flag[:1] == "-" and flag[1:2] != "-" and "t" in flag:
                destinations.append(flag.partition("t")[2] or value)
    destinations += [
        arg.split("=", 1)[1] for arg in options if arg.startswith("--target-directory=")
    ]
    if any(guarded(path) for path in destinations):
        return True
    links_source = any(
        arg == "--link" or arg.startswith(("--link-dest", "--remove-source-files"))
        or (command.name == "cp" and not arg.startswith("--") and "l" in arg)
        for arg in options
    )
    return links_source and any(guarded(path) for path in (*paths, *values))


def _shell(command: _Command) -> bool:
    for flag, script in pairwise(command.args):
        if flag.startswith("-") and not flag.startswith("--") and "c" in flag:
            return command_mutates_sessions(script, command.cwd, command.sessions)
    return False


def _eval(command: _Command) -> bool:
    # Bash joins the arguments with spaces and runs the result.
    return command_mutates_sessions(" ".join(command.args), command.cwd, command.sessions)


_FAMILIES: dict[str, Callable[[_Command], bool]] = {
    **dict.fromkeys((
        "rm", "rmdir", "unlink", "mv", "ln", "link", "shred", "truncate", "touch", "tee",
        "chmod", "chown", "chflags", "mkdir", "install",
    ), _writer),
    "dd": _dd,
    "find": _find,
    **dict.fromkeys(("cp", "rsync", "ditto"), _copier),
    **dict.fromkeys(("sh", "bash", "zsh", "dash", "ksh"), _shell),
    "eval": _eval,
}
