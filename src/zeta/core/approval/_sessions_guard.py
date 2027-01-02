"""Deny agent tool calls that mutate this process's live session tree.

Defense in depth, not a boundary: the 2026-12-06 root death was an agent's
`cp -al` of a live session. Zeta's own storage writes never pass through
approval, so only tool calls (model, `!cmd`, custom-command spans) are checked.
Accepted gap: it catches literal shell-level writes (`cp -al`, `rm`, redirects);
writes through indirection (variables, command substitution output, strings that
Bash re-evaluates, programs that run their argument text) are not covered, as on main.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from itertools import dropwhile, pairwise
from pathlib import PurePath
from typing import Protocol

from ..bash_commands import (
    _BASH_COMMAND_SEPARATORS,
    _SHELL_NAMES,
    BASH_WRAPPERS,
    _parse_bash_commands,
)
from ._path import _canonical_path
from ._shell_words import Lexed, SimpleCommand, simple_commands

SESSIONS_PROTECTED = (
    "zeta session files are protected: delete a session with `zeta session delete <id>`, "
    "copy or replay one with scripts/bench/replay_session.py; a terminal outside zeta "
    "is not guarded"
)

_WRITE_TOOLS = frozenset({"write", "edit"})
_FIND_ACTIONS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir"})
# Quote-blind: any `>` counts as a redirect, so it over-denies.
_REDIRECT = re.compile(r"(?<![<>])[0-9&]?>>?\|?[ \t]*(?!&)([^ \t;&|<>()]+)")
# Commands that run text given as input or arguments: shells, `eval`, `trap`, and
# awk and perl, whose quoted programs write files with `>`.
_RUNS_TEXT = frozenset(
    _SHELL_NAMES | {".", "source", "eval", "trap", "awk", "gawk", "mawk", "nawk", "perl"}
)
# Option values (`--compress-program=sh`, `env -S 'sh -c'`) can name one too.
_WORD_PARTS = re.compile(r"[=\s]")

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

    The quote-blind scan is the decision; the lexer only adds a reading and
    drops quote-blind redirects whose `>` it proves is text (see `_data_redirects`).
    """
    parsed = _parse_bash_commands(command)
    if parsed is not None:
        return [[(argv, ()) for argv in parsed]]
    # shortcut: only the home variables expand; other variables stay literal.
    home = {"ZETA_HOME": os.path.dirname(sessions), "HOME": os.path.expanduser("~")}
    try:
        lexed = simple_commands(command, home, _runs_text)
    except (ValueError, RecursionError):
        return [_quote_blind_commands(command, home, frozenset())]
    data = _data_redirects(lexed, home)
    return [_quote_blind_commands(command, home, data), lexed[0]]


def _data_redirects(lexed: Lexed, home: Mapping[str, str]) -> frozenset[int]:
    """Return the offsets of `>` the quote-blind scan may skip as redirects.

    A `>` in quotes, a heredoc body, a comment, or `$((...))` is text, unless
    some command may run text: then nothing is skipped.
    """
    commands, data = lexed
    if any(">" in value for value in home.values()):
        return frozenset()  # the expanded text's `>` no longer match the command's
    if any(_runs_text(argv) for argv, _ in commands):
        return frozenset()
    return data


def _quote_blind_commands(
    command: str, home: Mapping[str, str], data: frozenset[int]
) -> list[SimpleCommand]:
    """Split on separators and treat every `>` as a redirect, except those in `data`."""
    commands: list[SimpleCommand] = []
    start = 0
    for separator in (*_BASH_COMMAND_SEPARATORS.finditer(command), None):
        end = separator.start() if separator else len(command)
        segment = command[start:end]
        # Home values hold no `>`, so the n-th `>` after expansion is the n-th before it.
        arrows = [start + index for index, char in enumerate(segment) if char == ">"]
        start = separator.end() if separator else end
        for name, value in home.items():
            segment = segment.replace("${" + name + "}", value).replace("$" + name, value)
        redirects = tuple(
            match.group(1).strip("'\"")
            for match in _REDIRECT.finditer(segment)
            if not data
            or arrows[segment.count(">", 0, segment.index(">", match.start()))] not in data
        )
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
        or _assignment(words[0])
        or (len(words) < len(argv) and words[0].startswith("-"))
    ):
        words.pop(0)
    return words


def _runs_text(argv: list[str]) -> bool:
    """Report whether a command may run text (`cat <<E | env -u cat sh`), so none is data.

    Wrapper options are not parsed, so every word and option value counts, and a
    command name from a variable, substitution, or brace expansion (`$X`, `{sh,}`)
    may be any command.
    """
    names = list(dropwhile(_assignment, argv))
    if names and os.path.basename(names[0]) not in BASH_WRAPPERS:
        names = names[:1]
    return any("$" in name or "{" in name for name in names) or any(
        os.path.basename(part) in _RUNS_TEXT for word in argv for part in _WORD_PARTS.split(word)
    )


def _assignment(word: str) -> bool:
    return word[:1].isalpha() and "=" in word


def _argv_mutates(argv: list[str], cwd: str | None, sessions: str) -> bool:
    words = _command_words(argv)
    if not words:
        return False
    if _command_mutates(words, cwd, sessions):
        return True
    # `env -u cat rm ...`: the word after a wrapper option may be its value, not the command.
    start = len(argv) - len(words)
    return start > 0 and argv[start - 1].startswith("-") and _argv_mutates(
        [argv[0], *words[1:]], cwd, sessions
    )


def _command_mutates(words: list[str], cwd: str | None, sessions: str) -> bool:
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
