"""Durable tool approval decisions."""

from __future__ import annotations

import asyncio
import fnmatch
import glob
import os
import re
import shlex
import stat
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

from ..path_identity import same_physical_path
from ..protocol.types import (
    ASSISTANT_RESPONSE_SYNTHETIC,
    Message,
    MessageRole,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from .store import ConversationStore

PRECEDENCE = ("deny", "ask", "allow", "default")
PENDING_APPROVAL_LIMIT = 64

# Bound the synchronous shlex work before scanning or tokenizing.
_BASH_PARSE_LIMIT = 8192  # characters
# Slice 1a's shell syntax check, including ASCII controls other than tab.
_BASH_SCOPED_ALLOW_BLOCKERS = re.compile(r"[;&|`$<>()\\\x00-\x08\x0a-\x1f\x7f]")
_BASH_COMMAND_SEPARATORS = re.compile(r"[;&|\n`()]+")
_BASH_PUNCTUATION = ";&|<>()\n"
_BASH_SEPARATORS = {";", "&&", "||", "|", "\n"}
_BASH_UNSUPPORTED_CHARS = re.compile(r"[\\$`#\x00-\x08\x0b-\x1f\x7f]")
_BASH_DYNAMIC_EXECUTABLE = re.compile(r"[?*\[~{}]|^[a-zA-Z_][a-zA-Z0-9_]*\+?=")
# Bash 5.2 `compgen -b` and `compgen -k`.
_BASH_BUILTINS_AND_KEYWORDS = frozenset({
    ".", ":", "[", "alias", "bg", "bind", "break", "builtin", "caller", "cd", "command",
    "compgen", "complete", "compopt", "continue", "declare", "dirs", "disown", "echo",
    "enable", "eval", "exec", "exit", "export", "false", "fc", "fg", "getopts", "hash",
    "help", "history", "jobs", "kill", "let", "local", "logout", "mapfile", "popd", "printf",
    "pushd", "pwd", "read", "readarray", "readonly", "return", "set", "shift", "shopt",
    "source", "suspend", "test", "times", "trap", "true", "type", "typeset", "ulimit", "umask",
    "unalias", "unset", "wait",
    "if", "then", "else", "elif", "fi", "case", "esac", "for", "select", "while", "until",
    "do", "done", "in", "function", "time", "{", "}", "!", "[[", "]]", "coproc",
})
_BASH_PURE_BUILTINS = frozenset({":", "true", "false", "echo", "pwd"})
_BASH_EXTERNAL_WRAPPERS = {"sudo", "env", "nohup", "xargs", "find"}
_SHELL_NAMES = {
    "ash", "bash", "busybox", "csh", "dash", "fish", "ksh", "ksh93", "mksh", "nu",
    "powershell", "pwsh", "rbash", "rksh", "sh", "tcsh", "yash", "zsh",
}


def _bash_quotes_supported(command: str) -> bool:
    if _BASH_UNSUPPORTED_CHARS.search(command):
        return False
    quote = ""
    for char in command:
        if quote:
            if char in _BASH_PUNCTUATION:
                return False  # shlex cannot distinguish a quoted operator after lexing
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
    return not quote


def _bash_argv_supports_allow(argv: list[str]) -> bool:
    executable = argv[0]
    if _BASH_DYNAMIC_EXECUTABLE.search(executable):
        return False
    name = executable.rsplit("/", 1)[-1]
    if name in _BASH_EXTERNAL_WRAPPERS or (
        name in _BASH_BUILTINS_AND_KEYWORDS and name not in _BASH_PURE_BUILTINS
    ):
        return False
    return name not in _SHELL_NAMES or not any(
        arg.startswith("--command=") or arg == "--command"
        or (arg.startswith("-") and not arg.startswith("--") and "c" in arg)
        for arg in argv[1:]
    )


def _parse_bash_commands(command: str) -> list[list[str]] | None:
    # shortcut: accept a small shell subset; use a Bash AST if richer syntax needs scoped allows.
    if len(command) > _BASH_PARSE_LIMIT or not _bash_quotes_supported(command):
        return None
    lexer = shlex.shlex(command.strip(" \t\n"), posix=True, punctuation_chars=_BASH_PUNCTUATION)
    lexer.whitespace = " \t"
    lexer.whitespace_split = True
    lexer.commenters = ""
    commands: list[list[str]] = []
    argv: list[str] = []
    try:
        for token in lexer:
            if token and token[0] in _BASH_PUNCTUATION:
                if token not in _BASH_SEPARATORS or not argv or not argv[0]:
                    return None
                commands.append(argv)
                argv = []
            else:
                argv.append(token)
    except ValueError:
        return None
    if not argv or not argv[0]:
        return None
    commands.append(argv)
    return commands


def _bash_subjects(command: str, *, restrictive: bool) -> tuple[set[str], list[str]]:
    """Return veto subjects and the subset eligible for scoped allow coverage."""
    vetoes: set[str] = set()
    if restrictive:
        vetoes.add(command)
        # Keep the 1a quote-blind vetoes, including on unsupported shell syntax.
        for part in _BASH_COMMAND_SEPARATORS.split(command):
            segment = part.strip(" \t")
            if not segment:
                continue
            vetoes.add(segment)
            argv0 = re.split(r"[ \t]", segment, maxsplit=1)[0]
            _, slash, name = argv0.rpartition("/")
            if slash and name:
                vetoes.add(name + segment[len(argv0):])
    if len(command) > _BASH_PARSE_LIMIT:
        return vetoes, []

    trimmed = command.strip(" \t\n")
    shell_syntax = bool(_BASH_SCOPED_ALLOW_BLOCKERS.search(trimmed))
    argvs = _parse_bash_commands(command) if shell_syntax or restrictive else None
    parsed: list[str] = []
    for argv in argvs or ():
        _, slash, name = argv[0].rpartition("/")
        spellings = (argv, [name, *argv[1:]]) if restrictive and slash else (argv,)
        for i, words in enumerate(spellings):
            subject = " ".join(
                word if word and not re.search(r"[\s'\"\\]", word) else shlex.quote(word)
                for word in words
            )
            if i == 0:
                parsed.append(subject)
            if restrictive:
                vetoes.update((subject, shlex.join(words)))

    allows = [trimmed] if trimmed and not shell_syntax else []
    if shell_syntax and argvs and all(_bash_argv_supports_allow(argv) for argv in argvs):
        allows = parsed
    if restrictive:
        vetoes.update(allows)
    return vetoes, allows


def child_instance_in_subtree(candidate: str, root: str) -> bool:
    return candidate == root or candidate.startswith(f"{root}:")


ApprovalOrigin = Literal["automatic", "user"]


class ApprovalDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass(frozen=True, slots=True)
class PermissionSnapshot:
    default: ApprovalDecision
    precedence: tuple[str, ...]
    deny: tuple[str, ...]
    ask: tuple[str, ...]
    allow: tuple[str, ...]
    session_grants: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionGrantChange:
    change: Literal["grant", "revoke", "clear", "reset"]
    changed: tuple[str, ...]
    snapshot: PermissionSnapshot

class SessionGrantNotFound(ValueError):
    """The exact displayed session grant is no longer active."""

    def __init__(self, grant: str) -> None:
        super().__init__(grant)
        self.grant = grant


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
    """Canonical target and stable directory root approved for a child call."""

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


@dataclass(frozen=True, slots=True)
class ApprovalRule:
    """One allow/deny/ask entry with optional action and subject scope.

    ``read`` matches every ``read`` call. ``bash(git status*)`` matches a
    ``bash`` call whose declared subject argument (``command`` for ``bash``)
    satisfies ``fnmatch.fnmatchcase`` against the pattern. That is the only
    matching mode: a misread pattern is an unintended auto-approval, so
    predictability beats expressiveness here.
    """

    tool: str
    subject_pattern: str | None = None
    action: str | None = None

    @property
    def pattern(self) -> str | None:
        """Compatibility spelling for the subject glob."""

        return self.subject_pattern

    def __str__(self) -> str:
        if self.action is not None:
            scope = self.action
            if self.subject_pattern is not None:
                scope += f" {self.subject_pattern}"
            return f"{self.tool}({scope})"
        if self.subject_pattern is None:
            return self.tool
        return f"{self.tool}({self.subject_pattern})"


def parse_approval_rule(text: str) -> ApprovalRule:
    """Parse ``tool`` or ``tool(pattern)``; anything else is a ``ValueError``.

    The tool name may not be empty or contain whitespace or parentheses, and
    the pattern may not be empty. The pattern is taken verbatim.
    """

    if type(text) is not str:
        raise ValueError(
            f"invalid approval rule {text!r}: expected a string, "
            f"got {type(text).__name__}"
        )
    if "(" not in text:
        tool, pattern = text, None
    elif text.endswith(")"):
        tool, pattern = text[:-1].split("(", 1)
        if not pattern:
            raise ValueError(f"invalid approval rule {text!r}: empty argument pattern")
        if pattern.endswith(" ") and "(" not in pattern and ")" not in pattern:
            raise ValueError(f"invalid approval rule {text!r}: empty subject pattern")
    else:
        raise ValueError(
            f"invalid approval rule {text!r}: missing closing parenthesis; "
            "expected 'tool' or 'tool(pattern)'"
        )
    if not tool or "(" in tool or ")" in tool or any(ch.isspace() for ch in tool):
        raise ValueError(
            f"invalid approval rule {text!r}: tool name must be nonempty "
            "with no whitespace or parentheses"
        )
    return ApprovalRule(tool, pattern)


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
    """Capture the deepest existing canonical parent as the execution root."""

    root = os.path.dirname(target)
    while True:
        try:
            root_stat = os.stat(root, follow_symlinks=False)
        except FileNotFoundError:
            parent = os.path.dirname(root)
            if parent == root:
                return None
            root = parent
            continue
        except OSError:
            return None
        if not stat.S_ISDIR(root_stat.st_mode):
            return None
        try:
            target_stat = os.stat(target, follow_symlinks=False)
            target_state: ApprovedPathState = ApprovedPathExisting(
                (target_stat.st_dev, target_stat.st_ino)
            )
        except FileNotFoundError:
            target_state = ApprovedPathAbsent()
        except OSError:
            return None
        return ApprovedPathExecution(
            target=target,
            root=root,
            root_identity=(root_stat.st_dev, root_stat.st_ino),
            target_state=target_state,
        )


def _bind_approved_cwd(cwd: str) -> ApprovedCwdExecution | None:
    try:
        cwd_stat = os.stat(cwd, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISDIR(cwd_stat.st_mode):
        return None
    return ApprovedCwdExecution(cwd, (cwd_stat.st_dev, cwd_stat.st_ino))


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    request_id: str
    tool_call: ToolCall
    label: str | None = None
    child_instance_id: str | None = None
    effective_cwd: str | None = None
    resolved_path: str | None = None
    action: str | None = None
    capability_resolved: bool = True

    @property
    def key(self) -> str | tuple[str, str]:
        if self.child_instance_id is None:
            return self.request_id
        return self.child_instance_id, self.request_id

    def audit_display(self) -> dict[str, object]:
        """Return immutable presentation facts, never executable authority."""

        display: dict[str, object] = {}
        if self.effective_cwd is not None or self.resolved_path is not None:
            display.update(
                {
                    "effective_cwd": self.effective_cwd,
                    "resolved_path": self.resolved_path,
                }
            )
        return display

    def audit_facts(self) -> dict[str, object]:
        """Return registry-resolved authorization facts for durable audit."""

        return {"action": self.action}

    def audit_record(
        self,
    ) -> tuple[str, ToolCall, dict[str, object], dict[str, object]]:
        """Return the validated store input for this approval request."""

        return self.request_id, self.tool_call, self.audit_facts(), self.audit_display()

    def always_allow_rule(self) -> ApprovalRule:
        """Return the tool/action session grant offered for this request."""

        if not self.capability_resolved:
            raise ValueError(
                f"cannot resolve persisted tool call: {self.tool_call.name}"
            )
        return ApprovalRule(self.tool_call.name, action=self.action)

class ApprovalCapability(Protocol):
    """Resolved authorization facts supplied by the tool registry."""

    tool: str
    action: str | None
    subject_field: str | None
    subject_value: object
    binding: object
    arguments: Mapping[str, object]
    path_cwd: str | None


class _AbortSignal(Protocol):
    def is_set(self) -> bool: ...

    async def wait(self) -> None: ...


async def _poll_approval_resolution(
    abort_signal: _AbortSignal,
    *,
    current: Callable[[], Awaitable[tuple[bool, ApprovalDecision | None]]],
    abort_or_winner: Callable[[], Awaitable[ApprovalDecision | None]],
) -> ApprovalDecision | None:
    while True:
        resolved, decision = await current()
        if resolved:
            return decision
        if abort_signal.is_set():
            return await abort_or_winner()
        abort_task = asyncio.create_task(abort_signal.wait())
        poll_task = asyncio.create_task(asyncio.sleep(0.05))
        try:
            done, pending = await asyncio.wait(
                {abort_task, poll_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            abort_task.cancel()
            poll_task.cancel()
            await asyncio.gather(abort_task, poll_task, return_exceptions=True)
            raise
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if abort_task in done:
            return await abort_or_winner()


class ApprovalAbortPolicy(Protocol):
    """Interface shared by top-level and delegated approval policies."""

    def decide(self, capability: ApprovalCapability) -> ApprovalDecision: ...

    async def decide_async(self, capability: ApprovalCapability) -> ApprovalDecision:
        if str(capability.binding) == "path":
            return await asyncio.to_thread(self.decide, capability)
        return self.decide(capability)

    async def prepare_rules(self, resolver: Callable[[ApprovalRule], Awaitable[ApprovalRule]]) -> None: ...

    def consume_execution_binding(self, execution_token: str) -> ApprovedExecution | None: ...

    def cleanup_execution_binding(self, execution_token: str) -> None: ...

    def abort(self, request_id: str) -> bool: ...

    async def abort_or_winner(
        self,
        request_id: str,
        *,
        execution_token: str | None = None,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None: ...


class _ServeApprovalControl(Protocol):
    def request_approval_abort_gate(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[dict[str, str] | None]: ...

    def register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        child_instance_id: str,
    ) -> None: ...

    def cleanup_delegated(
        self, child_instance_id: str
    ) -> Awaitable[object] | None: ...


class ApprovalPolicy(ApprovalAbortPolicy):
    """Choose, persist, and resolve decisions for tool calls."""

    def __init__(
        self,
        *,
        always_allow: Iterable[str | ApprovalRule] = (),
        always_deny: Iterable[str | ApprovalRule] = (),
        always_ask: Iterable[str | ApprovalRule] = (),
        default: ApprovalDecision | str = ApprovalDecision.ASK,
        store: ConversationStore | None = None,
    ) -> None:
        self._rule_resolver: Callable[[str | ApprovalRule], ApprovalRule] | None = None
        self._rule_sources: dict[str, tuple[str | ApprovalRule, ...]] = {}
        self._notices: list[str] = []
        self._session_allow: frozenset[ApprovalRule] = frozenset()
        self.always_allow = always_allow
        self.always_deny = always_deny
        self.always_ask = always_ask
        self.default = _decision(default)
        self._store = store
        self._delegated: dict[
            tuple[str, str], tuple[ApprovalRequest, ConversationStore]
        ] = {}
        self._delegated_resolutions: dict[tuple[str, str], dict[str, str]] = {}
        self._ephemeral: dict[str, tuple[ApprovalRequest, str | None]] = {}
        self._label_resolver: Callable[[ToolCall], Awaitable[str | None]] | None = None
        self._capability_resolver: Callable[[ToolCall], ApprovalCapability] | None = None
        self._serve_control: _ServeApprovalControl | None = None
        self._approval_slots = asyncio.Semaphore(PENDING_APPROVAL_LIMIT)

    def bind_store(self, store: ConversationStore) -> None:
        self._store = store

    async def acquire_approval_slot(self) -> bool:
        if self._serve_control is None:
            return False
        await self._approval_slots.acquire()
        return True

    def release_approval_slot(self) -> None:
        self._approval_slots.release()

    def bind_serve_control(self, control: _ServeApprovalControl) -> None:
        """Permanently route this serve policy's delegated lifetime to control."""
        if self._serve_control is not None and self._serve_control is not control:
            raise RuntimeError("approval policy is already bound to serve control")
        self._serve_control = control

    def _request_serve_abort(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[dict[str, str] | None] | None:
        if self._serve_control is None:
            return None
        return self._serve_control.request_approval_abort_gate(
            request_id,
            child_instance_id=child_instance_id,
            reason=reason,
        )

    @property
    def store(self) -> ConversationStore:
        """Return the exact foreground target store for serve capture."""
        return self._require_store()

    def request_from_store(
        self, request_id: str, tool_call: ToolCall, *, label: str | None = None
    ) -> ApprovalRequest:
        """Resolve trusted display facts on the loop after a strict store read."""
        action = None
        resolved = self._capability_resolver is None
        if self._capability_resolver is not None:
            try:
                action = self._capability_resolver(tool_call).action
                resolved = True
            except (KeyError, TypeError, ValueError):
                resolved = False
        return ApprovalRequest(request_id, tool_call, label=label, action=action, capability_resolved=resolved)

    def bind_label_resolver(
        self, resolver: Callable[[ToolCall], Awaitable[str | None]]
    ) -> None:
        self._label_resolver = resolver

    async def display_label(self, tool_call: ToolCall) -> str | None:
        """Name the call's target for display; derived from the call, never stored."""
        return None if self._label_resolver is None else await self._label_resolver(tool_call)

    def bind_capability_resolver(
        self, resolver: Callable[[ToolCall], ApprovalCapability]
    ) -> None:
        """Use registry resolution when durable calls become approval requests."""

        self._capability_resolver = resolver

    def remember_allow(self, request: ApprovalRequest) -> ApprovalRule:
        """Remember and return a tool/action grant for this running session."""

        rule = request.always_allow_rule()
        if self._rule_resolver is not None:
            rule = self._rule_resolver(rule)
        self._session_allow = self._session_allow | {rule}
        return rule

    @property
    def session_allow(self) -> frozenset[ApprovalRule]:
        """Currently accepted allow rules added by a session approval."""

        return self._session_allow

    def revoke_session_allow(self, rule: ApprovalRule) -> bool:
        """Remove one session grant without changing configured rules or decisions."""

        if rule not in self._session_allow:
            return False
        self._session_allow = self._session_allow - {rule}
        return True

    def clear_session_allow(self) -> frozenset[ApprovalRule]:
        """Remove and return all session grants, preserving configured rules."""

        removed = self._session_allow
        self._session_allow = frozenset()
        return removed

    # The three rule sets accept rule text or parsed rules and always hold
    # parsed rules, so ``policy.always_ask = frozenset()`` keeps neutralising
    # every ask rule, bare or argument-scoped (headless relies on this).

    def _set_rules(
        self, tier: str, rules: Iterable[str | ApprovalRule]
    ) -> None:
        source = tuple(rules)
        resolved = self._resolve_rules(source)
        self._rule_sources[tier] = source
        setattr(self, f"_{tier}", resolved)

    def _resolve_rules(
        self, source: Iterable[str | ApprovalRule]
    ) -> frozenset[ApprovalRule]:
        source = tuple(source)
        parsed = tuple(
            item if isinstance(item, ApprovalRule) else parse_approval_rule(item)
            for item in source
        )
        resolved: set[ApprovalRule] = set()
        for item, rule in zip(source, parsed, strict=True):
            try:
                if self._rule_resolver is not None:
                    rule = self._rule_resolver(rule)
            except ValueError as exc:
                notice = f"approval · dropped rule {item!r}: {exc}"
                if notice not in self._notices:
                    self._notices.append(notice)
                continue
            resolved.add(rule)
        return frozenset(resolved)

    async def prepare_rules(
        self, resolver: Callable[[ApprovalRule], Awaitable[ApprovalRule]]
    ) -> None:
        """Refresh configured and session rules using off-loop canonicalization."""

        for tier in ("always_deny", "always_ask", "always_allow"):
            source = self._rule_sources.get(tier, ())
            parsed = tuple(
                item if isinstance(item, ApprovalRule) else parse_approval_rule(item)
                for item in source
            )
            resolved: set[ApprovalRule] = set()
            for item, rule in zip(source, parsed, strict=True):
                try:
                    resolved.add(await resolver(rule))
                except ValueError as exc:
                    notice = f"approval · dropped rule {item!r}: {exc}"
                    if notice not in self._notices:
                        self._notices.append(notice)
            setattr(self, f"_{tier}", frozenset(resolved))
        self._session_allow = frozenset(
            [await resolver(rule) for rule in self._session_allow]
        )

    def bind_rule_resolver(
        self, resolver: Callable[[str | ApprovalRule], ApprovalRule]
    ) -> None:
        """Resolve every configured and persisted rule through one registry seam."""

        self._rule_resolver = resolver
        for tier in ("always_deny", "always_ask", "always_allow"):
            self._set_rules(tier, self._rule_sources.get(tier, ()))
        self._session_allow = self._resolve_rules(self._session_allow)

    @property
    def always_allow(self) -> frozenset[ApprovalRule]:
        """Effective allow rules from configuration and session grants."""

        return self._always_allow | self._session_allow

    @always_allow.setter
    def always_allow(self, rules: Iterable[str | ApprovalRule]) -> None:
        """Replace the complete allow set, discarding previous session grants."""

        self._set_rules("always_allow", rules)
        self._session_allow = frozenset()

    @property
    def always_deny(self) -> frozenset[ApprovalRule]:
        return self._always_deny

    @always_deny.setter
    def always_deny(self, rules: Iterable[str | ApprovalRule]) -> None:
        self._set_rules("always_deny", rules)

    @property
    def always_ask(self) -> frozenset[ApprovalRule]:
        return self._always_ask

    @always_ask.setter
    def always_ask(self, rules: Iterable[str | ApprovalRule]) -> None:
        self._set_rules("always_ask", rules)

    @property
    def notices(self) -> tuple[str, ...]:
        """Loud configuration notices for rejected rules."""

        return tuple(self._notices)

    def decide(self, capability: ApprovalCapability) -> ApprovalDecision:
        """Match one registry-resolved capability against parsed rules."""

        if capability.tool == "bash":
            decision, _ = self._decide_bash(capability)
            return decision
        if str(capability.binding) == "path":
            cwd = capability.path_cwd
            decision, _ = self._decide_path(
                capability, rule_cwd=cwd, target_cwd=cwd, preserve_raw_restrictions=True
            )
            return decision
        if self._matches(self._always_deny, capability, unreadable=True):
            return ApprovalDecision.DENY
        if self._matches(self._always_ask, capability, unreadable=True):
            return ApprovalDecision.ASK
        if self._matches(self.always_allow, capability, unreadable=False):
            return ApprovalDecision.ALLOW
        return self.default

    def decide_for_child(
        self,
        capability: ApprovalCapability,
        *,
        parent_cwd: str | os.PathLike[str],
        child_cwd: str | os.PathLike[str],
    ) -> ApprovalDecision:
        decision, _binding = self.decide_for_child_with_binding(
            capability, parent_cwd=parent_cwd, child_cwd=child_cwd
        )
        return decision

    def capture_child_binding(
        self,
        capability: ApprovalCapability,
        *,
        child_cwd: str | os.PathLike[str],
    ) -> tuple[ApprovedExecution | None, bool]:
        """Capture the object a human approval is about before display."""

        binding = str(capability.binding)
        if binding == "path":
            value = capability.subject_value
            if not isinstance(value, str):
                return None, True
            try:
                candidate = _canonical_path(value, os.fspath(child_cwd))
            except (OSError, ValueError, RecursionError):
                return None, True
            return _bind_approved_path(candidate), True
        if binding == "cwd":
            return _bind_approved_cwd(os.path.realpath(os.fspath(child_cwd))), True
        return None, False

    def decide_for_child_with_binding(
        self,
        capability: ApprovalCapability,
        *,
        parent_cwd: str | os.PathLike[str],
        child_cwd: str | os.PathLike[str],
    ) -> tuple[ApprovalDecision, ApprovedExecution | None]:
        """Match a delegated call and bind scoped allows to canonical objects."""

        binding_kind = str(capability.binding)
        if binding_kind == "path":
            decision, scoped_target = self._decide_path(
                capability,
                rule_cwd=os.fspath(parent_cwd),
                target_cwd=os.fspath(child_cwd),
            )
            if scoped_target is None:
                return decision, None
            binding = _bind_approved_path(scoped_target)
            if binding is None:
                return ApprovalDecision.ASK, None
            return decision, binding

        if binding_kind == "cwd":
            if capability.tool == "bash":
                decision, scoped_allow = self._decide_bash(
                    capability, allow_scoped=same_physical_path(parent_cwd, child_cwd)
                )
                if not scoped_allow:
                    return decision, None
            else:
                if self._matches(self._always_deny, capability, unreadable=True):
                    return ApprovalDecision.DENY, None
                if self._matches(self._always_ask, capability, unreadable=True):
                    return ApprovalDecision.ASK, None
                same_cwd = same_physical_path(parent_cwd, child_cwd)
                matching_rules = [
                    rule
                    for rule in self.always_allow
                    if (rule.tool != capability.tool or rule.pattern is None or same_cwd)
                    and self._matches(frozenset({rule}), capability, unreadable=False)
                ]
                if not matching_rules:
                    return self.default, None
                if any(rule.pattern is None for rule in matching_rules):
                    return ApprovalDecision.ALLOW, None
            binding = _bind_approved_cwd(os.path.realpath(child_cwd))
            if binding is None:
                return ApprovalDecision.ASK, None
            return ApprovalDecision.ALLOW, binding

        return self.decide(capability), None

    def _decide_bash(
        self, capability: ApprovalCapability, *, allow_scoped: bool = True
    ) -> tuple[ApprovalDecision, bool]:
        """Decide once for both callers; report whether the allow needs cwd binding."""

        deny, ask, allow = (
            {
                rule.pattern
                for rule in rules
                if rule.tool == capability.tool
                and (rule.action is None or rule.action == capability.action)
            }
            for rules in (self._always_deny, self._always_ask, self.always_allow)
        )
        if not (deny or ask or allow):
            return self.default, False
        value = capability.subject_value  # Legacy cmd alone has no canonical approval subject.
        command = value if isinstance(value, str) and value else None
        subjects, allow_subjects = (
            _bash_subjects(command, restrictive=bool(deny or ask))
            if command is not None else (set(), [])
        )
        for patterns, decision in ((deny, ApprovalDecision.DENY), (ask, ApprovalDecision.ASK)):
            if not patterns:
                continue
            if None in patterns or command is None:
                return decision, False
            # fnmatchcase uses atomic groups between stars, so a fixed rule scans subjects
            # without combinatorial backtracking. Keep the original 1a glob semantics.
            if any(
                fnmatch.fnmatchcase(subject, pattern)
                for pattern in patterns if pattern is not None
                for subject in subjects
            ):
                return decision, False
        if None in allow:
            return ApprovalDecision.ALLOW, False
        if allow_scoped and allow and allow_subjects and all(
            any(fnmatch.fnmatchcase(subject, pattern) for pattern in allow if pattern is not None)
            for subject in allow_subjects
        ):
            return ApprovalDecision.ALLOW, True
        return self.default, False

    def _decide_path(
        self,
        capability: ApprovalCapability,
        *,
        rule_cwd: str | None,
        target_cwd: str | None,
        preserve_raw_restrictions: bool = False,
    ) -> tuple[ApprovalDecision, str | None]:
        """Return the canonical target only for an allow that needs child binding."""

        value = capability.subject_value
        try:
            target = _canonical_path(value, target_cwd) if isinstance(value, str) else None
        except (OSError, ValueError, RecursionError):
            target = None
        for rules, decision in (
            (self._always_deny, ApprovalDecision.DENY),
            (self._always_ask, ApprovalDecision.ASK),
            (self.always_allow, ApprovalDecision.ALLOW),
        ):
            result = self._match_path_tier(
                rules,
                capability,
                decision,
                target=target,
                rule_cwd=rule_cwd,
                raw=value if preserve_raw_restrictions and isinstance(value, str) else None,
            )
            if result is not None:
                return result
        return (self.default if target is not None else ApprovalDecision.ASK), None

    @staticmethod
    def _match_path_tier(
        rules: frozenset[ApprovalRule],
        capability: ApprovalCapability,
        decision: ApprovalDecision,
        *,
        target: str | None,
        rule_cwd: str | None,
        raw: str | None,
    ) -> tuple[ApprovalDecision, str | None] | None:
        restrictive = decision is not ApprovalDecision.ALLOW
        unsafe = False
        for rule in sorted(rules, key=lambda candidate: candidate.pattern is not None):
            if rule.tool != capability.tool or (
                rule.action is not None and rule.action != capability.action
            ):
                continue
            if rule.pattern is None:
                return (decision if restrictive or target is not None else ApprovalDecision.ASK), None
            matches = _match_path_pattern(rule.pattern, target, rule_cwd, raw, restrictive)
            if matches is None:
                unsafe = True
            elif matches:
                return decision, None if restrictive else target
        return (ApprovalDecision.ASK, None) if unsafe else None

    @staticmethod
    def _matches(
        rules: frozenset[ApprovalRule],
        capability: ApprovalCapability,
        *,
        unreadable: bool,
    ) -> bool:
        """Report whether one rule tier matches resolved authorization facts."""

        if not rules:
            return False
        value = capability.subject_value
        for rule in rules:
            if rule.tool != capability.tool or (
                rule.action is not None and rule.action != capability.action
            ):
                continue
            if rule.pattern is None:
                return True
            if isinstance(value, str):
                if fnmatch.fnmatchcase(value, rule.pattern):
                    return True
            elif unreadable:
                return True
        return False

    async def pending_requests(self) -> list[ApprovalRequest]:
        """Return strict pending state for decisions and server actions."""
        return await self._collect_pending_requests()

    @staticmethod
    async def _pending_for_store(
        store: ConversationStore,
    ) -> dict[str, ToolCall]:
        pending: dict[str, ToolCall] = {}
        after_seq = 0
        while True:
            page = await store.pending_approval_page(after_seq)
            pending.update(
                {
                    request_id: ToolCall.from_dict(dict(tool_call))
                    for request_id, tool_call in page.items
                }
            )
            if page.next_seq is None:
                return pending
            after_seq = page.next_seq

    def _display_request(
        self, request_id: str, tool_call: ToolCall
    ) -> ApprovalRequest:
        action = None
        capability_resolved = self._capability_resolver is None
        if self._capability_resolver is not None:
            try:
                action = self._capability_resolver(tool_call).action
                capability_resolved = True
            except (KeyError, TypeError, ValueError):
                capability_resolved = False
        return ApprovalRequest(
            request_id,
            tool_call,
            action=action,
            capability_resolved=capability_resolved,
        )

    def pending_requests_for_display_now(self) -> list[ApprovalRequest]:
        """Synchronous resident snapshot of pending approvals for display.

        A resumed session's durable approvals are not announced by the policy
        change hook, and the first off-loop refresh has not run yet. This reads
        the resident branch with no off-loop yield (like approval_state_now), so
        the card shows at once; the async refresh reconciles.
        """
        requests: list[ApprovalRequest] = []
        store = self._store
        if store is not None:
            after_seq = 0
            while True:
                page = store.pending_approval_page_now(after_seq)
                requests.extend(
                    self._display_request(request_id, ToolCall.from_dict(dict(tool_call)))
                    for request_id, tool_call in page.items
                )
                if page.next_seq is None:
                    break
                after_seq = page.next_seq
        for (_child_id, request_id), (
            request,
            delegated_store,
        ) in list(self._delegated.items()):
            state = delegated_store.approval_state_now(request_id)
            if state is not None and state[1] is None:
                requests.append(request)
        requests.extend(
            request
            for request, decision in self._ephemeral.values()
            if decision is None
        )
        return requests

    async def _collect_pending_requests(self) -> list[ApprovalRequest]:
        store = self._require_store()
        requests: list[ApprovalRequest] = []
        for request_id, tool_call in (await self._pending_for_store(store)).items():
            requests.append(self._display_request(request_id, tool_call))
        delegated_pending: dict[ConversationStore, dict[str, ToolCall]] = {}
        for (child_id, request_id), (request, delegated_store) in list(
            self._delegated.items()
        ):
            if delegated_store not in delegated_pending:
                delegated_pending[delegated_store] = await self._pending_for_store(
                    delegated_store
                )
            pending = delegated_pending[delegated_store]
            if request_id not in pending:
                resolution = await delegated_store.approval_resolution(request_id)
                if resolution is not None:
                    self._delegated_resolutions[(child_id, request_id)] = resolution
                self._delegated.pop((child_id, request_id), None)
            else:
                requests.append(request)
        requests.extend(
            request
            for request, decision in self._ephemeral.values()
            if decision is None
        )
        return requests

    def register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        *,
        child_instance_id: str | None = None,
    ) -> None:
        """Expose a child request without writing it into this store."""

        child_id = child_instance_id or request.child_instance_id or store.session_id
        if self._serve_control is not None:
            self._serve_control.register_delegated(request, store, child_id)
            return
        key = (child_id, request.request_id)
        if key in self._delegated:
            return
        self._delegated_resolutions.pop(key, None)
        self._delegated[key] = (
            ApprovalRequest(
                request.request_id,
                request.tool_call,
                label=request.label,
                child_instance_id=child_id,
                effective_cwd=request.effective_cwd,
                resolved_path=request.resolved_path,
                action=request.action,
            ),
            store,
        )

    def cleanup_delegated(self, child_instance_id: str) -> Awaitable[object] | None:
        """Resolve and remove all delegated requests owned by one child."""

        if self._serve_control is not None:
            return self._serve_control.cleanup_delegated(child_instance_id)
        for key, (request, store) in list(self._delegated.items()):
            if not child_instance_in_subtree(key[0], child_instance_id):
                continue
            try:
                store.resolve_approval(request.request_id, ApprovalDecision.DENY.value)
            except ValueError:
                pass
            finally:
                # Same-instance read-after-own-write: resolve_approval just wrote
                # on this thread, so the resident *_now seam has the resolution.
                resolution = store.approval_resolution_now(request.request_id)
                if resolution is not None:
                    self._delegated_resolutions[key] = resolution
                self._delegated.pop(key, None)
        return None

    def approve(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> bool:
        return self.resolve(
            request_id,
            ApprovalDecision.ALLOW,
            child_instance_id=child_instance_id,
        )

    def deny(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> bool:
        return self.resolve(
            request_id,
            ApprovalDecision.DENY,
            child_instance_id=child_instance_id,
        )

    def abort(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> bool:
        delegated = self._delegated_entry(request_id, child_instance_id)
        if delegated is not None:
            return delegated[1].resolve_approval(
                delegated[0].request_id, "abort", reason=reason
            )
        if isinstance(request_id, tuple):
            return False
        ephemeral = self._ephemeral.get(request_id)
        if ephemeral is not None:
            self._ephemeral[request_id] = (ephemeral[0], "abort")
            return True
        store = self._require_store()
        return store.resolve_approval(request_id, "abort", reason=reason)

    async def abort_or_winner(
        self,
        request_id: str,
        *,
        execution_token: str | None = None,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None:
        del execution_token, capability
        if self._request_serve_abort(request_id) is not None:
            return None
        delegated = self._delegated_entry(request_id, None)
        if delegated is not None:
            delegated[1].resolve_approval(delegated[0].request_id, "abort")
            # Sync resident read: this handler runs inside tool cancellation, so
            # it must not await. resolve_approval wrote on this thread, so the
            # memoized `*_now` seam already reflects the winning decision.
            state = delegated[1].approval_state_now(delegated[0].request_id)
            return _resolved_decision(state[1] if state is not None else None)
        ephemeral = self._ephemeral.get(request_id)
        if ephemeral is not None:
            self._ephemeral[request_id] = (ephemeral[0], "abort")
            return None
        store = self._require_store()
        store.resolve_approval(request_id, "abort")
        state = store.approval_state_now(request_id)
        return _resolved_decision(state[1] if state is not None else None)

    async def durable_resolution(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> dict[str, str] | None:
        key = (
            request_id
            if isinstance(request_id, tuple)
            else (child_instance_id, request_id)
            if child_instance_id is not None
            else None
        )
        if key is not None and key in self._delegated_resolutions:
            return dict(self._delegated_resolutions[key])
        delegated = self._delegated_entry(request_id, child_instance_id)
        store = delegated[1] if delegated is not None else self._store
        raw_id = delegated[0].request_id if delegated is not None else request_id
        if store is None or isinstance(raw_id, tuple):
            return None
        state = await store.approval_state(raw_id)
        if state is None or state[1] is None:
            return None
        if state[1] != "abort":
            return {"request_id": raw_id, "decision": state[1]}
        return await store.approval_resolution(raw_id)

    async def abort_open_requests(self, reason: str = "turn_canceled") -> list[ToolCall]:
        """Close this session's durable requests that are still open.

        Called as a turn starts: only one turn runs at a time, so an open
        request belongs to a turn that ended without an answer (the process
        died). Serve settles it through its approval lifecycle, which publishes
        ``approval_end``. Returns the calls that this abort closed.
        """
        store = self._store
        if store is None:
            return []
        closed: list[ToolCall] = []
        after_seq = 0
        while True:
            # Resident read: no thread hop on the common path with nothing open.
            page = store.pending_approval_page_now(after_seq)
            for request_id, tool_call in page.items:
                gate = self._request_serve_abort(request_id, reason=reason)
                if gate is not None:
                    await gate
                else:
                    await store.resolve_approval_async(request_id, "abort", reason=reason)
                state = store.approval_state_now(request_id)
                if state is not None and state[1] == "abort":
                    closed.append(ToolCall.from_dict(dict(tool_call)))
            if page.next_seq is None:
                return closed
            after_seq = page.next_seq

    async def durable_decision(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> str | None:
        resolution = await self.durable_resolution(
            request_id, child_instance_id=child_instance_id
        )
        return None if resolution is None else resolution["decision"]

    def resolve(
        self,
        request_id: str | tuple[str, str],
        decision: ApprovalDecision | str,
        *,
        child_instance_id: str | None = None,
    ) -> bool:
        resolved = _decision(decision)
        if resolved is ApprovalDecision.ASK:
            raise ValueError("approval resolution must allow or deny")
        delegated = self._delegated_entry(request_id, child_instance_id)
        if delegated is not None:
            return delegated[1].resolve_approval(
                delegated[0].request_id, resolved.value
            )
        if isinstance(request_id, tuple):
            return False
        ephemeral = self._ephemeral.get(request_id)
        if ephemeral is not None:
            self._ephemeral[request_id] = (ephemeral[0], resolved.value)
            return True
        store = self._require_store()
        return store.resolve_approval(request_id, resolved.value)

    def _delegated_entry(
        self,
        request_id: str | tuple[str, str],
        child_instance_id: str | None,
    ) -> tuple[ApprovalRequest, ConversationStore] | None:
        if isinstance(request_id, tuple):
            return self._delegated.get(request_id)
        if child_instance_id is not None:
            return self._delegated.get((child_instance_id, request_id))
        # A bare id names the foreground store when it owns one; otherwise it may
        # name a unique delegated request (resident sync read, like main's
        # approval_states() check, no off-loop yield).
        if request_id in self._ephemeral:
            return None
        if self._store is not None and self._store.approval_state_now(request_id) is not None:
            return None
        matches = [
            delegated
            for (_child_id, delegated_id), delegated in self._delegated.items()
            if delegated_id == request_id
        ]
        return matches[0] if len(matches) == 1 else None

    async def prepare(
        self,
        tool_call: ToolCall,
        *,
        capability: ApprovalCapability,
    ) -> ApprovalRequest | None:
        """Build an ask request for atomic persistence with its assistant anchor."""

        store = self._require_store()
        state = await store.approval_state(tool_call.id)
        if state is not None:
            if state[0] != tool_call:
                raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
            return None
        if await self.decide_async(capability) is ApprovalDecision.ASK:
            return ApprovalRequest(
                tool_call.id,
                tool_call,
                action=capability.action,
            )
        return None

    async def authorize(
        self,
        tool_call: ToolCall,
        abort_signal: _AbortSignal,
        *,
        persist_request: bool = True,
        capability: ApprovalCapability,
        on_pending: Callable[[], None] | None = None,
    ) -> ApprovalDecision | None:
        store = self._require_store()
        state = store.approval_state_now(tool_call.id)
        decision = ApprovalDecision.ASK
        if state is None:
            decision = await self.decide_async(capability)
            state = store.approval_state_now(tool_call.id)
        if state is not None:
            if state[0] != tool_call:
                raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
            if state[1] == ApprovalDecision.ALLOW.value:
                return ApprovalDecision.ALLOW
            if state[1] == ApprovalDecision.DENY.value:
                return ApprovalDecision.DENY
        else:
            action = capability.action
            if decision is not ApprovalDecision.ASK:
                return decision
            if persist_request:
                store.append_message_with_approval_requests(
                    Message(
                        MessageRole.ASSISTANT,
                        [ToolUseContent(tool_call)],
                        metadata={"response_state": ASSISTANT_RESPONSE_SYNTHETIC},
                    ),
                    [
                        (
                            tool_call.id,
                            tool_call,
                            ApprovalRequest(
                                tool_call.id,
                                tool_call,
                                action=capability.action,
                            ).audit_facts(),
                            {},
                        )
                    ],
                )
            else:
                self._ephemeral[tool_call.id] = (
                    ApprovalRequest(tool_call.id, tool_call, action=action),
                    None,
                )

        if on_pending is not None:
            on_pending()

        async def current() -> tuple[bool, ApprovalDecision | None]:
            ephemeral = self._ephemeral.get(tool_call.id)
            if ephemeral is not None and ephemeral[1] is not None:
                return True, _resolved_decision(ephemeral[1])
            state = await store.approval_state(tool_call.id)
            if state is not None and state[1] is not None:
                return True, _resolved_decision(state[1])
            if store.closed:
                # A closed store can never resolve this approval; stop polling
                # and let the turn finish, as main did when the closed read raised.
                return True, None
            return False, None

        return await _poll_approval_resolution(
            abort_signal,
            current=current,
            abort_or_winner=lambda: self._resolve_abort_or_winner(
                tool_call.id, capability=capability
            ),
        )

    def forget_ephemeral(self, request_id: str) -> None:
        """Remove one non-durable approval after its owner finishes."""

        self._ephemeral.pop(request_id, None)

    async def _resolve_abort_or_winner(
        self,
        request_id: str,
        *,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None:
        settlement = self._request_serve_abort(request_id)
        if settlement is None:
            return await self.abort_or_winner(request_id, capability=capability)
        resolution = await asyncio.shield(settlement)
        return _resolved_decision(
            resolution["decision"] if resolution is not None else None
        )

    def _require_store(self) -> ConversationStore:
        if self._store is None:
            raise RuntimeError("approval policy requires a conversation store")
        return self._store


def _decision(value: ApprovalDecision | str) -> ApprovalDecision:
    try:
        return ApprovalDecision(value)
    except ValueError as exc:
        raise ValueError(f"invalid approval decision: {value}") from exc


def _resolved_decision(value: str | None) -> ApprovalDecision | None:
    if value == ApprovalDecision.ALLOW.value:
        return ApprovalDecision.ALLOW
    if value == ApprovalDecision.DENY.value:
        return ApprovalDecision.DENY
    return None


def canceled_result(tool_call_id: str, text: str | None = None) -> ToolResult:
    return ToolResult(tool_call_id, text or "tool execution canceled", True, is_canceled=True)

