"""User-configured lifecycle hooks."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import stat
import tomllib
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from ..storage_format import reject_unknown_keys
from .process_env import is_credential_env_name, subprocess_env
from .process.shell import create_tool_subprocess_shell


HookEvent = Literal[
    "session_start",
    "user_prompt_submit",
    "pre_tool",
    "post_tool",
    "stop",
    "notification",
]
HOOK_EVENTS = frozenset(
    {"session_start", "user_prompt_submit", "pre_tool", "post_tool", "stop", "notification"}
)
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_TIMEOUT_SECONDS = 60.0
HOOK_OUTPUT_LIMIT = 2048
# stdout of session_start, post_tool, and stop hooks: read to EOF, keep this much.
HOOK_STDOUT_LIMIT = 16 * 1024
HOOK_CONTEXT_LIMIT = 8192
FEEDBACK_EVENTS = frozenset({"session_start", "post_tool", "stop"})
PROJECT_HOOKS_TRUST_FILE = "project-hooks.toml"
PROJECT_HOOKS_FILE_LIMIT = 64 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
HOOK_EVENT_STRING_LIMIT = 4096
HOOK_EVENT_COLLECTION_LIMIT = 64
HOOK_EVENT_DEPTH_LIMIT = 8
HOOK_EVENT_PAYLOAD_LIMIT = 64 * 1024
HOOK_ACTIVE_ENV = "ZETA_HOOK_ACTIVE"
HOOK_TRUNCATION_MARKER = "...[truncated]"
_ANSI_ESCAPE_RE = re.compile(
    r"(?:\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b\][^\x07]*(?:\x07|\x1b\\)"
    r"|\x1b[@-_]"
    r"|\x9b[0-?]*[ -/]*[@-~]"
    r"|\x9d[^\x07]*(?:\x07|\x1b\\))",
    re.DOTALL,
)


class HookConfigError(ValueError):
    """Raised when hooks.toml does not match the supported schema."""


@dataclass(frozen=True, slots=True)
class Hook:
    event: HookEvent
    command: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    tools: tuple[str, ...] = ()
    on_error: Literal["allow", "deny"] = "allow"
    # Set only for a trusted project hook: it runs in this checkout root.
    project_root: Path | None = None

    def matches(self, event: str, tool: str | None = None) -> bool:
        if self.event != event:
            return False
        return tool is None or not self.tools or tool in self.tools

    @property
    def source(self) -> str:
        return "global hooks.toml" if self.project_root is None else "project .zeta/hooks.toml"

    def status_entry(self) -> str:
        entry = f"{self.event}: {self.command} (on_error = \"{self.on_error}\")"
        return entry if self.project_root is None else f"project {entry}"


@dataclass(frozen=True, slots=True)
class _CommandResult:
    returncode: int | None
    stderr: str
    timed_out: bool = False
    stdout: bytes = b""
    stdout_truncated: bool = False


class _ProjectHooksRefused(Exception):
    """The project hook file exists but is not a plain readable file."""


def load_hooks(
    home: str | Path, *, enabled: bool = True, project_root: Path | None = None
) -> HookManager:
    """Load global hooks.toml and, when pinned as trusted, the project's .zeta/hooks.toml."""

    if not enabled or os.environ.get(HOOK_ACTIVE_ENV) == "1":
        return HookManager((), session_id="")
    path = Path(home) / "hooks.toml"
    hooks: tuple[Hook, ...] = ()
    if path.exists():
        try:
            document = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise HookConfigError(f"invalid hook config {path}: {exc}") from exc
        except OSError as exc:
            raise HookConfigError(f"could not read hook config {path}: {exc}") from exc
        hooks = _parse_hooks(document, path)
    project_hooks, project_status = _load_project_hooks(Path(home), project_root)
    return HookManager(hooks + project_hooks, session_id="", project_status=project_status)


def _load_project_hooks(
    home: Path, project_root: Path | None
) -> tuple[tuple[Hook, ...], tuple[str, ...]]:
    """Run project hooks only when the operator pinned this exact root and file content.

    The pin lives in the operator-owned home, never in the project. The file is read
    once: the bytes that match the pin are the bytes that are parsed, so a file that
    changes after the check cannot run.
    """

    if project_root is None:
        return (), ()
    root = project_root.resolve()
    config_dir = root / ".zeta"
    if config_dir.resolve() == home.resolve():
        return (), ()
    path = config_dir / "hooks.toml"
    try:
        content = _read_project_hooks(config_dir)
    except _ProjectHooksRefused as exc:
        return (), (f"project {path}: not run ({exc})",)
    if content is None:
        return (), ()
    digest = hashlib.sha256(content).hexdigest()
    trust_path = home / PROJECT_HOOKS_TRUST_FILE
    if _trust_pins(trust_path).get(str(root)) != digest:
        untrusted = (
            f"project {path}: untrusted, not run; to run it, pin root = \"{root}\" "
            f"and sha256 = \"{digest}\" in {trust_path}"
        )
        return (), (untrusted,)
    try:
        document = tomllib.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise HookConfigError(f"invalid hook config {path}: {exc}") from exc
    return tuple(replace(hook, project_root=root) for hook in _parse_hooks(document, path)), ()


def _read_project_hooks(config_dir: Path) -> bytes | None:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        dir_fd = os.open(config_dir, flags | os.O_DIRECTORY)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _ProjectHooksRefused(".zeta is not a plain directory") from exc
    try:
        try:
            fd = os.open("hooks.toml", flags | os.O_NONBLOCK, dir_fd=dir_fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise _ProjectHooksRefused("hooks.toml is not a plain file") from exc
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise _ProjectHooksRefused("hooks.toml is not a plain file")
            content = handle.read(PROJECT_HOOKS_FILE_LIMIT + 1)
    finally:
        os.close(dir_fd)
    if len(content) > PROJECT_HOOKS_FILE_LIMIT:
        raise _ProjectHooksRefused(f"hooks.toml is over {PROJECT_HOOKS_FILE_LIMIT} bytes")
    return content


def _trust_pins(path: Path) -> dict[str, str]:
    """Read ``[[project]] root, sha256`` pins from the operator's home."""

    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as exc:
        raise HookConfigError(f"invalid project hook trust {path}: {exc}") from exc
    except OSError as exc:
        raise HookConfigError(f"could not read project hook trust {path}: {exc}") from exc
    entries = document.get("project", [])
    if set(document) - {"project"} or type(entries) is not list:
        raise HookConfigError(f"invalid project hook trust {path}: expected [[project]] tables")
    pins: dict[str, str] = {}
    for index, entry in enumerate(entries):
        root = entry.get("root") if type(entry) is dict else None
        digest = entry.get("sha256") if type(entry) is dict else None
        if (
            type(entry) is not dict
            or set(entry) != {"root", "sha256"}
            or type(root) is not str
            or not os.path.isabs(root)
            or type(digest) is not str
            or _SHA256_RE.fullmatch(digest) is None
            or root in pins
        ):
            raise HookConfigError(
                f"invalid project hook trust {path}: project {index} needs a unique absolute "
                "root and a lowercase hex sha256"
            )
        pins[root] = digest
    return pins


def _parse_hooks(document: object, path: Path) -> tuple[Hook, ...]:
    if type(document) is not dict:
        raise HookConfigError(f"invalid hook config {path}: expected a table")
    try:
        reject_unknown_keys(document, "hook_config")
    except ValueError as exc:
        raise HookConfigError(f"invalid hook config {path}: {exc}") from exc
    entries = document.get("hook", [])
    if type(entries) is not list:
        raise HookConfigError(f"invalid hook config {path}: hook must be an array")
    hooks: list[Hook] = []
    for index, entry in enumerate(entries):
        if type(entry) is not dict:
            raise HookConfigError(f"invalid hook config {path}: hook {index} must be a table")
        try:
            reject_unknown_keys(entry, "hook_record")
        except ValueError as exc:
            raise HookConfigError(
                f"invalid hook config {path}: hook {index}: {exc}"
            ) from exc
        event = entry.get("event")
        command = entry.get("command")
        if type(event) is not str or event not in HOOK_EVENTS:
            raise HookConfigError(f"invalid hook config {path}: hook {index} has an unknown event")
        if type(command) is not str or not command.strip():
            raise HookConfigError(f"invalid hook config {path}: hook {index} needs a command")
        timeout = entry.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise HookConfigError(f"invalid hook config {path}: hook {index} timeout is invalid")
        on_error = entry.get("on_error", "allow")
        if type(on_error) is not str or on_error not in {"allow", "deny"}:
            raise HookConfigError(
                f"invalid hook config {path}: hook {index} on_error must be \"allow\" or \"deny\""
            )
        if "on_error" in entry and event != "pre_tool":
            raise HookConfigError(
                f"invalid hook config {path}: hook {index} on_error only applies to pre_tool hooks"
            )
        raw_tools = entry.get("tools", [])
        if type(raw_tools) is not list or any(type(tool) is not str or not tool for tool in raw_tools):
            raise HookConfigError(f"invalid hook config {path}: hook {index} tools is invalid")
        if "tools" in entry and event not in {"pre_tool", "post_tool"}:
            raise HookConfigError(f"invalid hook config {path}: hook {index} tools only applies to tool events")
        hooks.append(
            Hook(
                event=event,
                command=command,
                timeout_seconds=min(float(timeout), MAX_TIMEOUT_SECONDS),
                tools=tuple(raw_tools),
                on_error=on_error,
            )
        )
    return tuple(hooks)


class HookManager:
    """Run configured hooks; only bounded, explicit feedback reaches the model.

    Feedback is one JSON object on stdout of a hook that exits 0:
    ``{"decision": "block", "reason": ...}`` from post_tool and stop hooks, and
    ``{"additional_context": ...}`` from session_start hooks. Any other stdout is ignored.
    """

    def __init__(
        self,
        hooks: tuple[Hook, ...],
        *,
        session_id: str,
        notice_sink: Callable[[str], None] | None = None,
        project_status: tuple[str, ...] = (),
    ) -> None:
        self.hooks = hooks
        self.session_id = session_id
        self.notice_sink = notice_sink
        # Session-scoped live notices about feedback; never model context. The loop binds it.
        self.diagnostic_sink: Callable[[str], None] | None = None
        self._project_status = project_status
        self._tasks: set[asyncio.Task[Any]] = set()
        self._session_context: asyncio.Task[tuple[tuple[str, str], ...]] | None = None
        self._post_tool_feedback: list[tuple[str, asyncio.Task[str | None]]] = []

    @property
    def status_entries(self) -> tuple[str, ...]:
        return tuple(hook.status_entry() for hook in self.hooks) + self._project_status

    def bind_session(self, session_id: str) -> None:
        self.session_id = session_id

    async def pre_tool(self, tool: str, args: dict[str, Any]) -> bool | str:
        """Run blocking pre-tool hooks through the existing ToolRegistry seam."""

        for hook in self._matching("pre_tool", tool):
            result = await self._run(hook, {"tool": tool, "args": args})
            if result.returncode == 0:
                continue
            if result.returncode == 2:
                reason = result.stderr.strip() or "hook denied tool"
                self.notice(f"hook denied pre_tool: {reason}")
                return reason
            failure = self._failure_message("pre_tool", result)
            if hook.on_error == "deny":
                # Never put the hook command in the reason: it can contain
                # secrets, and the reason reaches the model and transcripts.
                reason = f"{failure}; on_error = \"deny\""
                self.notice(reason)
                return reason
            self.notice(failure)
        return True

    def user_prompt_submit(self, prompt: str) -> None:
        self.emit("user_prompt_submit", {"prompt": prompt})

    def session_start(self) -> None:
        """Start session_start hooks without delaying startup; ``begin_turn`` takes their context."""

        hooks = self._matching("session_start")
        if hooks:
            self._session_context = self._track(self._session_contexts(hooks))

    async def begin_turn(self) -> tuple[tuple[str, str], ...]:
        """Return pending session_start context once, as (source, text) pairs.

        Feedback of post_tool hooks from an earlier, interrupted batch is dropped:
        it must not reach a later model call as if it were about the new batch.
        """

        self._post_tool_feedback.clear()
        task, self._session_context = self._session_context, None
        if task is None:
            return ()
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                self._session_context = task
            raise

    def post_tool(self, tool: str, result_summary: str) -> None:
        """Start post_tool hooks; ``take_post_tool_feedback`` collects their decisions."""

        payload = {"tool": tool, "result_summary": result_summary}
        for hook in self._matching("post_tool", tool):
            self._post_tool_feedback.append((tool, self._track(self._feedback(hook, payload))))

    async def take_post_tool_feedback(self) -> tuple[tuple[str, str], ...]:
        """Wait for this batch's post_tool hooks; return (tool, reason) for each block."""

        pending, self._post_tool_feedback = self._post_tool_feedback, []
        feedback: list[tuple[str, str]] = []
        for tool, task in pending:
            # A cancelled turn stops waiting; the hook still settles and close() reaps it.
            reason = await asyncio.shield(task)
            if reason is not None:
                feedback.append((tool, reason))
        return tuple(feedback)

    async def stop(self, *, retried: bool) -> str | None:
        """Run stop hooks when the agent ends its reply; return the joined block reasons."""

        hooks = self._matching("stop")
        if not hooks:
            return None
        reasons = await asyncio.gather(
            *(self._feedback(hook, {"retried": retried}) for hook in hooks)
        )
        return "\n".join(reason for reason in reasons if reason is not None) or None

    def notification(self, kind: str) -> None:
        """The operator is needed; ``kind`` is a closed word, never tool or provider text."""
        self.emit("notification", {"kind": kind})

    def emit(self, event: HookEvent, payload: Mapping[str, Any]) -> None:
        for hook in self._matching(event, payload.get("tool")):
            self._track(self._run_nonblocking(hook, payload))

    def _track[T](self, coroutine: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _session_contexts(self, hooks: tuple[Hook, ...]) -> tuple[tuple[str, str], ...]:
        contexts = await asyncio.gather(*(self._feedback(hook, {}) for hook in hooks))
        return tuple(
            (hook.source, context)
            for hook, context in zip(hooks, contexts, strict=True)
            if context is not None
        )

    async def _feedback(self, hook: Hook, payload: Mapping[str, Any]) -> str | None:
        result = await self._run(hook, payload)
        if result.returncode != 0:
            self.notice(self._failure_message(hook.event, result))
            return None
        output = result.stdout.strip()
        if not output.startswith(b"{"):
            return None  # ordinary output stays outside model context
        session_start = hook.event == "session_start"
        expected = (
            '{"additional_context": "..."}' if session_start
            else '{"decision": "block", "reason": "..."}'
        )
        if result.stdout_truncated:
            self.diagnostic(f"hook {hook.event} output ignored: over {HOOK_STDOUT_LIMIT} bytes")
            return None
        try:
            value = json.loads(output)
        except (ValueError, RecursionError):
            return None  # not one JSON object zeta can read: ordinary output
        if type(value) is not dict:
            return None
        if session_start:
            text = value.get("additional_context")
            if set(value) == {"additional_context"} and type(text) is str and text.strip():
                return _sanitize_text(text.strip(), limit=HOOK_CONTEXT_LIMIT)
        else:
            text = value.get("reason")
            if (
                set(value) == {"decision", "reason"}
                and value["decision"] == "block"
                and type(text) is str
                and text.strip()
            ):
                return _sanitize_text(text.strip())
        if set(value) & {"additional_context", "decision", "reason"}:
            self.diagnostic(f"hook {hook.event} output ignored: expected exactly {expected}")
        return None

    async def close(self) -> None:
        while tasks := tuple(self._tasks):
            await asyncio.gather(*tasks, return_exceptions=True)
            self._tasks.difference_update(tasks)

    def _matching(self, event: str, tool: object = None) -> tuple[Hook, ...]:
        tool_name = tool if isinstance(tool, str) else None
        return tuple(hook for hook in self.hooks if hook.matches(event, tool_name))

    async def _run_nonblocking(
        self, hook: Hook, payload: Mapping[str, Any]
    ) -> None:
        result = await self._run(hook, payload)
        if result.returncode != 0:
            self.notice(self._failure_message(hook.event, result))

    async def _run(self, hook: Hook, payload: Mapping[str, Any]) -> _CommandResult:
        event = {"event": hook.event, "session_id": self.session_id, **payload}
        overrides = {"ZETA_SESSION_ID": self.session_id, HOOK_ACTIVE_ENV: "1"}
        environment = await asyncio.to_thread(subprocess_env, overrides)
        if hook.project_root is not None:
            # A project hook never receives credentials, not even operator passthroughs.
            environment = {
                name: value
                for name, value in environment.items()
                if name in overrides or not is_credential_env_name(name)
            }
        output = _event_payload(event)
        capture = hook.event in FEEDBACK_EVENTS
        try:
            process = await create_tool_subprocess_shell(
                hook.command,
                cwd=hook.project_root,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE if capture else asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env=environment,
            )
        except OSError as exc:
            return _CommandResult(None, _sanitize_text(str(exc)))

        stdin, stderr = process.stdin, process.stderr
        assert stdin is not None and stderr is not None
        stderr_task = asyncio.create_task(_read_bounded(stderr, HOOK_OUTPUT_LIMIT))
        stdout_task = (
            asyncio.create_task(_read_bounded(process.stdout, HOOK_STDOUT_LIMIT))
            if capture and process.stdout is not None
            else None
        )
        readers = (stderr_task,) if stdout_task is None else (stderr_task, stdout_task)
        completed = False

        async def stop_and_close_pipes() -> None:
            # Stop before closing stderr: its open pipe keeps the group owned.
            try:
                await process.stop(grace=0)
            except OSError:
                if process.returncode is None:
                    raise
                # The owner already reaped and reported the observation error from wait().
            process.close_pipes()
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)

        try:
            try:
                async with asyncio.timeout(hook.timeout_seconds):
                    try:
                        stdin.write(output)
                        await stdin.drain()
                    except (BrokenPipeError, ConnectionResetError):
                        # A hook may exit without reading stdin; its exit status still decides.
                        pass
                    finally:
                        stdin.close()
                    returncode = await process.wait()
                    stderr_bytes, stderr_truncated = await stderr_task
                    stdout, stdout_truncated = (
                        (b"", False) if stdout_task is None else await stdout_task
                    )
                    result = _CommandResult(
                        returncode,
                        _sanitize_text(
                            stderr_bytes.decode(errors="replace"), truncated=stderr_truncated
                        ),
                        stdout=stdout,
                        stdout_truncated=stdout_truncated,
                    )
            except TimeoutError:
                return _CommandResult(None, "", timed_out=True)
            completed = True
            return result
        except OSError as exc:
            return _CommandResult(None, _sanitize_text(str(exc)))
        finally:
            if not completed:
                cleanup = asyncio.create_task(stop_and_close_pipes())
                cancelled = None
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        cancelled = exc
                cleanup.result()
                if cancelled is not None:
                    raise cancelled

    def diagnostic(self, message: str) -> None:
        """Tell the user about hook feedback zeta did not use; the model never sees it."""
        text = _sanitize_text(message).replace("\n", " ")
        if self.diagnostic_sink is not None:
            self.diagnostic_sink(text)
        else:
            self.notice(text)

    def notice(self, message: str) -> None:
        if self.notice_sink is not None:
            self.notice_sink(_sanitize_text(message).replace("\n", " ") or "hook failed")

    @staticmethod
    def _failure_message(event: str, result: _CommandResult) -> str:
        if result.timed_out:
            return f"hook {event} timed out"
        if result.returncode is None:
            detail = f": {result.stderr}" if result.stderr else ""
            return f"hook {event} failed to start{detail}"
        return f"hook {event} failed with exit {result.returncode}"


def _bound_event(event: Mapping[str, Any]) -> dict[str, Any]:
    truncations: list[dict[str, Any]] = []

    def bound(value: Any, path: str, depth: int) -> Any:
        if isinstance(value, str):
            if len(value) <= HOOK_EVENT_STRING_LIMIT:
                return value
            truncations.append(
                {
                    "path": path,
                    "kind": "string",
                    "original_length": len(value),
                    "limit": HOOK_EVENT_STRING_LIMIT,
                }
            )
            return value[:HOOK_EVENT_STRING_LIMIT]
        if depth >= HOOK_EVENT_DEPTH_LIMIT:
            if isinstance(value, Mapping):
                truncations.append(
                    {
                        "path": path,
                        "kind": "mapping",
                        "original_length": len(value),
                        "limit": 0,
                    }
                )
                return {}
            if isinstance(value, (list, tuple)):
                truncations.append(
                    {
                        "path": path,
                        "kind": "collection",
                        "original_length": len(value),
                        "limit": 0,
                    }
                )
                return []
        if isinstance(value, Mapping):
            bounded: dict[Any, Any] = {}
            truncated = False
            for index, (key, item) in enumerate(value.items()):
                if index >= HOOK_EVENT_COLLECTION_LIMIT:
                    truncated = True
                    break
                key_path = f"{path}[key {index}]"
                bounded_key = bound(key, key_path, depth + 1)
                item_path = (
                    f"{path}.{bounded_key}"
                    if isinstance(bounded_key, str)
                    else f"{path}[{index}]"
                )
                bounded[bounded_key] = bound(item, item_path, depth + 1)
            if truncated:
                truncations.append(
                    {
                        "path": path,
                        "kind": "mapping",
                        "original_length": len(value),
                        "limit": HOOK_EVENT_COLLECTION_LIMIT,
                    }
                )
            return bounded
        if isinstance(value, (list, tuple)):
            bounded = [
                bound(item, f"{path}[{index}]", depth + 1)
                for index, item in enumerate(value[:HOOK_EVENT_COLLECTION_LIMIT])
            ]
            if len(value) > HOOK_EVENT_COLLECTION_LIMIT:
                truncations.append(
                    {
                        "path": path,
                        "kind": "collection",
                        "original_length": len(value),
                        "limit": HOOK_EVENT_COLLECTION_LIMIT,
                    }
                )
            return bounded
        return value

    bounded_event = bound(event, "$", 0)
    if truncations:
        bounded_event["_truncated"] = True
        bounded_event["_truncations"] = truncations
    return bounded_event


def _event_payload(event: Mapping[str, Any]) -> bytes:
    bounded_event = _bound_event(event)
    output = json.dumps(bounded_event, separators=(",", ":")).encode() + b"\n"
    if len(output) <= HOOK_EVENT_PAYLOAD_LIMIT:
        return output

    minimal_event = {
        "event": bounded_event["event"],
        "session_id": bounded_event["session_id"],
        "_truncated": True,
        "_truncations": [
            {
                "path": "$",
                "kind": "payload",
                "original_length": len(output),
                "limit": HOOK_EVENT_PAYLOAD_LIMIT,
            }
        ],
    }
    return json.dumps(minimal_event, separators=(",", ":")).encode() + b"\n"


def _sanitize_text(
    text: str, *, truncated: bool = False, limit: int = HOOK_OUTPUT_LIMIT
) -> str:
    text = _ANSI_ESCAPE_RE.sub("", text)
    text = "".join(
        char
        for char in text
        if char == "\n" or not (ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F)
    )
    if truncated or len(text) > limit:
        return text[: limit - len(HOOK_TRUNCATION_MARKER)] + HOOK_TRUNCATION_MARKER
    return text


async def _read_bounded(stream: asyncio.StreamReader, limit: int) -> tuple[bytes, bool]:
    """Read to EOF so the hook never blocks on a full pipe; keep at most ``limit`` bytes."""

    output = bytearray()
    truncated = False
    while chunk := await stream.read(4096):
        remaining = limit - len(output)
        if remaining > 0:
            output.extend(chunk[:remaining])
        if len(chunk) > remaining:
            truncated = True
    return bytes(output), truncated
