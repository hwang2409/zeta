"""User-configured lifecycle hooks."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import signal
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..storage_format import reject_unknown_keys
from .process_env import subprocess_env


HookEvent = Literal[
    "session_start",
    "user_prompt_submit",
    "pre_tool",
    "post_tool",
    "stop",
]
HOOK_EVENTS = frozenset(
    {"session_start", "user_prompt_submit", "pre_tool", "post_tool", "stop"}
)
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_TIMEOUT_SECONDS = 60.0
HOOK_OUTPUT_LIMIT = 2048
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
_CONTROL_CHAR_TABLE: dict[int, None] = {
    code: None
    for code in (*range(0x0A), *range(0x0B, 0x20), *range(0x7F, 0xA0))
}


class HookConfigError(ValueError):
    """Raised when hooks.toml does not match the supported schema."""


@dataclass(frozen=True, slots=True)
class Hook:
    event: HookEvent
    command: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    tools: tuple[str, ...] = ()
    on_error: Literal["allow", "deny"] = "allow"

    def matches(self, event: str, tool: str | None = None) -> bool:
        if self.event != event:
            return False
        return tool is None or not self.tools or tool in self.tools

    def status_entry(self) -> str:
        return f"{self.event}: {self.command} (on_error = \"{self.on_error}\")"


@dataclass(frozen=True, slots=True)
class _CommandResult:
    returncode: int | None
    stderr: str
    timed_out: bool = False


def load_hooks(home: str | Path, *, enabled: bool = True) -> HookManager:
    """Load the flat hooks.toml file below one zeta home."""

    if not enabled or os.environ.get(HOOK_ACTIVE_ENV) == "1":
        return HookManager((), session_id="")
    path = Path(home) / "hooks.toml"
    if not path.exists():
        return HookManager((), session_id="")
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise HookConfigError(f"invalid hook config {path}: {exc}") from exc
    except OSError as exc:
        raise HookConfigError(f"could not read hook config {path}: {exc}") from exc
    return HookManager(_parse_hooks(document, path), session_id="")


def load_hooks_for_provider(home: str | Path, provider: str) -> HookManager:
    """Load hooks for a provider-backed session."""

    del provider
    return load_hooks(home)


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
    """Run configured hooks and keep their output outside model context."""

    def __init__(
        self,
        hooks: tuple[Hook, ...],
        *,
        session_id: str,
        notice_sink: Callable[[str], None] | None = None,
    ) -> None:
        self.hooks = hooks
        self.session_id = session_id
        self.notice_sink = notice_sink
        self._tasks: set[asyncio.Task[None]] = set()
        self._stop_emitted = False
        by_event: dict[str, list[Hook]] = {}
        for hook in hooks:
            by_event.setdefault(hook.event, []).append(hook)
        self._hooks_by_event: dict[str, tuple[Hook, ...]] = {
            event: tuple(event_hooks) for event, event_hooks in by_event.items()
        }
        self._match_cache: dict[tuple[str, str | None], tuple[Hook, ...]] = {}

    @property
    def status_entries(self) -> tuple[str, ...]:
        return tuple(hook.status_entry() for hook in self.hooks)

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
                self._notice(f"hook denied pre_tool: {reason}")
                return reason
            failure = self._failure_message("pre_tool", result)
            if hook.on_error == "deny":
                # Never put the hook command in the reason: it can contain
                # secrets, and the reason reaches the model and transcripts.
                reason = f"{failure}; on_error = \"deny\""
                self._notice(reason)
                return reason
            self._notice(failure)
        return True

    def user_prompt_submit(self, prompt: str) -> None:
        self.emit("user_prompt_submit", {"prompt": prompt})

    def session_start(self) -> None:
        self.emit("session_start", {})

    def post_tool(self, tool: str, result_summary: str) -> None:
        self.emit("post_tool", {"tool": tool, "result_summary": result_summary})

    def stop(self) -> None:
        if self._stop_emitted:
            return
        self._stop_emitted = True
        self.emit("stop", {})

    def emit(self, event: HookEvent, payload: Mapping[str, Any]) -> None:
        for hook in self._matching(event, payload.get("tool")):
            task = asyncio.create_task(self._run_nonblocking(hook, payload))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def close(self) -> None:
        while tasks := tuple(self._tasks):
            await asyncio.gather(*tasks, return_exceptions=True)
            self._tasks.difference_update(tasks)

    def _matching(self, event: str, tool: object = None) -> tuple[Hook, ...]:
        if not self.hooks:
            return ()
        tool_name = tool if isinstance(tool, str) else None
        key = (event, tool_name)
        cached = self._match_cache.get(key)
        if cached is not None:
            return cached
        event_hooks = self._hooks_by_event.get(event)
        if not event_hooks:
            result: tuple[Hook, ...] = ()
        elif tool_name is None:
            result = event_hooks
        else:
            result = tuple(
                hook
                for hook in event_hooks
                if not hook.tools or tool_name in hook.tools
            )
        if len(self._match_cache) < 256:
            self._match_cache[key] = result
        return result

    async def _run_nonblocking(
        self, hook: Hook, payload: Mapping[str, Any]
    ) -> None:
        result = await self._run(hook, payload)
        if result.returncode != 0:
            self._notice(self._failure_message(hook.event, result))

    async def _run(self, hook: Hook, payload: Mapping[str, Any]) -> _CommandResult:
        event = {"event": hook.event, "session_id": self.session_id, **payload}
        environment = await asyncio.to_thread(
            subprocess_env, {"ZETA_SESSION_ID": self.session_id, HOOK_ACTIVE_ENV: "1"}
        )
        process: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task[str] | None = None
        creation_task: asyncio.Task[asyncio.subprocess.Process] | None = None
        process_group_id: int | None = None
        try:
            output = _event_payload(event)
            creation_task = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    "sh",
                    "-c",
                    hook.command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    env=environment,
                    start_new_session=True,
                )
            )
            process = await asyncio.shield(creation_task)
            # start_new_session makes the child its own group leader. Asking
            # getpgid() races a fast exit: a reaped child raises
            # ProcessLookupError, which turned a deny into a fail-open error.
            process_group_id = process.pid
            assert process.stderr is not None
            stderr_task = asyncio.create_task(_read_stderr(process.stderr))
            try:
                returncode, stderr = await asyncio.wait_for(
                    _finish_process(process, output, stderr_task),
                    timeout=hook.timeout_seconds,
                )
            except asyncio.TimeoutError:
                await _cleanup_process(process, stderr_task, process_group_id)
                return _CommandResult(None, "", timed_out=True)
            return _CommandResult(returncode, stderr)
        except asyncio.CancelledError:
            if process is None and creation_task is not None:
                try:
                    process = await asyncio.shield(creation_task)
                except BaseException:
                    process = None
            if process is not None:
                cleanup = asyncio.create_task(
                    _cleanup_process(process, stderr_task, process_group_id)
                )
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
            raise
        except BaseException as exc:
            if process is not None:
                await _cleanup_process(process, stderr_task, process_group_id)
            if isinstance(exc, OSError):
                return _CommandResult(None, _sanitize_text(str(exc)))
            raise

    def _notice(self, message: str) -> None:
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


def _kill_process_group(pid: int, process_group_id: int | None = None) -> None:
    try:
        os.killpg(
            process_group_id if process_group_id is not None else os.getpgid(pid),
            signal.SIGKILL,
        )
    except ProcessLookupError:
        pass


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


def _sanitize_text(text: str, *, truncated: bool = False) -> str:
    if "\x1b" in text or "\x9b" in text or "\x9d" in text:
        text = _ANSI_ESCAPE_RE.sub("", text)
    text = text.translate(_CONTROL_CHAR_TABLE)
    if truncated or len(text) > HOOK_OUTPUT_LIMIT:
        return text[: HOOK_OUTPUT_LIMIT - len(HOOK_TRUNCATION_MARKER)] + HOOK_TRUNCATION_MARKER
    return text


async def _read_stderr(stream: asyncio.StreamReader) -> str:
    output = bytearray()
    truncated = False
    while chunk := await stream.read(4096):
        remaining = HOOK_OUTPUT_LIMIT - len(output)
        if remaining > 0:
            output.extend(chunk[:remaining])
        if len(chunk) > remaining:
            truncated = True
    return _sanitize_text(output.decode(errors="replace"), truncated=truncated)


async def _finish_process(
    process: asyncio.subprocess.Process,
    output: bytes,
    stderr_task: asyncio.Task[str],
) -> tuple[int | None, str]:
    try:
        assert process.stdin is not None
        process.stdin.write(output)
        await process.stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        # The hook exited (or closed stdin) before reading its payload. That
        # is valid; its exit status still decides, so do not fail open here.
        pass
    finally:
        if process.stdin is not None:
            process.stdin.close()
    returncode = await process.wait()
    stderr = await asyncio.shield(stderr_task)
    return returncode, stderr


async def _cleanup_process(
    process: asyncio.subprocess.Process,
    stderr_task: asyncio.Task[str] | None,
    process_group_id: int | None,
) -> None:
    _kill_process_group(process.pid, process_group_id)
    try:
        process.kill()
    except ProcessLookupError:
        pass
    wait_task = asyncio.create_task(process.wait())
    if stderr_task is None:
        await wait_task
    else:
        await asyncio.gather(wait_task, stderr_task, return_exceptions=True)
