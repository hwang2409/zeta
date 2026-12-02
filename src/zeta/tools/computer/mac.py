"""The real macOS :class:`ComputerBackend`, backed by the signed Swift helper.

:class:`MacBackend` is a thin async translation of the helper's JSON ops (see
``helper_client.py``). It spawns the helper lazily on first use so a session that
never calls the tool never launches it, bridges the sync client with
``asyncio.to_thread``, and turns helper error codes into :class:`ComputerError`
so the tool can report a clear per-action message.

``make_mac_backend`` returns ``None`` off macOS or when the helper binary is not
present, which leaves ``registry.computer_backend`` unset and the enabled tool
reporting that no backend is available.
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from ...config.settings import ComputerUseConfig
from ...core.abort import AbortSignal
from .backend import (
    AUTOMATIC_SETTLE_S,
    EDIT_OUTCOME_UNVERIFIED,
    MAX_READ_TEXT_BYTES,
    MAX_SETTLE_SAMPLES,
    AccessibilitySnapshot,
    Button,
    ComputerError,
    EditReceipt,
    ElementAction,
    Modifiers,
    ScreenFrame,
    ScreenState,
    SettleOutcome,
    edit_receipt,
)
from .helper_client import HelperClient, HelperError, HelperProtocolError, HelperTimeout

# default build output of scripts/build-computer-helper.sh, used when the env var is unset.
_DEFAULT_HELPER = (
    Path(__file__).resolve().parents[4]
    / "helpers"
    / "macos-computer"
    / "build"
    / "zeta-computer-helper"
)


def helper_path() -> Path | None:
    """The helper binary to run: ``ZETA_COMPUTER_HELPER`` if set, else the build
    default. Returns ``None`` when the resolved path does not exist."""
    override = os.environ.get("ZETA_COMPUTER_HELPER")
    path = Path(override) if override else _DEFAULT_HELPER
    return path if path.is_file() else None


def make_mac_backend(config: ComputerUseConfig | None = None) -> MacBackend | None:
    if sys.platform != "darwin":
        return None
    path = helper_path()
    if path is None:
        return None
    return MacBackend([str(path)])


def _missing_grants(reply: dict) -> list[str]:
    grants = {
        "screen_recording": "Screen & System Audio Recording",
        "accessibility": "Accessibility",
    }
    if any(type(reply.get(key)) is not bool for key in grants):
        raise HelperProtocolError("invalid permission flags in helper hello")
    return [name for key, name in grants.items() if not reply[key]]


async def _wait_for_terminal(work: asyncio.Future) -> None:
    # Unlike awaiting the future itself, this wait neither cancels it nor raises its exception.
    while not work.done():
        try:
            await asyncio.wait({work})
        except asyncio.CancelledError:
            continue


class MacBackend:
    """Implements :class:`ComputerBackend` by talking to the Swift helper."""

    def __init__(self, argv: list[str], *, preserve_on_cancel: bool = False) -> None:
        self._client = HelperClient(argv)
        self._preserve_on_cancel = preserve_on_cancel
        self._binary = Path(argv[0]).resolve()
        self._spawn: asyncio.Task[None] | None = None
        self._hello: dict | None = None
        self._kill_switch_available: bool | None = None
        self._start_lock = asyncio.Lock()
        self._cleanup_done: asyncio.Future[None] | None = None
        self._edit_lock = asyncio.Lock()
        self._lifecycle = Lock()
        self._generation = 0
        self._edit_worker: ThreadPoolExecutor | None = None

    async def _preflight(self) -> dict:
        async with self._start_lock:
            if self._cleanup_done is not None and not self._cleanup_done.done():
                await asyncio.shield(self._cleanup_done)
            if (hello := self._hello) is not None:
                return hello
            if self._spawn is None:
                self._spawn = asyncio.create_task(asyncio.to_thread(self._start_helper, self._generation))
            spawn = self._spawn
            await asyncio.shield(spawn)
            reply = await asyncio.to_thread(self._client.request, "hello")
            self._record_hello(spawn, reply)
            return reply

    def _record_hello(self, spawn: asyncio.Task[None], reply: dict) -> None:
        if not self._lifecycle.acquire(blocking=False):
            raise ComputerError("stale_element", "helper changing; observe again")
        try:
            if self._spawn is not spawn:
                raise ComputerError("stale_element", "helper changed; observe again")
            missing = _missing_grants(reply)
            self._kill_switch_available = reply.get("kill_switch") is True
            if missing:
                settings = "; ".join(f"System Settings > Privacy & Security > {name}" for name in missing)
                raise ComputerError(
                    "not_permitted",
                    f"Grant {', '.join(missing)} to {self._binary} in {settings}. "
                    "A rebuilt helper may need you to re-toggle its grant. "
                    "If macOS attributes the helper to its launcher, grant it to the launcher instead.",
                    show_in_receipt=True,
                )
            self._hello = reply
        finally:
            self._lifecycle.release()

    def _start_helper(self, generation: int) -> None:
        with self._lifecycle:
            if generation != self._generation:
                raise ComputerError("stale_element", "helper changed; observe again")
            self._client.start()

    @property
    def kill_switch_available(self) -> bool | None:
        return self._kill_switch_available

    async def _call(self, op: str, *, abort_signal: AbortSignal | None = None, **args: object) -> dict:
        edit = op == "ax_action" and args.get("action") == "edit_text"
        try:
            hello = await self._preflight()
            if op == "hello":
                return hello
            if edit:
                return await self._request_edit(hello, abort_signal, **args)
            return await asyncio.to_thread(self._client.request, op, **args)
        except asyncio.CancelledError:
            if not edit and not self._preserve_on_cancel:
                await self._stop_helper()
            raise
        except HelperError as exc:
            if edit:
                raise ComputerError(exc.code, exc.message) from None
            raise ComputerError(
                exc.code, exc.with_stderr(exc.message), show_in_receipt=bool(exc.stderr_tail),
                completed=op == "ax_action" and exc.completed,
            ) from exc
        except (HelperTimeout, HelperProtocolError, OSError) as exc:
            raise ComputerError("internal", str(exc), show_in_receipt=True) from exc

    async def _request_edit(
        self, hello: dict, abort_signal: AbortSignal | None, **args: object,
    ) -> dict:
        if not self._lifecycle.acquire(blocking=False):
            raise ComputerError("stale_element", "helper changing; observe again")
        try:
            if hello is not self._hello:
                raise ComputerError("stale_element", "helper changed; observe again")
            generation = self._generation
            if self._edit_worker is None:
                self._edit_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zeta-ax-edit")
            if abort_signal is not None and abort_signal.is_set():
                raise asyncio.CancelledError
            # Submission commits the request, not the cancellable asyncio wrapper.
            worker = self._edit_worker.submit(self._client.request, "ax_action", **args)
            if abort_signal is not None:
                abort_signal.require_terminal_delivery()
        finally:
            self._lifecycle.release()
        request = asyncio.wrap_future(worker)
        try:
            await _wait_for_terminal(request)
            reply = request.result()
            edits = args.get("edits")
            if isinstance(edits, list) and (receipt := edit_receipt(reply, len(edits))):
                return receipt
        except (asyncio.CancelledError, HelperTimeout, HelperProtocolError, OSError, RuntimeError):
            pass
        await self._stop_helper(generation)
        raise ComputerError("outcome_unverified", EDIT_OUTCOME_UNVERIFIED)

    async def _stop_helper(self, generation: int | None = None) -> None:
        if self._cleanup_done is not None:
            await _wait_for_terminal(self._cleanup_done)
            return
        loop = asyncio.get_running_loop()
        self._cleanup_done = done = loop.create_future()
        try:
            cleanup = loop.run_in_executor(None, self._retire_helper, self._generation if generation is None else generation)
            await _wait_for_terminal(cleanup)
            cleanup.result()
        finally:
            self._cleanup_done = None
            done.set_result(None)

    def _retire_helper(self, generation: int) -> None:
        with self._lifecycle:
            if generation != self._generation:
                return
            # Joining the worker also covers edits held before the client's request lock.
            if self._edit_worker is not None:
                self._edit_worker.shutdown()
                self._edit_worker = None
            try:
                self._client.cancel()
            except (OSError, RuntimeError):
                pass
            try:
                self._client.close()
            except (OSError, RuntimeError):
                pass
            self._generation += 1
            self._spawn = None
            self._hello = None
            self._kill_switch_available = None

    async def screenshot(self, display: int | None = None) -> ScreenFrame:
        args = {} if display is None else {"display": display}
        reply = await self._call("screenshot", **args)
        return ScreenFrame(
            image=base64.b64decode(reply["png_b64"]),
            media_type="image/png",
            width=int(reply["width"]),
            height=int(reply["height"]),
            scale=float(reply["scale"]),
            origin_x=int(reply["origin_x"]),
            origin_y=int(reply["origin_y"]),
        )

    async def _visual(self, op: str, bundle: str, duration: float, **args: object) -> dict:
        # On macOS, monotonic_ns and DispatchTime use mach_absolute_time.
        deadline = time.monotonic_ns() + int(duration * 1_000_000_000)
        # The helper starts no probe after deadline; allow an in-flight capture to return.
        return await self._call(op, frontmost_bundle_id=bundle, deadline_ns=deadline, timeout=duration + 0.15, **args)

    async def fingerprint(self, bundle: str) -> int:
        reply = await self._visual("fingerprint", bundle, AUTOMATIC_SETTLE_S)
        token = reply.get("token")
        if type(token) is not int or token < 1:
            raise ComputerError("internal", "invalid visual baseline")
        return token

    async def settle(self, bundle: str, *, token: int) -> SettleOutcome:
        reply = await self._visual("settle", bundle, AUTOMATIC_SETTLE_S, token=token)
        elapsed = reply.get("elapsed_ms")
        samples = reply.get("samples")
        changed = reply.get("changed")
        timed_out = reply.get("timed_out")
        if (type(elapsed) is not int or not 0 <= elapsed <= int(AUTOMATIC_SETTLE_S * 1000)
                or type(samples) is not int or not 0 <= samples <= MAX_SETTLE_SAMPLES
                or type(changed) is not bool or type(timed_out) is not bool):
            raise ComputerError("internal", "invalid visual settle outcome")
        return SettleOutcome(elapsed, samples, changed, timed_out)

    async def ax_snapshot(self, frontmost_bundle_id: str) -> AccessibilitySnapshot:
        reply = await self._call("ax_snapshot", frontmost_bundle_id=frontmost_bundle_id)
        return AccessibilitySnapshot(reply["nodes"], reply["partial"], reply["has_window"])

    async def element_action(
        self, action: ElementAction, element_id: str, frontmost_bundle_id: str, text: str | None = None,
        occurrence: int | None = None,
    ) -> bool:
        reply = await self._call(
            "ax_action", action=action, element_id=element_id, frontmost_bundle_id=frontmost_bundle_id, text=text, occurrence=occurrence,
        )
        return reply.get("value_differs") is True

    async def edit_text(
        self, element_id: str, frontmost_bundle_id: str, edits: list[dict[str, str | int]], *,
        abort_signal: AbortSignal | None = None,
    ) -> EditReceipt:
        async with self._edit_lock:
            return await self._call(
                "ax_action", action="edit_text", element_id=element_id, frontmost_bundle_id=frontmost_bundle_id,
                edits=edits, abort_signal=abort_signal,
            )

    async def read_text(self, element_id: str, frontmost_bundle_id: str) -> str:
        reply = await self._call("ax_read", element_id=element_id, frontmost_bundle_id=frontmost_bundle_id)
        text = reply.get("text")
        try:
            if isinstance(text, str) and len(text.encode("utf-8")) <= MAX_READ_TEXT_BYTES:
                return text
        except UnicodeEncodeError:
            pass  # a lone surrogate from the JSON line is not text the model can use
        raise ComputerError("internal", "invalid AX text reply")

    async def move(self, x: int, y: int) -> None:
        await self._call("move", x=x, y=y)

    async def click(self, x: int | None, y: int | None, button: Button, count: int, modifiers: Modifiers = ()) -> None:
        args: dict[str, object] = {"button": button, "count": count, "modifiers": list(modifiers)}
        if x is not None and y is not None:
            args.update(x=x, y=y)
        await self._call("click", **args)

    async def mouse_down(self, x: int, y: int, button: Button) -> None:
        await self._call("mouse_down", x=x, y=y, button=button)

    async def mouse_up(self, x: int, y: int, button: Button) -> None:
        await self._call("mouse_up", x=x, y=y, button=button)

    async def drag(self, path: Sequence[tuple[int, int]]) -> None:
        await self._call("drag", path=[[x, y] for x, y in path])

    async def type_text(self, text: str) -> None:
        await self._call("type", text=text)

    async def key(self, combo: str, repeat: int = 1, hold: bool = False, release: bool = False) -> None:
        await self._call("key", combo=combo, repeat=repeat, hold=hold, release=release)

    async def scroll(self, x: int | None, y: int | None, dx: int, dy: int, modifiers: Modifiers = ()) -> None:
        args: dict[str, object] = {"dx": dx, "dy": dy, "modifiers": list(modifiers)}
        if x is not None and y is not None:
            args.update(x=x, y=y)
        await self._call("scroll", **args)

    async def cursor_position(self) -> tuple[int, int]:
        reply = await self._call("cursor_position")
        return (int(reply["x"]), int(reply["y"]))

    async def state(self) -> ScreenState:
        reply = await self._call("state")
        bundle = reply.get("frontmost_bundle_id") or None
        return ScreenState(bool(reply["locked"]), bool(reply["secure_input"]), bundle)

    def close(self) -> None:
        self._retire_helper(self._generation)
