"""Bounded accumulation for MCP responses."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import BinaryIO

from ..core.thread_call import run_owned_thread_call
from ..protocol import _fast_json as fast_json
from ..tools._spill import SpillStore
from .blocking_io import mcp_blocking_io

_SPILL_WRITE_SIZE = 64 * 1024
_MEBIBYTE = 1024 * 1024
_INLINE_JSON_PARSE_LIMIT = 16 * 1024


def _format_wire_limit(size: int) -> str:
    if size % _MEBIBYTE == 0:
        return f"{size // _MEBIBYTE} MiB"
    return f"{size} bytes"


def _format_deadline(seconds: float) -> str:
    return f"{seconds:g}s"


@dataclass(frozen=True, slots=True)
class MCPCallLimits:
    deadline_seconds: float = 300.0
    max_wire_bytes: int = 64 * 1024 * 1024
    spill_after_bytes: int = 256 * 1024

    def __post_init__(self) -> None:
        if not math.isfinite(self.deadline_seconds) or self.deadline_seconds <= 0:
            raise ValueError("deadline_seconds must be finite and positive")
        if self.max_wire_bytes <= 0:
            raise ValueError("max_wire_bytes must be positive")
        if self.spill_after_bytes <= 0 or self.spill_after_bytes > self.max_wire_bytes:
            raise ValueError("spill_after_bytes must be between 1 and max_wire_bytes")


class MCPWireLimitError(RuntimeError):
    """The decoded response exceeded the call wire limit."""


class MCPTransientQuotaError(RuntimeError):
    """The session could not reserve transient spill space."""


class MCPCallEnvelope:
    """Charge and retain one decoded response, keeping blocking work off-loop."""

    __slots__ = (
        "_handle",
        "_join_spill",
        "_parts",
        "_reserved",
        "_spill_buffer",
        "_temporary",
        "limits",
        "spill_store",
        "total",
    )

    def __init__(
        self, limits: MCPCallLimits, spill_store: SpillStore, *, join_spill: bool = False
    ) -> None:
        # HTTP cancels promptly and releases late results; stdio retirement joins the job.
        self._join_spill = join_spill
        self.limits = limits
        self.spill_store = spill_store
        self.total = 0
        self._parts: list[bytes] = []
        self._temporary = None
        self._handle: BinaryIO | None = None
        self._spill_buffer: bytearray | None = None
        self._reserved = 0

    async def append(self, chunk: bytes) -> None:
        if self.total + len(chunk) > self.limits.max_wire_bytes:
            raise MCPWireLimitError
        self.total += len(chunk)
        if self._handle is None and self.total <= self.limits.spill_after_bytes:
            self._parts.append(chunk)
            return
        if self._handle is None:
            await self._reserve(self.total)
            temporary = self.spill_store.temporary_file()
            if self._join_spill:
                def open_spill() -> None:
                    self._handle = temporary.__enter__()
                    self._temporary = temporary

                await mcp_blocking_io(open_spill)
            else:
                self._handle = await run_owned_thread_call(
                    temporary.__enter__,
                    lambda _handle: temporary.__exit__(None, None, None),
                    close_is_thread_safe=True,
                )
                self._temporary = temporary
            self._spill_buffer = bytearray(b"".join(self._parts))
            self._parts.clear()
        extra = self.total - self._reserved
        if extra:
            await self._reserve(extra)
        assert self._spill_buffer is not None
        self._spill_buffer.extend(chunk)
        if len(self._spill_buffer) >= _SPILL_WRITE_SIZE:
            await self._flush_spill()

    async def _reserve(self, byte_count: int) -> None:
        """Reserve off-loop; a reservation that lands after cancellation is released."""

        def reserve() -> None:
            self.spill_store.reserve_transient(byte_count)
            self._reserved += byte_count

        try:
            if self._join_spill:
                # Transfer ownership before cancellation so reader retirement joins the release.
                await mcp_blocking_io(reserve)
            else:
                await run_owned_thread_call(
                    partial(self.spill_store.reserve_transient, byte_count),
                    lambda _result: self.spill_store.release_transient(byte_count),
                    close_is_thread_safe=True,
                )
                self._reserved += byte_count
        except RuntimeError as exc:
            raise MCPTransientQuotaError from exc

    async def _flush_spill(self) -> None:
        if self._handle is None or not self._spill_buffer:
            return
        chunk = bytes(self._spill_buffer)
        self._spill_buffer.clear()
        # Close can join a reader that flushes an exit-eligible frame; avoid the default executor.
        run_blocking = mcp_blocking_io if self._join_spill else asyncio.to_thread
        await run_blocking(partial(self._handle.write, chunk))

    async def finish_json(
        self, run_blocking: Callable[[Callable[[], object]], Awaitable[object]] = asyncio.to_thread
    ) -> object:
        """Decode the response; run_blocking picks the thread pool for the parse.

        The caller still owns close(), so it can publish the value before disposal.
        """
        if self._handle is None:
            payload = self._parts[0] if len(self._parts) == 1 else b"".join(self._parts)
            if run_blocking is asyncio.to_thread and len(payload) <= _INLINE_JSON_PARSE_LIMIT:
                return fast_json.loads(payload)
            return await run_blocking(partial(fast_json.loads, payload))
        handle = self._handle
        spill_buffer = self._spill_buffer
        tail = bytes(spill_buffer) if spill_buffer else b""
        if spill_buffer is not None:
            spill_buffer.clear()

        def load() -> object:
            if tail:
                handle.write(tail)
            handle.seek(0)
            return json.load(handle)

        return await run_blocking(load)

    async def close(self) -> None:
        temporary = self._temporary
        reserved = self._reserved
        self._temporary = None
        self._handle = None
        self._reserved = 0
        self._parts.clear()
        if self._spill_buffer is not None:
            self._spill_buffer.clear()
            self._spill_buffer = None
        if temporary is None and not reserved:
            return

        def dispose() -> None:
            try:
                if temporary is not None:
                    temporary.__exit__(None, None, None)
            finally:
                if reserved:
                    self.spill_store.release_transient(reserved)

        await mcp_blocking_io(dispose)


__all__ = [
    "MCPCallEnvelope",
    "MCPCallLimits",
    "MCPTransientQuotaError",
    "MCPWireLimitError",
]
