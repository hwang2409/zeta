"""Client for the native macOS computer-use helper.

Spawns the signed Swift helper (``helpers/macos-computer``) and speaks its JSON-lines stdio
protocol: one request object per line, one response object per line. Requests are serialized;
each carries an incrementing ``id`` that the response echoes. Helper error responses are raised
as :class:`HelperError` with the protocol ``code`` (``locked``, ``secure_input``,
``not_permitted``, ``killed``, ``bad_request``, ``internal``). A slow or crashed helper raises
:class:`HelperTimeout` or :class:`HelperProtocolError` instead of hanging.

``MacBackend`` wraps this client; the client itself knows
nothing about the ``ComputerBackend`` protocol so it stays small and directly testable against a
fake helper process.
"""

from __future__ import annotations

import json
import logging
import os
import selectors
import subprocess
import threading
import time
from typing import BinaryIO, Self

DEFAULT_TIMEOUT = 10.0
_READ_CHUNK = 65536
_STDERR_LIMIT = 4096
_KILL_SWITCH_UNAVAILABLE = b"kill switch unavailable"
_logger = logging.getLogger(__name__)


class _Stderr:
    """Drain continuously, retaining only a tail and the sticky startup warning."""

    def __init__(self, pipe: BinaryIO) -> None:
        self._pipe = pipe
        self._fd = pipe.fileno()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tail = b""
        self._kill_switch_unavailable = False
        os.set_blocking(self._fd, False)
        self._reader = threading.Thread(target=self._read, name="computer-helper-stderr", daemon=True)
        self._reader.start()

    def drain(self) -> bool:
        with self._lock:
            try:
                chunk = os.read(self._fd, _READ_CHUNK)
            except BlockingIOError:
                return True
            if not chunk:
                return False
            text = self._tail + chunk
            self._kill_switch_unavailable |= _KILL_SWITCH_UNAVAILABLE in text
            self._tail = text[-_STDERR_LIMIT:]
            return True

    def _read(self) -> None:
        with selectors.DefaultSelector() as sel:
            sel.register(self._fd, selectors.EVENT_READ)
            while not self._stop.is_set():
                if sel.select(0.1) and not self.drain():
                    break

    @property
    def kill_switch_unavailable(self) -> bool:
        return self._kill_switch_unavailable

    def log_tail(self) -> str:
        self.drain()
        with self._lock:
            decoded = self._tail.decode("utf-8", errors="replace")
        tail = "".join(c for c in decoded if c.isprintable() or c in "\n\t").strip()
        if tail:
            _logger.warning("computer helper stderr: %r", tail)
        return tail

    def close(self) -> None:
        self._stop.set()
        self._reader.join()
        try:
            self.log_tail()
        finally:
            self._pipe.close()


class _HelperFailure(Exception):
    stderr_tail = ""

    def __str__(self) -> str:
        message = super().__str__()
        return self.with_stderr(message)

    def with_stderr(self, message: str) -> str:
        return f"{message}\nHelper stderr (tail):\n{self.stderr_tail}" if self.stderr_tail else message


class HelperError(_HelperFailure):
    """The helper returned ``ok: false``. ``code`` is the protocol error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


class HelperTimeout(_HelperFailure):
    """The helper did not answer a request within the timeout."""


class HelperProtocolError(_HelperFailure):
    """The helper closed early or emitted output that is not a valid response line."""


class HelperClient:
    """Owns one helper subprocess. Not safe to share across threads concurrently; requests are
    serialized with a lock so overlapping callers queue rather than interleave on the pipe."""

    def __init__(self, argv: list[str] | str, *, timeout: float = DEFAULT_TIMEOUT) -> None:
        self._argv = [argv] if isinstance(argv, str) else list(argv)
        self._timeout = timeout
        self._lock = threading.Lock()
        self._next_id = 1
        self._proc: subprocess.Popen[bytes] | None = None
        self._sel: selectors.BaseSelector | None = None
        self._buf = b""
        self._stderr: _Stderr | None = None

    # lifecycle -----------------------------------------------------------------

    def start(self) -> None:
        if self._proc is not None:
            raise RuntimeError("helper already started")
        self._proc = subprocess.Popen(
            self._argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self._proc.stderr is not None
        self._stderr = _Stderr(self._proc.stderr)
        self._sel = selectors.DefaultSelector()
        self._sel.register(self._proc.stdout, selectors.EVENT_READ)

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        # closing stdin ends the helper's readLine loop; terminate/kill if it lingers.
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if self._sel is not None:
            self._sel.close()
            self._sel = None
        if proc.stdout is not None:
            proc.stdout.close()
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        self._buf = b""
        self._proc = None

    @property
    def kill_switch_unavailable(self) -> bool:
        return self._stderr is not None and self._stderr.kill_switch_unavailable

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # requests ------------------------------------------------------------------

    def request(self, op: str, *, timeout: float | None = None, **args: object) -> dict:
        """Send one operation under one deadline covering lock, write, and read."""
        if self._proc is None or self._sel is None:
            raise RuntimeError("helper not started")
        duration = self._timeout if timeout is None else timeout
        deadline = time.monotonic() + duration
        if not self._lock.acquire(timeout=max(0.0, duration)):
            raise HelperTimeout(f"helper did not respond within {duration}s")
        try:
            request_id = self._next_id
            self._next_id += 1
            self._write({"id": request_id, "op": op, **args}, deadline)
            response = self._parse_response(self._read_line(deadline), request_id)
            if self._stderr is not None:
                # Observe stderr written before the reply, even if the reader is behind.
                self._stderr.drain()
            return response
        except _HelperFailure as exc:
            if isinstance(exc, HelperTimeout):
                self._kill()
            if self._stderr is not None:
                exc.stderr_tail = self._stderr.log_tail()
            raise
        finally:
            self._lock.release()

    @staticmethod
    def _parse_response(line: bytes, request_id: int) -> dict:
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HelperProtocolError("invalid helper response JSON") from exc
        if not isinstance(response, dict):
            raise HelperProtocolError("helper response is not an object")
        if type(response.get("id")) is not int or response["id"] != request_id:
            raise HelperProtocolError("helper response id does not match request")
        if type(response.get("ok")) is not bool:
            raise HelperProtocolError("helper response ok is not boolean")
        if not response["ok"]:
            error = response.get("error")
            if (not isinstance(error, dict) or not isinstance(error.get("code"), str)
                    or not isinstance(error.get("message"), str)):
                raise HelperProtocolError("invalid helper error response")
            raise HelperError(error["code"], error["message"])
        return {k: v for k, v in response.items() if k not in ("id", "ok")}

    def cancel(self) -> None:
        """Close stdin so the helper releases held input before a forced fallback kill."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._kill()

    def _kill(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.kill()

    # framing -------------------------------------------------------------------

    def _write(self, payload: dict, deadline: float) -> None:
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        data = json.dumps(payload).encode("utf-8") + b"\n"
        fd = proc.stdin.fileno()
        try:
            os.set_blocking(fd, False)
            view = memoryview(data)
            while view:
                try:
                    written = os.write(fd, view)
                    view = view[written:]
                except BlockingIOError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not self._wait_for(fd, selectors.EVENT_WRITE, remaining):
                        raise HelperTimeout("helper request write timed out")
        except (BrokenPipeError, OSError) as exc:
            raise HelperProtocolError("helper stdin closed") from exc
        finally:
            os.set_blocking(fd, True)

    @staticmethod
    def _wait_for(fd: int, event: int, timeout: float) -> bool:
        selector = selectors.DefaultSelector()
        try:
            selector.register(fd, event)
            return bool(selector.select(timeout))
        finally:
            selector.close()

    def _read_line(self, deadline: float) -> bytes:
        proc = self._proc
        sel = self._sel
        assert proc is not None and proc.stdout is not None and sel is not None
        while b"\n" not in self._buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HelperTimeout(f"helper did not respond within {self._timeout}s")
            if not sel.select(remaining):
                raise HelperTimeout(f"helper did not respond within {self._timeout}s")
            chunk = os.read(proc.stdout.fileno(), _READ_CHUNK)
            if not chunk:
                raise HelperProtocolError("helper closed stdout")
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line
