"""Hidden non-canonical terminal reader for long secrets (invites and relay tokens)."""

from __future__ import annotations

import os
import sys
import termios
from typing import BinaryIO, TextIO

from ..authority import wire as w

MAX_HIDDEN_INPUT_BYTES = 2048


def _read_non_tty_bytes(stream: BinaryIO, *, max_bytes: int, too_large_code: str) -> str:
    raw = stream.readline(max_bytes + 2)
    if raw.endswith(b"\r\n"):
        raw = raw[:-2]
    elif raw.endswith((b"\n", b"\r")):
        raw = raw[:-1]
    if len(raw) > max_bytes:
        raise w.AuthorityRefusal(too_large_code)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise w.AuthorityRefusal("invalid_schema") from None


def _read_non_tty_text(stream: TextIO, *, max_bytes: int, too_large_code: str) -> str:
    line = stream.readline(max_bytes + 2)
    if line.endswith("\r\n"):
        line = line[:-2]
    elif line.endswith(("\n", "\r")):
        line = line[:-1]
    try:
        encoded = line.encode("utf-8")
    except UnicodeEncodeError:
        raise w.AuthorityRefusal("invalid_schema") from None
    if len(encoded) > max_bytes:
        raise w.AuthorityRefusal(too_large_code)
    return line


def _read_tty(fd: int, prompt: str, *, stderr: TextIO, max_bytes: int, too_large_code: str) -> str:
    old_attrs = termios.tcgetattr(fd)
    new_attrs = termios.tcgetattr(fd)
    # Non-canonical + no-echo avoids Darwin PC_MAX_CANON (1024); ISIG stays enabled for Ctrl-C.
    new_attrs[3] &= ~(termios.ICANON | termios.ECHO)
    new_attrs[6][termios.VMIN] = 1
    new_attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSAFLUSH, new_attrs)
    buf = bytearray()
    try:
        if prompt:
            stderr.write(prompt)
            stderr.flush()
        while True:
            chunk = os.read(fd, 256)
            if not chunk:
                break
            done = False
            for byte in chunk:
                if byte in (10, 13):
                    done = True
                    break
                buf.append(byte)
                if len(buf) > max_bytes:
                    raise w.AuthorityRefusal(too_large_code)
            if done:
                break
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, old_attrs)
        if prompt:
            stderr.write("\n")
            stderr.flush()
    try:
        return bytes(buf).decode("utf-8")
    except UnicodeDecodeError:
        raise w.AuthorityRefusal("invalid_schema") from None


def read_hidden_input(
    prompt: str = "",
    *,
    max_bytes: int = MAX_HIDDEN_INPUT_BYTES,
    too_large_code: str = "invite_too_large",
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
) -> str:
    """Read one line without echo and without canonical MAX_CANON truncation."""
    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr
    is_tty = False
    fd = -1
    try:
        if in_stream.isatty():
            fd = in_stream.fileno()
            is_tty = os.isatty(fd)
    except (AttributeError, OSError, ValueError):
        is_tty = False
    if is_tty:
        return _read_tty(fd, prompt, stderr=err_stream, max_bytes=max_bytes, too_large_code=too_large_code)
    buffer = getattr(in_stream, "buffer", None)
    if buffer is not None:
        return _read_non_tty_bytes(buffer, max_bytes=max_bytes, too_large_code=too_large_code)
    return _read_non_tty_text(in_stream, max_bytes=max_bytes, too_large_code=too_large_code)
