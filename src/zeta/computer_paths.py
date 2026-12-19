"""Filesystem locations of the macOS computer-use helper.

Stdlib-only so both ``zeta.cli`` and ``zeta.tools`` can import it without
pulling in each other.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_STATE_DIR = Path.home() / ".zeta" / "computer"
DEFAULT_SOCKET_PATH = DEFAULT_STATE_DIR / "helper.sock"

__all__ = ["DEFAULT_SOCKET_PATH", "DEFAULT_STATE_DIR"]
