from __future__ import annotations

import fcntl
import inspect
import os
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from zeta.core.process.os_sandbox import process_is_sandboxed

NESTED_SEATBELT = "nested Seatbelt: run outside a sandboxed child; CI covers this"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Inside a zeta child's sandbox the capture worker's own sandbox_init fails; skip its tests."""
    if not process_is_sandboxed():
        return
    here = Path(__file__).parent
    for item in items:
        if not item.path.is_relative_to(here):
            continue  # this hook sees every collected item, not only this directory's
        function = getattr(item, "function", None)
        try:
            source = inspect.getsource(function) if function is not None else ""
        except (OSError, TypeError):
            source = ""
        if "CaptureServer" in source or "builtin_port" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.skip(reason=NESTED_SEATBELT))


@pytest.fixture
def builtin_port() -> Iterator[None]:
    """Own 127.0.0.1:4323 across xdist workers: tests that start real receivers take turns."""
    descriptor = os.open(Path(tempfile.gettempdir()) / "zeta-tests-receiver-4323.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)  # the holder's exit always releases it, also on a crash
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", 4323)) == 0:
                pytest.skip("127.0.0.1:4323 is in use on this machine")
        yield
    finally:
        os.close(descriptor)
