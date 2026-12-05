"""Record descendant writes for the session-scoped live-home test guard."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _write_event(event: str, args: tuple[object, ...]) -> None:
    ledger_value = os.environ.get("ZETA_TEST_AUDIT_LEDGER")
    if not ledger_value:
        return

    if event == "open":
        if not args or not isinstance(args[0], (str, bytes)):
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if (isinstance(mode, str) and "a" in mode) or (
            isinstance(flags, int) and flags & os.O_APPEND
        ):
            kind = "append"
        elif (
            isinstance(mode, str)
            and any(marker in mode for marker in "wax+")
        ) or (
            isinstance(flags, int)
            and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        ):
            kind = "write"
        else:
            return
        candidates = (args[0],)
    elif event in {"os.mkdir", "os.remove", "os.rename", "os.replace", "os.rmdir"}:
        kind = event.removeprefix("os.")
        candidates = args[:2]
    else:
        return

    homes = tuple(
        Path(value)
        for name in ("ZETA_TEST_LIVE_HOME", "ZETA_TEST_WATCHED_HOME")
        if (value := os.environ.get(name))
    )
    for candidate in candidates:
        if not isinstance(candidate, (str, bytes)):
            continue
        try:
            path = Path(candidate).expanduser().resolve()
            if not any(path.is_relative_to(home) for home in homes):
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        try:
            record = {
                "path": str(path),
                "kind": kind,
                "ownership_token": os.environ.get("ZETA_TEST_OWNERSHIP_TOKEN"),
            }
            with Path(ledger_value).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
        except (OSError, ValueError):
            return


def _audit(event: str, args: tuple[object, ...]) -> None:
    try:
        _write_event(event, args)
    except (OSError, RuntimeError, TypeError, ValueError):
        return


sys.addaudithook(_audit)
