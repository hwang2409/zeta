"""Run a trusted production replay command on named, closed sessions."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from sandbox import Sandbox, copy_replay_home, is_credential_name


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Copies only named root sessions (without their child-agent trees unless "
            "--with-children), storage format and linked project context; "
            "never copies credential stores or unrelated home data. Requires 20 GiB "
            "free before copying and verifies independent files (one link each) "
            "before starting COMMAND. Refuses live sessions and removes its temporary "
            "ZETA_HOME on exit, failure or catchable interruption. This is not a "
            "network or command sandbox."
        ),
        usage="%(prog)s --session ID [--session ID ...] [--with-children] -- COMMAND [ARG ...]",
    )
    parser.add_argument("--session", action="append", required=True, metavar="ID")
    parser.add_argument(
        "--with-children", action="store_true",
        help="also copy each session's agents/ tree (often most of its size)",
    )
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        parser.error("supply a replay command after --")
    source = Path(os.environ.get("ZETA_HOME") or Path.home() / ".zeta").expanduser().resolve()
    previous = {}
    pending = None
    acquiring = True

    def interrupt(signum: int, _frame: object) -> None:
        nonlocal pending
        if acquiring:
            pending = signum
        else:
            raise SystemExit(128 + signum)

    try:
        with ExitStack() as owned:
            for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, interrupt)
            try:
                temp = owned.enter_context(tempfile.TemporaryDirectory(prefix="zeta-replay-"))
                acquiring = False
                if pending is not None:
                    interrupt(pending, None)
                home = Path(temp) / "home"
                copy_replay_home(source, home, args.session, children=args.with_children)
                env = {k: v for k, v in os.environ.items() if not is_credential_name(k)}
                env.update(
                    ZETA_HOME=str(home), ZETA_ACCOUNT_HOME=str(home),
                    CODEX_HOME=str(home / "no-codex"), CLAUDE_CONFIG_DIR=str(home / "no-claude"),
                )
                acquiring = True
                child = subprocess.Popen(command, env=env, start_new_session=True)
                owned.callback(Sandbox.stop, child)
                acquiring = False
                if pending is not None:
                    interrupt(pending, None)
                status = child.wait()
            finally:
                acquiring = True  # Do not interrupt cleanup with a second signal.
            if pending is not None:
                return 128 + pending
            return status if status >= 0 else 128 - status
    except (OSError, ValueError) as exc:
        print(f"session replay: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
