"""Where a TUI host runs (its tmux pane) and how to start it there again.

A TUI host records its pane in its presence, so the coordinator can start a host
that exited during an upgrade in the same slot, with the same cwd and the same
restart command. Every tmux call names the recorded socket: never the default server.
"""

from __future__ import annotations

import os
import subprocess
import sys

_TMUX_SECONDS = 5.0
# This process's tmux session and window, read once: False until the first read.
_slot: dict | None | bool = False


def restart_argv(entrypoint: str, argv: list[str], session_id: str) -> list[str]:
    """Replace the original session selector while preserving all other flags."""
    rewritten: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in {"--continue", "-c", "--no-session", "--new"}:
            index += 1
            continue
        if token.startswith(("--resume=", "--role=", "--profile=", "--model-class=")):
            index += 1
            continue
        if token in {"--role", "--profile", "--model-class"}:
            index += 2
            continue
        if token == "--resume":
            index += 1
            if index < len(argv) and not argv[index].startswith("-"):
                index += 1
            continue
        rewritten.append(token)
        index += 1
    return [entrypoint, *rewritten, "--resume", session_id]


def _tmux(socket: str, *args: str) -> str | None:
    try:
        done = subprocess.run(["tmux", "-S", socket, *args], capture_output=True, text=True, check=False,
                              stdin=subprocess.DEVNULL, timeout=_TMUX_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def capture(session_id: str | None) -> dict | None:
    """This TUI's pane and restart command for `session_id`; None outside tmux. Blocking: run off the loop."""
    global _slot
    tmux, pane = os.environ.get("TMUX"), os.environ.get("TMUX_PANE")
    if not tmux or not pane or session_id is None:
        return None
    socket = tmux.split(",")[0]
    if _slot is False:
        found = _tmux(socket, "display", "-p", "-t", pane, "#{session_name}\t#{window_index}")
        name, _, index = (found or "").partition("\t")
        _slot = {"session": name, "window": int(index)} if name and index.isdigit() else None
    from ._waiter import _program

    program = _program(sys.argv[0])
    if _slot is None or program is None:
        return None
    try:
        cwd = os.getcwd()
    except OSError:
        return None
    record = {"socket": socket, "pane": pane, **_slot, "cwd": cwd,
              "argv": restart_argv(program, sys.argv[1:], session_id)}
    if (home := os.environ.get("ZETA_HOME")) is not None:
        record["zeta_home"] = home
    return record


def recreate(pane: dict) -> bool:
    """Start the recorded command again in the recorded slot; True once tmux started it.

    A dead pane that tmux kept is respawned; else the command gets a new pane in its
    window, a new window at its index when the window closed with it, or a new session
    with that window when it was the session's only one.
    """
    try:
        socket, target, session, cwd = pane["socket"], pane["pane"], pane["session"], pane["cwd"]
        index, argv, home = int(pane["window"]), list(pane["argv"]), pane.get("zeta_home")
        if not all(isinstance(item, str) and item for item in (socket, target, session, cwd, *argv)) or (
                home is not None and not isinstance(home, str)):
            return False
    except (KeyError, TypeError, ValueError):
        return False
    start = ["-c", cwd, *([] if home is None else ["-e", f"ZETA_HOME={home}"]), *argv]
    window = f"={session}:{index}"
    # `display -t` falls back to another pane or window when its target is gone: list instead.
    dead = f"{target}\t1" in (_tmux(socket, "list-panes", "-a", "-F", "#{pane_id}\t#{pane_dead}") or "").split("\n")
    windows = _tmux(socket, "list-windows", "-t", f"={session}", "-F", "#{window_index}")
    if dead:
        return _tmux(socket, "respawn-pane", "-t", target, *start) is not None
    if windows is None:
        return _new_session(socket, session, index, start)
    if str(index) in windows.split():
        return _tmux(socket, "split-window", "-d", "-t", window, *start) is not None
    return _tmux(socket, "new-window", "-d", "-t", window, *start) is not None


def _new_session(socket: str, session: str, index: int, start: list[str]) -> bool:
    # tmux ended the session with its only window: start it again, then move the window to its index.
    made = _tmux(socket, "new-session", "-d", "-P", "-F", "#{window_index}", "-s", session, *start)
    if made is None:
        return False
    if made != str(index):
        _tmux(socket, "move-window", "-s", f"={session}:{made}", "-t", f"={session}:{index}")
    return True
