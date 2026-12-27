from __future__ import annotations

import os
import pty
import subprocess
import sys
import termios
from pathlib import Path

from tests.support.processes import read_pty_until, reap_process

PROMPT = b" \xe2\x80\xba "


def test_keys_typed_before_the_tui_owns_the_terminal_are_submitted(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    env = os.environ.copy()
    for name in ("COLORTERM", "NO_COLOR", "TERM"):
        env.pop(name, None)
    env.update(
        ZETA_HOME=str(home),
        TERM="xterm-256color",
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(Path(__file__).parents[1]), env.get("PYTHONPATH")))
        ),
    )
    master_fd, slave_fd = pty.openpty()
    cooked = termios.tcgetattr(slave_fd)
    # Written before the process exists, so the cooked line discipline sees it
    # (CR becomes LF and the text is echoed), as when a user types during launch.
    os.write(master_fd, b"hello\r")
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.support.scripted_cli", "--provider", "codex"],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
    )
    output = bytearray()
    try:
        read_pty_until(master_fd, PROMPT, process=process, output=output, timeout=60)
        read_pty_until(master_fd, b"you said: hello", process=process, output=output)
        start = len(output)
        os.write(master_fd, b"\x04")
        read_pty_until(master_fd, b"resume with:", process=process, output=output, start=start)
        assert reap_process(process, timeout=10) == 0
        restored = termios.tcgetattr(slave_fd)
        # macOS sets PENDIN itself when a terminal goes back to canonical mode.
        restored[3] &= ~termios.PENDIN
        assert restored == cooked
    finally:
        if process.poll() is None:
            process.kill()
            reap_process(process, timeout=10)
        os.close(slave_fd)
        os.close(master_fd)
