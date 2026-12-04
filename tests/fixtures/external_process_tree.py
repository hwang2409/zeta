"""A fake harness leader with one fd-closing child; neither does any work."""

import os
import signal
import sys
from pathlib import Path

record_fd, ready, mode = sys.argv[1:]
signal.alarm(20)
if os.fork() == 0:
    signal.alarm(20)
    os.close(int(record_fd))
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if mode == "escape":
        os.setsid()
    Path(ready).write_text(str(os.getpid()))
while True:
    signal.pause()
