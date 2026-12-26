"""Exit after creating a same-group child that ignores TERM and closes stdio."""

import os
import signal
import sys
from pathlib import Path

read, write = os.pipe()
if os.fork() == 0:
    os.close(read)
    signal.alarm(15)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for fd in (0, 1, 2):
        os.close(fd)
    Path(sys.argv[1]).touch()
    os.write(write, b"1")
    os.close(write)
    while True:
        signal.pause()
os.close(write)
assert os.read(read, 1) == b"1"
