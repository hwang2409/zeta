"""Opt-in native confinement check; no model and only disposable TextEdit windows."""
from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from zeta.tools.computer.backend import ComputerError
from zeta.tools.computer.mac import MacBackend

from .fixture import TEXTEDIT, Task, seed
from .reset import Desktop
from .run import _bounded, desktop_lock


async def _refused(backend: Desktop, op: str, message: str, **args) -> None:
    try:
        await MacBackend._call(backend, op, **args)
    except ComputerError as exc:
        if exc.code == "not_permitted" and message in exc.message:
            print(f"{op}: refused ({exc.message})", flush=True)
            return
        raise
    raise RuntimeError(f"{op}: confinement did not refuse {message}")


async def check(helper: Path, root: Path) -> None:
    task = Task(TEXTEDIT, "", initial={"owned.txt": "local test\n"}, document="owned.txt")
    first, second = root / "first", root / "second"
    seed(first, task)
    seed(second, task)
    foreign, owned = Desktop([str(helper)]), Desktop([str(helper)])
    try:
        hello = await owned.hello()
        if not all(hello.get(key) is True for key in ("accessibility", "screen_recording", "kill_switch")):
            raise RuntimeError(f"helper grants or kill switch missing: {hello}")
        await owned.preflight()
        await foreign.open_window(task, first, "")
        await owned._call("confine_prepare", bundle=TEXTEDIT, marker=task.document,
                          document_root=str(first / task.document), keys=[], texts=[], inset=[0, 35])
        if (await owned._call("confine_claim"))["claimed"]:
            raise RuntimeError("a pre-existing window was claimed")
        await owned.close_window()
        await foreign.screenshot()
        print("pre-existing disposable window: not claimed or closed", flush=True)
        await owned.open_window(task, second, "")
        frame = await owned.screenshot()
        await _refused(owned, "click", "outside claimed window", x=frame.origin_x - 1, y=frame.origin_y)
        await asyncio.to_thread(subprocess.run, ["/usr/bin/open", "-b", TEXTEDIT, str(first / task.document)],
                                check=True, timeout=4, capture_output=True)
        async with asyncio.timeout(4):
            while True:
                try:
                    await MacBackend.screenshot(foreign)
                except ComputerError:
                    await asyncio.sleep(0.1)
                else:
                    break
        await _refused(owned, "key", "not frontmost", combo="escape")
        owned.stop_input()
        await owned.close_window()
        await foreign.screenshot()
        print("cleanup after input stop: closed only the claimed window", flush=True)
    finally:
        async def reset(backend: Desktop) -> None:
            try:
                await backend.close_window()
            finally:
                await asyncio.to_thread(backend.close)

        def kill() -> None:
            owned.force_stop()
            foreign.force_stop()

        errors, _ = await _bounded({"owned window": reset(owned), "second window": reset(foreign)}, kill)
        if errors:
            raise RuntimeError("; ".join(errors))


def main() -> None:
    lane = Path.home() / ".zeta/scratch/cu-improve"
    helper = Path(os.environ.get("ZETA_COMPUTER_HELPER", lane / "helper/zeta-computer-helper")).expanduser()
    with desktop_lock(lane / "desktop.lock"), TemporaryDirectory(prefix="zeta-window-selfcheck-") as directory:
        asyncio.run(check(helper, Path(directory).resolve()))


if __name__ == "__main__":
    main()
