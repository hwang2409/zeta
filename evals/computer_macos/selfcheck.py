"""Opt-in native confinement check; no model and only disposable TextEdit windows."""
from __future__ import annotations

import asyncio
import os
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
        if exc.code in {"not_permitted", "action_refused"} and message in exc.message:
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
        await owned.preflight()
        await owned.open_window(task, first, "")
        frame = await owned.screenshot()
        await _refused(owned, "click", "outside claimed window", x=frame.origin_x - 1, y=frame.origin_y)
        await foreign._call("confine_prepare", bundle=TEXTEDIT, marker=task.document,
                            document_root=str(first / task.document), keys=[], texts=[], inset=[0, 35])
        if (await foreign._call("confine_claim"))["claimed"]:
            raise RuntimeError("a pre-existing window was claimed")
        await foreign.close_window()
        await foreign.verify_windows()
        await owned.screenshot()
        print("pre-existing disposable window: not claimed or closed", flush=True)
        await foreign.open_window(task, second, "")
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
