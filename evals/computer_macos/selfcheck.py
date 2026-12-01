"""Opt-in native confinement check; no model and only disposable TextEdit windows."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from zeta.tools.computer.backend import ComputerError
from zeta.tools.computer.mac import MacBackend

from .fixture import TEXTEDIT, Task, grade_files, seed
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
    value, chunk = "unlisted café", " — naïve"
    task = Task(TEXTEDIT, "", initial={"owned.txt": "local test\n"},
                expected={"owned.txt": value + chunk}, document="owned.txt")
    first, second = root / "first", root / "second"
    seed(first, task)
    seed(second, task)
    foreign, owned = Desktop([str(helper)]), Desktop([str(helper)])
    try:
        hello = await owned.hello()
        print(f"hello: {hello}", flush=True)
        await owned.preflight(hello)
        print("preflight: no frontmost system dialog, secure input, or screen lock", flush=True)
        await owned.open_window(task, first, "")
        for combo in ("cmd+c", "cmd+x", "cmd+v"):
            await _refused(owned, "key", "shared clipboard", combo=combo)
        await _refused(owned, "key", "shortcut is outside", combo="cmd+n")
        for shape in ({"repeat": 2}, {"hold": True}, {"release": True}):
            await _refused(owned, "key", "shortcut is outside", combo="escape", **shape)
        await _refused(owned, "click", "single left clicks", button="right")
        await _refused(owned, "click", "single left clicks", count=2)
        await _refused(owned, "click", "modified pointer actions", modifiers=["shift"])
        for op in ("mouse_down", "mouse_up"):
            await _refused(owned, op, "held pointer buttons")
        await _refused(owned, "click", "outside claimed window", x=-100000, y=-100000)
        snapshot = await owned.ax_snapshot(TEXTEDIT)
        area, = (node["id"] for node in snapshot.nodes if node["role"] == "AXTextArea")
        if await owned.element_action("set_value", area, TEXTEDIT, value):
            raise RuntimeError("fixture AX value did not match the unlisted text")
        await owned.key("cmd+right")
        await owned.type_text(chunk)
        await owned.key("cmd+s")
        for _ in range(20):
            if (failure := grade_files(first, task)) is None:
                break
            await asyncio.sleep(0.05)
        else:
            raise RuntimeError(f"{failure}: {(first / task.document).read_bytes()!r}")
        print("unlisted UTF-8 set_value and type: saved fixture passes grade", flush=True)
        await foreign._call("confine_prepare", bundle=TEXTEDIT, fixture_target=str(first / task.document), keys=[], inset=[0, 35])
        await _refused(foreign, "confine_claim", "fixture process is unavailable")
        await foreign.close_window()
        await foreign.verify_windows()
        await owned.state()
        print("pre-existing disposable window: not claimed or closed", flush=True)
        await foreign.preflight()
        await foreign.open_window(task, second, "")
        await _refused(owned, "type", "not frontmost", text=chunk)
        owned.stop_input()
        if incomplete := await owned.close_window():
            raise RuntimeError(incomplete)
        await foreign.state()
        if incomplete := await foreign.close_window():
            raise RuntimeError(incomplete)
        if await owned.verify_windows() != "unchanged":
            raise RuntimeError("user-window verification failed")
        print("cleanup after input stop: closed only the claimed window; user-window snapshot unchanged", flush=True)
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
