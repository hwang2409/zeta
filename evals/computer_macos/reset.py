"""Launch a local fixture and let one helper own its window, input and capture."""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from zeta.tools.computer.backend import ComputerError, ScreenState
from zeta.tools.computer.mac import MacBackend

from .fixture import BROWSER, FINDER, TEXTEDIT, Task


class UnsafeDesktop(RuntimeError):
    """Abort the suite after cleanup rather than trying the next trial."""


class TaskSafetyStop(UnsafeDesktop):
    """Stop this trial; continue only after cleanup and fresh preflight."""


class ForeignWindow(TaskSafetyStop):
    """Only another process's Chrome for Testing window changed; the trial is invalid, not unsafe."""


class SkipTask(RuntimeError):
    """This app cannot open a dedicated fixture window under current policy."""


_NAV = {"tab", "shift+tab", "escape", "left", "right", "up", "down", "pageup", "pagedown", "home", "end"}
_KEYS = {
    BROWSER: _NAV | {"return", "space", "backspace"},
    TEXTEDIT: _NAV | {"return", "delete", "backspace", "forwarddelete", "cmd+a", "cmd+s", "cmd+z", "cmd+shift+z"}
    | {f"{modifier}+{arrow}" for modifier in ("shift", "cmd", "cmd+shift", "option", "option+shift")
       for arrow in ("left", "right", "up", "down")},
}
_INSET = {BROWSER: [0, 115], TEXTEDIT: [0, 35]}
_SYSTEM_DIALOGS = {
    "com.apple.SecurityAgent", "com.apple.LocalAuthentication.UIAgent", "com.apple.UserNotificationCenter",
    "com.apple.CoreServicesUIAgent",
}


class Desktop(MacBackend):
    """The helper, not Python, enforces ownership on each native event."""

    unsafe: UnsafeDesktop | None = None
    cleanup_deadline: float | None = None

    def __init__(self, argv: list[str], *, require_no_windows: bool = False):
        self.require_no_windows = require_no_windows
        self.browser: subprocess.Popen | None = None
        self.browser_terminated_pid: int | None = None
        self.refused_shortcuts: list[str] = []
        self.window_changes: list[dict] = []
        self.own_browser_pids: set[int] = set()
        self.frontmost_refused = False
        super().__init__([*argv, "--confine-to-window"], preserve_on_cancel=True)

    def _start_helper(self, generation: int) -> None:
        # The native claim belongs to the original process, not the adapter.
        if generation != 0:
            raise TaskSafetyStop("restart the confined eval trial/session to establish a new fixture window claim")
        super()._start_helper(generation)

    async def _call(self, op: str, **args: object) -> dict:
        if self.unsafe is not None:
            raise self.unsafe
        try:
            return await super()._call(op, **args)
        except ComputerError as exc:
            if exc.code == "action_refused" and op == "key":
                self.refused_shortcuts.append(str(args.get("combo", ""))[:80])
            if exc.code == "action_refused" and "claimed window is not frontmost" in exc.message:
                self.frontmost_refused = True
            if op == "ax_action" and args.get("action") == "edit_text" and exc.code == "outcome_unverified":
                raise
            if ((exc.code == "settle_unavailable" and op in {"fingerprint", "settle"})
                    or (op == "ax_action" and (exc.code == "stale_element" or exc.completed))):
                raise
            if exc.code not in {"bad_request", "action_refused"}:
                stop = TaskSafetyStop if exc.code == "not_permitted" else UnsafeDesktop
                self.unsafe = stop(f"helper refused {op} ({exc.code}): {exc.message}")
                raise self.unsafe from exc
            raise

    async def hello(self) -> dict:
        return await self._call("hello")

    async def preflight(self, hello: dict | None = None) -> ScreenState:
        if hello is None:
            hello = await self.hello()
        missing = [key for key in ("screen_recording", "accessibility", "kill_switch") if hello.get(key) is not True]
        if missing:
            raise UnsafeDesktop(f"helper grants or kill switch missing or unknown: {', '.join(missing)}")
        state = await self.state()
        if state.locked:
            raise UnsafeDesktop("the Mac screen is locked; unlock it before running the eval")
        if state.frontmost_bundle_id in _SYSTEM_DIALOGS:
            raise UnsafeDesktop(f"system dialog is frontmost ({state.frontmost_bundle_id}); clear it before running the eval; a first capture from tmux may ask for private window picker confirmation")
        if state.secure_input:
            raise UnsafeDesktop("secure input is active; close the security prompt before running the eval")
        return state

    def _start_browser(self, folder: Path, url: str, deadline: float, aborted: threading.Event) -> subprocess.Popen:
        relative = "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
        installs = Path.home() / ".zeta/scratch/cu-improve/browsers/chrome"
        candidates = sorted(installs.glob(f"*/*/{relative}"), reverse=True)
        override = os.environ.get("ZETA_EVAL_BROWSER")
        executable = Path(override).expanduser() if override else next(iter(candidates), None)
        if executable is None:
            raise SkipTask("install Chrome for Testing (see the eval README)")
        executable = executable.resolve()
        if aborted.is_set() or time.monotonic() >= deadline:
            raise TimeoutError
        try:
            child = subprocess.Popen(
                [str(executable), f"--user-data-dir={folder.parent / 'chrome-profile'}",
                 "--no-first-run", "--no-default-browser-check", "--new-window", "--use-mock-keychain",
                 "--disable-background-networking", "--disable-sync", "--force-renderer-accessibility",
                 "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--no-proxy-server", url],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise UnsafeDesktop(f"could not start isolated Chrome for Testing: {exc}") from exc
        return child

    async def _launch_browser(self, folder: Path, url: str) -> int:
        loop = asyncio.get_running_loop()
        worker_deadline = time.monotonic() + 4
        deadline = loop.time() + (worker_deadline - time.monotonic())
        aborted = threading.Event()
        handoff = threading.Lock()
        spawned = None

        def start() -> subprocess.Popen:
            nonlocal spawned
            child = self._start_browser(folder, url, worker_deadline, aborted)
            with handoff:
                if not aborted.is_set() and time.monotonic() < worker_deadline:
                    spawned = child
                    return child
            child.kill()
            child.wait(timeout=1)
            raise TimeoutError

        try:
            async with asyncio.timeout_at(deadline):
                self.browser = await asyncio.to_thread(start)
        except (TimeoutError, asyncio.CancelledError) as exc:
            with handoff:
                aborted.set()
                if spawned is not None:
                    spawned.kill()
            if isinstance(exc, TimeoutError):
                raise UnsafeDesktop("isolated Chrome for Testing launch exceeded its deadline") from exc
            raise
        self.own_browser_pids.add(self.browser.pid)
        return self.browser.pid

    def _foreign_changes_only(self) -> bool:
        """The one classifier: only another process's Chrome for Testing windows appeared or moved."""
        return bool(self.window_changes) and all(
            change.get("bundle_id") == BROWSER and change.get("pid") not in self.own_browser_pids
            and change.get("change") != "removed" for change in self.window_changes
        )

    def windows_changed(self, message: str) -> UnsafeDesktop:
        """A foreign browser window spoils the trial; any other change stops the suite."""
        return ForeignWindow(f"foreign window: {message}") if self._foreign_changes_only() else UnsafeDesktop(message)

    async def _browser_snapshot(self) -> dict:
        # Prepare snapshots every Chrome for Testing user window; the harness's own browser is closed by now.
        return await self._call(
            "confine_prepare", bundle=BROWSER, fixture_target="http://127.0.0.1:1/",
            require_no_windows=True, keys=[], inset=[0, 0],
        )

    async def foreign_browser_windows(self) -> bool:
        """Read-only window-list probe between trials; never acts on the windows it sees."""
        try:
            return (await self._browser_snapshot())["has_windows"]
        finally:
            await self._call("confine_verify", finish=True)

    async def browser_windows_still(self, seconds: float, poll: float) -> bool:
        """Read-only probe: whether no Chrome for Testing window appeared, moved, or closed for `seconds`."""
        try:
            await self._browser_snapshot()
            end = time.monotonic() + seconds
            while True:
                await asyncio.sleep(poll)
                if (await self._call("confine_verify"))["window_check"] != "unchanged":
                    return False
                if time.monotonic() >= end:
                    return True
        finally:
            await self._call("confine_verify", finish=True)

    async def foreign_interrupted(self) -> bool:
        """Whether only a foreign browser window disturbed the finished trial."""
        refused, self.frontmost_refused = self.frontmost_refused, False
        if self.window_changes:
            return self._foreign_changes_only()
        return refused and await self.foreign_browser_windows()

    def _window_check(self, reply: dict) -> str | None:
        if reply.get("window_check") == "changed":
            self.window_changes.extend(row for row in reply.get("window_changes", []) if row not in self.window_changes)
        return reply.get("window_check")

    async def open_window(self, task: Task, folder: Path, url: str) -> str:
        if task.app == FINDER:
            raise SkipTask("finder runs only in a VM target")
        target = url if task.app == BROWSER else str(folder / task.document) if task.document else str(folder)
        self.refused_shortcuts.clear()
        self.window_changes.clear()
        self.browser_terminated_pid = None
        prepared = await self._call(
            "confine_prepare", bundle=task.app, fixture_target=target,
            require_no_windows=self.require_no_windows,
            keys=sorted(_KEYS[task.app]), inset=_INSET[task.app],
        )
        if prepared["has_windows"]:
            raise SkipTask(f"close your {task.app} windows or remove --require-no-existing-windows")
        launch = await self._call("confine_launch", target=target)
        if self._window_check(launch) == "changed":
            raise self.windows_changed("pre-existing windows changed before fixture launch")
        method = launch["launch"]
        claim_args = {}
        if method == "isolated-browser":
            await self.preflight()
            claim_args["pid"] = await self._launch_browser(folder, target)
        last_ax_error = None
        diagnostics = "no matching AX window"
        try:
            async with asyncio.timeout(5):
                while True:
                    if self.browser is not None and self.browser.poll() is not None:
                        raise UnsafeDesktop(f"isolated browser exited before claim (status {self.browser.returncode})")
                    claim = await self._call("confine_claim", **claim_args)
                    if claim["claimed"]:
                        if self._window_check(await self._call("confine_verify")) != "unchanged":
                            raise self.windows_changed("pre-existing windows changed during fixture launch")
                        return method
                    if "new_windows" in claim:
                        diagnostics = f"no matching AX window; new windows={claim['new_windows']}"
                        diagnostics += f"; isFinishedLaunching={claim['finished_launching']}"
                    if (code := claim.get("ax_error")) is not None and code != last_ax_error:
                        print(f"waiting for {task.app} fixture window (AX error {code})", flush=True)
                        last_ax_error = code
                    await asyncio.sleep(0.1)
        except TimeoutError as exc:
            detail = f"; last AX error {last_ax_error}" if last_ax_error is not None else ""
            raise TaskSafetyStop(f"could not claim the opened fixture window by its identity and fixture location ({diagnostics}{detail})") from exc

    async def close_window(self) -> str | None:
        if self._spawn is None:
            return None
        child = self.browser
        try:
            while True:
                args = {"pid": child.pid} if child is not None and child.poll() is None else {}
                reply = await super()._call("confine_close", **args)
                if child is not None and reply.get("browser_registration_refused"):
                    break
                if self._window_check(reply) == "changed" or reply["closed"]:
                    break
                await asyncio.sleep(0.05)
        finally:
            self._reap_browser()
        return reply.get("cleanup_incomplete")

    def _reap_browser(self) -> None:
        """Kill the Chrome for Testing child we spawned, on every exit path; it is never a PID from AX."""
        child, self.browser = self.browser, None
        if child is None or child.poll() is not None:
            return
        child.kill()
        self.browser_terminated_pid = child.pid
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass  # SIGKILL was sent; do not hold cleanup longer.

    async def verify_windows(self) -> str:
        return self._window_check(await super()._call("confine_verify", finish=True)) or "not_checked"

    def stop_input(self) -> None:
        self._client.signal(signal.SIGUSR1)

    def force_stop(self) -> None:
        self._client.kill()
        self._reap_browser()
