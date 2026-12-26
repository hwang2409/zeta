"""One-shot readiness handshake for the qualification replay's composer."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from replay_receipts import require

PROMPT = " › ".encode()


class ComposerReadiness:
    """Publish after prepare; admit input only after an ordered, complete paint."""

    def __init__(self, root: Path, token: str | None = None) -> None:
        self.root = root
        self.token = token if token is not None else uuid4().hex
        self._started = False
        self._consumed = False

    def _marker(self, pid: int) -> Path:
        return self.root / f"composer-ready-{pid}-{self.token}"

    def _fences(self, pid: int) -> tuple[str, str]:
        # Private OSC records carry only the run token and pid. Being in the
        # same stream as the paint, they exclude even *unread* startup bytes.
        prefix = f"\x1b]777;zeta-bench;{pid};{self.token};"
        return prefix + "begin\x07", prefix + "end\x07"

    def wrap_prepare(self, prepare, *, pid: int):
        async def prepare_and_arm(app, *, resume_ui):
            publish = not resume_ui and not self._started
            if publish:
                self._started = True
            prepared = await prepare(app, resume_ui=resume_ui)
            if publish and prepared:
                self._arm_paint(app._active_session, pid)
            return prepared

        return prepare_and_arm

    def _arm_paint(self, session, pid: int) -> None:
        app = session.app
        begin, end = self._fences(pid)
        # Exclusive, empty, and private to this child and replay run.
        self._marker(pid).touch(mode=0o600, exist_ok=False)

        renderer = app.renderer
        render = renderer.render

        def paint_once(app, layout, is_done=False):
            renderer.render = render
            if is_done or app.current_buffer is not session.default_buffer:
                return render(app, layout, is_done=is_done)
            # Invalidation alone can diff away an unchanged composer prompt.
            # Force one full paint without leaving the alternate screen.
            renderer.reset(leave_alternate_screen=False)
            app.output.write_raw(begin)
            render(app, layout, is_done=is_done)
            app.output.write_raw(end)
            app.output.flush()

        renderer.render = paint_once
        try:
            app.invalidate()
        except BaseException:
            renderer.render = render
            raise

    def wait(self, tui, wait_tui) -> None:
        require(not self._consumed, "composer readiness already consumed")
        pid = tui.process.pid
        marker = self._marker(pid)
        begin, end = (value.encode() for value in self._fences(pid))
        offset = len(tui.output)

        def painted():
            start = tui.output.find(begin, offset)
            if start < 0:
                return False
            start += len(begin)
            finish = tui.output.find(end, start)
            return finish >= 0 and tui.output.find(PROMPT, start, finish) >= 0 and marker.is_file()

        wait_tui(tui, painted, timeout=120)
        self._consumed = True
