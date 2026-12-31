"""Real-TUI journey through a many-page root session.

Keys go through prompt-toolkit's real key processor (pipe input), and every
assertion reads the rows the renderer last drew for the root transcript window.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import shutil
import threading
import traceback
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import StringIO
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import Application, create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.input.vt100_parser import Vt100Parser
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.vi_state import InputMode
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console
from rich.text import Text

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail, hang_guard
from zeta.accounts.availability import AccountDisplay
from zeta.accounts.registry import AccountId
from zeta.accounts.session import AccountListSnapshot
from zeta.accounts.usage import UsageState
from zeta.core.approval import ApprovalPolicy
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    FAILED_TURN_MARKER,
    MESSAGE_ORIGIN_METADATA,
    CompletionBackend,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.remote.client import RemoteSessionClient
from zeta.remote.discovery import RemoteSession
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp
from zeta.tui.cards.picker_card import SELECTED_MARKER
from zeta.tui.render import render_event
from zeta.tui.transcript.paged_history import (
    HistoryCursor,
    PagedTranscriptHistory,
    TUIHistoryPage,
    TUIHistoryUnit,
    TUIPaintSegment,
)
from zeta.tui.transcript.root_history_source import RootTUIHistorySource

TURNS = 100
TOOLS_PER_TURN = 15
# Unique words that only one old turn contains, both far outside the tail pages.
OLD_WORDS = {3: "quokka", 40: "wombat"}
CTRL_UP = "\x1b[1;5A"
CTRL_DOWN = "\x1b[1;5B"
UP = "\x1b[A"
DOWN = "\x1b[B"
PAGE_UP = "\x1b[5~"
PAGE_DOWN = "\x1b[6~"
HOME = "\x1b[H"
CTRL_HOME = "\x1b[1;5H"
END = "\x1b[F"
CTRL_F = "\x06"
CTRL_R = "\x12"
ENTER = "\r"
ESCAPE = "\x1b"
BACKSPACE = "\x7f"
SCREEN = Size(rows=40, columns=120)
# A read card folds to its one line, which names its numbered file.
ROW_ORDER = re.compile(r"(prompt|answer|line one|file)[- ](\d+)(?:-(\d+))?")


def _prompt(turn: int) -> str:
    return f"prompt-{turn:04d}"


def _answer(turn: int) -> str:
    return f"answer-{turn:04d}"


@dataclass(frozen=True)
class RootHome:
    home: Path
    root: Path
    session_id: str


def _write_root_home(home: Path) -> RootHome:
    """Write a ~3,600-row root session with the shape of a real long session.

    Each turn has an agent notification that the TUI already presented (a row
    the history pages skip). Compactions larger than the 1 MiB page budget sit
    just before or just after some prompts, so the page next to such a prompt
    holds only a few rows.
    """

    home.mkdir(mode=0o700)
    store = ConversationStore(home / "sessions")
    store.append_message(
        Message(
            MessageRole.USER,
            [TextContent("session start")],
            metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
        )
    )
    parent_id = store.branch_refs()[-1].id
    seq = store.branch_refs()[-1].seq
    root, session_id, log_path = store.root_dir, store.session_id, store.path
    store.close()
    huge_summary = "x" * (1024 * 1024 + 1)

    with log_path.open("a", encoding="utf-8") as handle:

        def write(entry_type: str, data: dict) -> str:
            nonlocal parent_id, seq
            seq += 1
            entry_id = f"{seq:032x}"
            row = {
                "seq": seq,
                "id": entry_id,
                "parent_id": parent_id,
                "lane": "main",
                "type": entry_type,
                "data": data,
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            parent_id = entry_id
            return entry_id

        def message(value: Message) -> None:
            write("message", {"message": value.to_dict()})

        def compaction() -> None:
            write(
                "compaction",
                {
                    "replaces": [],
                    "source_seq_start": 1,
                    "source_seq_end": seq,
                    "summary": huge_summary,
                },
            )

        for turn in range(TURNS):
            word = OLD_WORDS.get(turn, "")
            if turn % 10 == 5:
                compaction()
            message(
                Message(
                    MessageRole.USER,
                    [TextContent(f"{_prompt(turn)} please check the build {word}".strip())],
                    metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
                )
            )
            if turn % 10 == 7:
                compaction()
            # The last turn is short, so its prompt cannot reach the top row.
            for tool in range(TOOLS_PER_TURN if turn < TURNS - 1 else 0):
                call = ToolCall(f"call-{turn}-{tool}", "read", {"path": f"file-{turn}-{tool}.txt"})
                message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
                message(
                    Message(
                        MessageRole.TOOL_RESULT,
                        tool_result=ToolResult(
                            call.id,
                            # Uneven card heights, so a page edge can land on any row.
                            f"line one {turn}-{tool}" + "\nline two" * ((turn * 7 + tool) % 4),
                        ),
                    )
                )
                if tool == TOOLS_PER_TURN // 2:
                    notification = write(
                        "notification",
                        {
                            "child_instance_id": f"{session_id}:{turn + 1}",
                            "child_session_path": str(home),
                            "description": "review",
                            "kind": "agent_completion",
                            "origin": "notification",
                            "status": "completed",
                            "text": "done: reviewed",
                        },
                    )
                    write("notification_tui_presented", {"notification_id": notification})
                    write("notification_ack", {"notification_id": notification})
            message(
                Message(
                    MessageRole.ASSISTANT,
                    [TextContent(f"{_answer(turn)} done.\nsecond line\nthird line")],
                )
            )
    return RootHome(home, root, session_id)


def _content(home: Path) -> dict[str, bytes | None]:
    """Every path under ``home`` with the hash of its bytes (None for a directory).

    Not covered: mode, mtime, xattrs, and symlink targets. No case changes them,
    and a same-bytes rewrite of the log costs only one cold history-index rebuild.
    A socket or FIFO left under the home would make ``open`` raise or block.
    """

    def digest(path: Path) -> bytes | None:
        if path.is_dir():
            return None
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").digest()

    return {str(path.relative_to(home)): digest(path) for path in home.rglob("*")}


@dataclass
class SharedRootHome:
    """One root home for the module, written again whenever a case changed it.

    Writing the ~3,600-row home is fast; a copy is not, because the history
    index is keyed to the log file's inode, so every copy rebuilt the index.
    """

    path: Path
    home: RootHome | None = None
    content: dict[str, bytes | None] | None = None
    resets: int = 0

    async def clean(self) -> RootHome:
        if self.home is None or await asyncio.to_thread(_content, self.home.home) != self.content:
            await asyncio.to_thread(shutil.rmtree, self.path, ignore_errors=True)
            # A new directory each time: a writer lease still held on the old one
            # (cached until the test ends) would skip writing the new manifest.
            self.resets += 1
            await asyncio.to_thread(self.path.mkdir, parents=True)
            home = await asyncio.to_thread(_write_root_home, self.path / str(self.resets))
            # The first startup writes the history index and output archive: the
            # files every later startup keeps unchanged.
            async with running_tui(home):
                pass
            if not (home.home / "storage-format.json").is_file():
                raise AssertionError(f"reset left {home.home} without storage-format.json")
            self.home = home
            self.content = await asyncio.to_thread(_content, home.home)
        return self.home


@pytest.fixture(scope="module")
def shared_root_home(tmp_path_factory: pytest.TempPathFactory) -> SharedRootHome:
    return SharedRootHome(tmp_path_factory.mktemp("root-nav") / "home")


@pytest.fixture
async def root_home(shared_root_home: SharedRootHome) -> RootHome:
    """The module's root home, byte for byte as no case has touched it.

    A case may write to it (a prompt, a draft, children); the next case then
    gets a newly written home, so no case sees another case's writes.
    """

    return await shared_root_home.clean()


@dataclass
class Driver:
    app: TUIApp
    session: object
    pipe: object

    def rows(self) -> list[str]:
        """Rows the renderer last drew for the viewed transcript window."""

        screen = self.session.app.renderer._last_screen
        if screen is None:
            return []
        navigation = self.app._agent_navigation
        control = (
            navigation.transcript_control
            if navigation.child_view_active
            else self.app._transcript
        )
        position = next(
            (
                position
                for window, position in screen.visible_windows_to_write_positions.items()
                if window.content is control
            ),
            None,
        )
        if position is None:
            return []
        return [
            "".join(
                screen.data_buffer[y][x].char
                for x in range(position.xpos, position.xpos + position.width)
            ).rstrip()
            for y in range(position.ypos, position.ypos + position.height)
        ]

    def all_rows(self) -> list[str]:
        """Every row the renderer last drew, composer included."""

        screen = self.session.app.renderer._last_screen
        if screen is None:
            return []
        size = self.session.app.output.get_size()
        return [
            "".join(screen.data_buffer[y][x].char for x in range(size.columns)).rstrip()
            for y in range(size.rows)
        ]

    def top(self) -> str:
        return next((row for row in self.rows() if row.strip()), "")

    def finder_drawn(self) -> bool:
        """True while the renderer last drew the finder overlay."""

        screen = self.session.app.renderer._last_screen
        return screen is not None and any(
            window.content is self.app._finder_control
            for window in screen.visible_windows_to_write_positions
        )

    def order(self) -> list[tuple[int, int]]:
        """(turn, place) of each numbered row drawn, top to bottom."""

        places = []
        for row in self.rows():
            for match in ROW_ORDER.finditer(row):
                kind, turn, tool = match.groups()
                place = {"prompt": 0, "answer": 99}.get(kind, int(tool or 0) + 1)
                places.append((int(turn), place))
        return places

    def assert_in_order(self, what: str) -> None:
        places = self.order()
        assert places == sorted(set(places)), (
            f"{what}: rows out of order or repeated {places}; screen:\n{self.screen()}"
        )

    def screen(self) -> str:
        return "\n".join(self.rows())

    def __post_init__(self) -> None:
        self._keys_left = 0
        self._dispatched = asyncio.Event()
        # Count keys where every app reads them, not on one app's key processor.
        for name in ("read_keys", "flush_keys"):
            setattr(self.pipe, name, self._counted(getattr(self.pipe, name)))

    def _counted(self, read: Callable[[], list[object]]) -> Callable[[], list[object]]:
        def counted() -> list[object]:
            keys = read()
            if keys and self._keys_left:
                self._keys_left = max(0, self._keys_left - len(keys))
                if not self._keys_left:
                    # The reader feeds and processes these keys before it returns.
                    asyncio.get_running_loop().call_soon(self._dispatched.set)
            return keys

        return counted

    async def send(self, data: str) -> None:
        """Write ``data``; return once its keys left the pipe and were dispatched."""

        loop = asyncio.get_running_loop()
        handler = loop.get_exception_handler()
        errors: list[dict[str, object]] = []

        def record(event_loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
            errors.append(context)
            self._dispatched.set()
            if handler is None:
                event_loop.default_exception_handler(context)
            else:
                handler(event_loop, context)

        keys: list[object] = []
        parser = Vt100Parser(keys.append)
        parser.feed(data)
        parser.flush()
        self._dispatched.clear()
        self._keys_left = len(keys)
        loop.set_exception_handler(record)
        try:
            self.pipe.send_bytes(data.encode())
            await await_or_fail(
                self._dispatched.wait(),
                timeout=20,
                what=lambda: f"dispatch of {data!r} ({self._keys_left} of {len(keys)} keys unread)",
            )
        finally:
            self._keys_left = 0
            if loop.get_exception_handler() is record:
                loop.set_exception_handler(handler)
        if errors:
            error = errors[0].get("exception")
            detail = (
                "".join(traceback.format_exception(error))
                if isinstance(error, BaseException)
                else str(errors[0].get("message"))
            )
            pytest.fail(f"dispatch of {data!r} raised:\n{detail}", pytrace=False)

    async def until(
        self, check: Callable[[], bool], *, what: str, seconds: float = 20
    ) -> None:
        try:
            async with asyncio.timeout(hang_guard(seconds)):
                while not check():
                    # test-contract: latency real prompt-toolkit input and paint
                    await asyncio.sleep(0.01)
        except TimeoutError as exc:
            raise AssertionError(
                f"{what}; top row {self.top()!r}; screen:\n{self.screen()}"
            ) from exc

    async def settle(self, what: str) -> None:
        """Wait until idle holds across one more loop turn, after queued callbacks."""

        for _turn in range(2):
            await self.until(self.idle, what=what)
            # test-contract: latency let callbacks queued by a finished load run
            await asyncio.sleep(0.01)
        await self.until(self.idle, what=what)

    def keys_pending(self) -> bool:
        """True while prompt_toolkit holds typed bytes for its flush timer.

        A lone Esc byte may start an escape sequence, so prompt_toolkit keeps it
        until ``auto_flush_input`` runs ``ttimeoutlen`` later; only then is the
        key handled.
        """

        return any(
            not task.done() and task.get_coro().__name__ == "auto_flush_input"
            for task in self.session.app._background_tasks
        )

    def idle(self) -> bool:
        return (
            not self.keys_pending()
            and not self.session.app.invalidated
            and not self.app._agent_navigation.transcript_control.history_pager._loads
            and self.app._finder_prepare_task is None
            and self.app._finder_rank_task is None
            and (
                getattr(self.app, "_user_nav_task", None) is None
                or self.app._user_nav_task.done()
            )
            and (
                self.app._agent_navigation.transcript_control.search_task is None
                or self.app._agent_navigation.transcript_control.search_task.done()
            )
            and not self.app._agent_navigation.transcript_control.prompt_history.busy
        )


@asynccontextmanager
async def _reading_app(bindings: KeyBindings) -> AsyncIterator[Driver]:
    """A plain prompt-toolkit app reads the pipe; the driver's own app never runs."""

    with create_pipe_input() as pipe:
        idle = Application(input=pipe, output=DummyOutput())
        reader = Application(input=pipe, output=DummyOutput(), key_bindings=bindings)
        started = asyncio.Event()
        task = asyncio.create_task(
            reader.run_async(pre_run=started.set, set_exception_handler=False)
        )
        try:
            # Keys written before the reader attaches wait in the pipe.
            await await_or_fail(started.wait(), what="reader app start")
            yield Driver(SimpleNamespace(), SimpleNamespace(app=idle), pipe)
        finally:
            if not reader.is_done:
                reader.exit()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="reader app exit")


@pytest.mark.asyncio
async def test_send_returns_when_another_app_dispatches_the_keys() -> None:
    # An overlay app (an in-terminal dialog) can read the keys, not the session app.
    seen: list[str] = []
    bindings = KeyBindings()

    @bindings.add("x")
    def _x(event: object) -> None:
        seen.append("x")

    async with _reading_app(bindings) as driver:
        await driver.send("x")
        assert seen == ["x"], f"send returned before the reader app dispatched x: {seen}"


@pytest.mark.asyncio
async def test_send_fails_at_once_with_the_error_a_key_handler_raised() -> None:
    bindings = KeyBindings()

    @bindings.add("x")
    def _x(event: object) -> None:
        raise ZeroDivisionError("handler failed")

    async with _reading_app(bindings) as driver:
        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(pytest.fail.Exception) as failure:
            await driver.send("x")
        assert "ZeroDivisionError: handler failed" in str(failure.value), (
            f"send did not report the handler error: {failure.value}"
        )
        assert loop.time() - started < 10, "send waited for its timeout"


@asynccontextmanager
async def running_tui(
    home: RootHome,
    backend: FakeBackend | None = None,
    *,
    painted: bool = True,
    size: Size = SCREEN,
    ask_approval: bool = False,
) -> AsyncIterator[Driver]:
    store = await asyncio.to_thread(
        ConversationStore, home.root, session_id=home.session_id
    )
    policy = ApprovalPolicy(default="ask", store=store) if ask_approval else None
    app = TUIApp(
        AgentLoop(
            backend or FakeBackend([]), store, skill_catalog=SkillCatalog.empty(),
            approval_policy=policy,
        ),
        provider="codex",
        model="offline",
        zeta_home=home.home,
        approval_policy=policy,
    )
    output = Vt100_Output(StringIO(), lambda: size, enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        run_task = asyncio.create_task(app.run(session))
        try:
            driver = Driver(app, session, pipe)
            await driver.until(
                (lambda: _answer(TURNS - 1) in driver.screen())
                if painted
                # The screen is up and takes keys; the first history page is not drawn.
                else (lambda: app._full_screen_active() and bool(driver.all_rows())),
                what="first paint",
                seconds=90,
            )
            yield driver
        finally:
            app.request_exit()
            await await_or_fail(run_task, what="root navigation TUI shutdown")


async def _ctrl_up_to(driver: Driver, oldest: int) -> None:
    """Press ctrl+up from the tail; each press puts the next older prompt on top."""

    # The newest prompt already shows on the tail screen and cannot go higher.
    for turn in range(TURNS - 2, oldest - 1, -1):
        await driver.until(driver.idle, what="settled screen before ctrl+up")
        await driver.send(CTRL_UP)
        await driver.until(
            lambda turn=turn: _prompt(turn) in driver.top(),
            what=f"ctrl+up did not put {_prompt(turn)} on the top row",
        )
        await driver.until(driver.idle, what="settled screen after ctrl+up")
        driver.assert_in_order(f"after ctrl+up to {_prompt(turn)}")


async def _page_up_to(driver: Driver, turn: int) -> None:
    """Press PageUp until the prompt of an old turn shows, past evicted tail pages."""

    for _press in range(400):
        if _prompt(turn) in driver.screen():
            return
        await driver.until(driver.idle, what="settled screen before PageUp")
        rows, pages = driver.rows(), driver.app._agent_navigation.transcript_control.history_pager.descriptors
        await driver.send(PAGE_UP)
        await driver.until(
            lambda rows=rows, pages=pages: driver.rows() != rows
            or driver.app._agent_navigation.transcript_control.history_pager.descriptors != pages,
            what="PageUp neither moved the view nor loaded an older page",
        )
    raise AssertionError(f"PageUp never reached {_prompt(turn)}")


async def _ctrl_up_past(driver: Driver, turn: int) -> None:
    """Reach old history by prompt jumps without checking their order."""

    for _press in range(TURNS):
        top = driver.top()
        if top.startswith("prompt-") and int(top[7:11]) <= turn:
            return
        await driver.until(driver.idle, what="settled screen before ctrl+up")
        await driver.send(CTRL_UP)
        await driver.until(
            lambda top=top: driver.top() != top, what="ctrl+up did not move the view"
        )
    raise AssertionError(f"ctrl+up never reached {_prompt(turn)}")


@pytest.mark.asyncio
async def test_page_up_across_pages_shows_every_prompt(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        for turn in range(TURNS - 1, TURNS - 31, -1):
            await _page_up_to(driver, turn)
            driver.assert_in_order(f"PageUp to {_prompt(turn)}")


@pytest.mark.asyncio
async def test_ctrl_up_lands_on_each_older_prompt_across_pages(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        # 70 prompts back crosses several page reveals and compaction pages.
        await _ctrl_up_to(driver, TURNS - 70)


@pytest.mark.asyncio
async def test_ctrl_down_returns_to_the_tail(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        # 30 turns back is far past the 4 resident pages, so the tail is evicted.
        oldest = TURNS - 30
        await _ctrl_up_past(driver, oldest)
        first = int(driver.top()[7:11]) + 1
        for turn in range(first, TURNS):
            await driver.until(driver.idle, what="settled screen before ctrl+down")
            await driver.send(CTRL_DOWN)
            await driver.until(
                lambda turn=turn: _prompt(turn) in driver.top()
                or (_prompt(turn) in driver.screen() and _answer(TURNS - 1) in driver.screen()),
                what=f"ctrl+down did not bring {_prompt(turn)} to the top row",
            )
        await driver.until(driver.idle, what="settled screen before last ctrl+down")
        await driver.send(CTRL_DOWN)
        await driver.until(
            lambda: _answer(TURNS - 1) in driver.screen(),
            what="ctrl+down did not return to the newest answer",
        )


async def _page_down_to_tail(driver: Driver) -> None:
    """PageDown until the newest answer shows; no press may move back, stall, or skip."""

    seen: set[tuple[int, int]] = set()
    for press in range(400):
        await driver.until(driver.idle, what="settled screen before PageDown")
        driver.assert_in_order(f"before PageDown {press + 1}")
        seen.update(driver.order())
        if _answer(TURNS - 1) in driver.screen():
            first = min(seen)[0]
            skipped = [_prompt(turn) for turn in range(first + 1, TURNS) if (turn, 0) not in seen]
            assert not skipped, f"PageDown never showed {skipped}"
            return
        before = driver.rows()
        top_before = driver.order()[:1]
        await driver.send(PAGE_DOWN)
        await driver.until(
            lambda before=before: driver.rows() != before,
            what=f"PageDown {press + 1} did not move the view",
        )
        await driver.until(driver.idle, what="settled screen after PageDown")
        assert driver.order()[:1] >= top_before, (
            f"PageDown {press + 1} jumped back from {top_before} to "
            f"{driver.order()[:1]}; screen:\n{driver.screen()}"
        )
    raise AssertionError("PageDown never reached the tail")


@pytest.mark.asyncio
async def test_page_down_loads_newer_pages_back_to_the_tail(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        await _ctrl_up_past(driver, TURNS - 30)
        await _page_down_to_tail(driver)


@pytest.mark.asyncio
async def test_page_down_from_a_prompt_behind_a_compaction(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        # A compaction sits right before prompt 75, so its page holds few rows
        # and the view keeps line numbers instead of the virtual window.
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        await driver.send(_prompt(75))
        await driver.settle("the finder settles on the old prompt")
        await driver.send(ENTER)
        await driver.until(
            lambda: not driver.finder_drawn() and _prompt(75) in driver.top(),
            what=f"Enter did not put {_prompt(75)} on the top row",
        )
        # End the match highlight so PageDown scrolls the transcript.
        await driver.settle("accept settles")
        await driver.send(ESCAPE)
        await _page_down_to_tail(driver)


@pytest.mark.asyncio
async def test_finder_escape_after_old_preview_restores_the_tail(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.until(driver.idle, what="settled tail before the finder")
        tail = driver.rows()
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        await driver.send(OLD_WORDS[3])
        await driver.until(
            lambda: _prompt(3) in driver.screen() and driver.idle(),
            what="the finder did not preview the old match",
        )
        # vi insert mode: the first Esc leaves insert mode, the second closes.
        await driver.send(ESCAPE)
        await driver.until(driver.idle, what="settled screen after the first Esc")
        await driver.send(ESCAPE)
        await driver.until(
            lambda: not driver.finder_drawn() and driver.idle(),
            what="Esc did not close the finder",
        )
        assert driver.rows() == tail, (
            f"Esc did not restore the tail; screen:\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_finder_match_in_unloaded_history_opens_on_enter(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        await driver.send(OLD_WORDS[3])
        await driver.until(
            lambda: app._agent_navigation.transcript_control.search_task is not None and app._agent_navigation.transcript_control.search_task.done(),
            what="durable search for the old match",
        )
        await driver.until(driver.idle, what="settled screen before Enter")
        await driver.send(ENTER)
        await driver.until(
            lambda: not driver.finder_drawn() and _prompt(3) in driver.screen(),
            what="Enter on the old match did not close the finder and show it",
        )


@pytest.mark.asyncio
async def test_finder_enter_typed_while_rows_load_is_kept(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        # The query and Enter arrive in one write, before any row is ready.
        await driver.send(OLD_WORDS[40] + ENTER)
        await driver.until(
            lambda: not driver.finder_drawn() and _prompt(40) in driver.screen(),
            what="Enter typed during the load was dropped",
        )


@pytest.mark.asyncio
async def test_finder_typing_after_a_queued_enter_does_not_accept(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        # Enter queued for one query, then the query changes before rows are ready.
        await driver.send(OLD_WORDS[40] + ENTER + BACKSPACE * 6 + OLD_WORDS[3])
        await driver.until(
            lambda: _prompt(3) in driver.screen() and driver.idle(),
            what="the finder did not settle on the changed query",
        )
        await driver.settle("settled screen after the changed query")
        assert driver.finder_drawn(), (
            f"the Enter for the old query accepted the new one; screen:\n{driver.screen()}"
        )


@dataclass(frozen=True)
class Opener:
    """A key that opens an overlay, and what each typed burst must do in it."""

    key: str
    # A word that matches one entry, and the state once Enter accepts it.
    word: str
    accepted: Callable[[Driver], bool]
    drawn: Callable[[Driver], bool]
    # The overlay's own text field; None for an overlay that takes no text.
    field: Callable[[Driver], str] | None
    escapes: int
    # The state once Enter on an empty query is taken.
    empty_accepted: Callable[[Driver], bool]
    # Fakes the overlay's slow source before the keys (remote hosts, accounts).
    setup: Callable[[TUIApp, pytest.MonkeyPatch], None] = lambda _app, _patch: None


def _window_drawn(driver: Driver, window: object) -> bool:
    screen = driver.session.app.renderer._last_screen
    return screen is not None and window in screen.visible_windows_to_write_positions


def _decisions_drawn(driver: Driver) -> bool:
    return _window_drawn(driver, driver.app._decisions_panel_window)


def _panel(drawn: Callable[[Driver], bool]) -> dict:
    """A panel takes no text: typed letters do nothing, Enter keeps it open."""

    def kept(driver: Driver) -> bool:
        return drawn(driver) and driver.session.default_buffer.text == ""

    return {"drawn": drawn, "accepted": kept, "empty_accepted": kept}


# One marker per picker card, so a card drawn twice counts twice.
PICKER_CARDS = (
    "select a model",
    "select an account",
    "accounts · loading…",
    "remote · loading…",
    "lab · alpha",
)


def _picker_cards(driver: Driver) -> int:
    """Picker cards on the whole screen: the card window and the transcript."""

    return sum(row.count(card) for row in driver.all_rows() for card in PICKER_CARDS)


def _picker_card_drawn(driver: Driver) -> bool:
    return _picker_cards(driver) > 0


def _picker_cards_in_history(app: TUIApp) -> int:
    """Picker cards in the transcript's pages, which every redraw draws again."""

    console = Console(file=StringIO(), width=120, record=True)
    for page in app._agent_navigation.transcript_control.history_pager.pages:
        for unit in page.units:
            if not hasattr(unit.value, "type"):
                console.print(unit.value)
    text = console.export_text()
    return sum(text.count(card) for card in PICKER_CARDS)


def _model_picker_closed(driver: Driver) -> bool:
    return not driver.app.model_picker_active and driver.session.default_buffer.text == ""


def _fake_remote_hosts(_app: TUIApp, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = (
        RemoteSession("lab", "a1", "alpha", None),
        RemoteSession("lab", "b2", "beta", None),
    )

    async def discover(_client: object, _hosts: object = None) -> tuple:
        return rows, ()

    async def attach(_client: object, _host: str, _session: object) -> None:
        raise ValueError("test: attach is not available")

    monkeypatch.setattr(RemoteSessionClient, "discover", discover)
    monkeypatch.setattr(RemoteSessionClient, "attach", attach)


def _fake_accounts(app: TUIApp, monkeypatch: pytest.MonkeyPatch, count: int = 2) -> None:
    names = ("work", "home", "lab", "spare", "travel", "backup")
    accounts = tuple(AccountId("codex", name) for name in names[:count])
    # A usage line under each row, as real accounts have: two rows each.
    usage = UsageState(None, "never refreshed") if count > 2 else None

    async def list_snapshot() -> AccountListSnapshot:
        return AccountListSnapshot(
            tuple(AccountDisplay(account, account.name, usage=usage) for account in accounts),
            {"codex": accounts[0]},
            {"codex": accounts[0]},
        )

    context = SimpleNamespace(list_snapshot=list_snapshot, switching_unavailable=None)
    monkeypatch.setattr(app.loop, "account_context", context, raising=False)


def _loading_picker(active: Callable[[TUIApp], bool], setup: Callable) -> dict:
    """A picker whose rows load first: Enter before they show must not pick one."""

    def shown(driver: Driver) -> bool:
        return (
            active(driver.app)
            and _picker_card_drawn(driver)
            and driver.session.default_buffer.text == ""
        )

    return {
        "drawn": lambda driver: driver.app._picker_active and _picker_card_drawn(driver),
        "accepted": shown,
        "empty_accepted": shown,
        "setup": setup,
    }


OPENERS = [
    pytest.param(
        Opener(
            CTRL_F,
            OLD_WORDS[40],
            lambda driver: not driver.finder_drawn() and _prompt(40) in driver.screen(),
            Driver.finder_drawn,
            lambda driver: driver.app._finder_field.text,
            escapes=2,
            empty_accepted=lambda driver: not driver.finder_drawn(),
        ),
        id="ctrl+f",
    ),
    pytest.param(
        Opener(
            CTRL_R,
            _prompt(TURNS - 2),
            lambda driver: not driver.finder_drawn()
            and driver.session.default_buffer.text.startswith(_prompt(TURNS - 2)),
            Driver.finder_drawn,
            lambda driver: driver.app._finder_field.text,
            escapes=2,
            empty_accepted=lambda driver: not driver.finder_drawn()
            and driver.session.default_buffer.text.startswith(_prompt(TURNS - 1)),
        ),
        id="ctrl+r",
    ),
    pytest.param(
        Opener(
            "\x14",
            "zz",
            lambda driver: _decisions_drawn(driver)
            and driver.session.default_buffer.text == "",
            _decisions_drawn,
            None,
            escapes=1,
            empty_accepted=lambda driver: _decisions_drawn(driver)
            and driver.session.default_buffer.text == "",
        ),
        id="ctrl+t",
    ),
    # A bare slash command that opens a panel opens it from its own Enter.
    pytest.param(
        Opener(
            "/tasks" + ENTER,
            "zz",
            field=None,
            escapes=1,
            **_panel(lambda driver: _window_drawn(driver, driver.app._tasks_panel_window)),
        ),
        id="/tasks",
    ),
    pytest.param(
        Opener(
            "/status" + ENTER,
            "zz",
            field=None,
            escapes=1,
            **_panel(
                lambda driver: _window_drawn(driver, driver.app._status_card_window)
                and not driver.app._mcp_manager_open
            ),
        ),
        id="/status",
    ),
    pytest.param(
        Opener(
            "/mcp" + ENTER,
            "zz",
            field=None,
            escapes=1,
            **_panel(
                lambda driver: _window_drawn(driver, driver.app._status_card_window)
                and driver.app._mcp_manager_open
            ),
        ),
        id="/mcp",
    ),
    pytest.param(
        Opener("/decisions" + ENTER, "zz", field=None, escapes=1, **_panel(_decisions_drawn)),
        id="/decisions",
    ),
    # The pickers' keys are the arrows, Enter, and Esc.
    pytest.param(
        Opener(
            "/model" + ENTER,
            UP,
            _model_picker_closed,
            lambda driver: driver.app.model_picker_active and _picker_card_drawn(driver),
            None,
            escapes=1,
            empty_accepted=_model_picker_closed,
        ),
        id="/model",
    ),
    pytest.param(
        Opener(
            "/accounts" + ENTER,
            UP,
            field=None,
            escapes=1,
            **_loading_picker(lambda app: app.accounts_picker_active, _fake_accounts),
        ),
        id="/accounts",
    ),
    pytest.param(
        Opener(
            "/remote" + ENTER,
            UP,
            field=None,
            escapes=1,
            **_loading_picker(lambda app: app.remote_picker_active, _fake_remote_hosts),
        ),
        id="/remote",
    ),
]
# Pickers leave typed letters to the composer by design: no miss+enter case.
LETTERS_TO_COMPOSER = {"/model", "/accounts", "/remote"}
MISS = "zzsettled"


def _hold_startup(
    monkeypatch: pytest.MonkeyPatch, *, before_first_page: bool = False
) -> asyncio.Event:
    """Make the next startup wait until the returned event is set.

    The wait is after the first history page is drawn (MCP servers start), or
    with ``before_first_page`` before it: the slowest part of a long session's
    startup, whose draw clears the transcript.
    """

    startup = asyncio.Event()
    owner, name = (
        (TUIApp, "_rebuild_transcript_async")
        if before_first_page
        else (AgentLoop, "ensure_mcp_servers")
    )
    step = getattr(owner, name)

    async def held_startup(self: object, *args: object, **kwargs: object) -> object:
        await await_or_fail(startup.wait(), timeout=60, what="startup gate")
        return await step(self, *args, **kwargs)

    monkeypatch.setattr(owner, name, held_startup)
    return startup


OPENER_CASES = [
    pytest.param(
        opener.values[0],
        phase,
        burst,
        id=f"{opener.id}-{phase}-{burst}",
    )
    for opener in OPENERS
    for phase in ("before-first-page", "startup", "settled")
    for burst in ("word+enter", "miss+enter", "word+esc", "enter", "word")
    if not (opener.id in LETTERS_TO_COMPOSER and burst == "miss+enter")
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("opener", "phase", "burst"), OPENER_CASES)
async def test_keys_typed_right_after_an_overlay_opener_belong_to_the_overlay(
    root_home: RootHome,
    monkeypatch: pytest.MonkeyPatch,
    opener: Opener,
    phase: str,
    burst: str,
) -> None:
    # The opener and the keys after it arrive in one write, before the overlay's
    # first paint: they must reach the overlay, never composer submit.
    startup = _hold_startup(monkeypatch, before_first_page=phase == "before-first-page")
    if phase == "settled":
        startup.set()
    backend = FakeBackend([])
    async with running_tui(root_home, backend, painted=phase != "before-first-page") as driver:
        app = driver.app
        opener.setup(app, monkeypatch)
        if phase != "settled":
            assert app._startup_replay_active, "startup finished before the keys"
        else:
            await driver.until(
                lambda: not app._startup_replay_active, what="startup did not finish"
            )
            await driver.settle("settled screen before the opener")

        def submitted() -> list[str]:
            # Slash commands are not prompts: the opener's own command may queue.
            return [
                value
                for value, _internal, _steer in app._startup_submissions
                if not value.startswith("/")
            ] + [str(messages[-1].content) for messages, _tools in backend.calls]

        def composer() -> str:
            return driver.session.default_buffer.text

        typed = {"miss+enter": MISS, "enter": ""}.get(burst, opener.word)
        if burst == "word":
            # Left open while startup ends.
            await driver.send(opener.key + typed)
            if opener.key == CTRL_R:
                assert app._history_finder.finder_active, "Ctrl+R did not claim the history finder"
            await driver.until(lambda: opener.drawn(driver), what="the overlay did not open")
            await driver.settle("overlay holds the typed keys")
            assert not submitted() and (
                opener.field is None or opener.field(driver) == typed
            ), f"the overlay lost {typed!r}: sent {submitted()}; screen:\n{driver.screen()}"
        elif burst == "word+esc":
            await driver.send(opener.key + typed)
            for _ in range(opener.escapes):
                await driver.until(lambda: opener.drawn(driver), what="the overlay did not open")
                await driver.settle("overlay holds the typed keys")
                await driver.send(ESCAPE)
                await driver.until(
                    lambda: not opener.drawn(driver)
                    or driver.session.app.vi_state.input_mode is InputMode.NAVIGATION,
                    what="Esc did nothing",
                )
            await driver.until(lambda: not opener.drawn(driver), what="Esc did not close it")
            await driver.settle("settled screen after Esc")
            assert not submitted(), f"keys typed for the overlay were sent: {submitted()}"
            assert not opener.drawn(driver) and composer() == "", (
                f"after Esc: overlay drawn={opener.drawn(driver)}, stray composer"
                f" text {composer()!r}; screen:\n{driver.screen()}"
            )
        else:
            await driver.send(opener.key + typed + ENTER)
            if opener.key == CTRL_R and burst == "miss+enter":
                assert app._history_finder.finder_active, "Ctrl+R did not keep the finder open on a miss"
            if phase == "before-first-page":
                # Nothing to accept before the first page: the keys wait for it.
                await driver.settle("keys held before the first page")
                assert not submitted(), f"keys typed for the overlay were sent: {submitted()}"
                startup.set()
                await driver.until(
                    lambda: not app._startup_replay_active, what="startup did not finish"
                )
            expected = {
                "word+enter": lambda: opener.accepted(driver),
                "enter": lambda: opener.empty_accepted(driver),
            }.get(
                burst,
                lambda: opener.drawn(driver)
                and (opener.field is None or opener.field(driver) == MISS),
            )
            await driver.until(
                lambda: bool(submitted()) or expected(),
                what=f"the overlay did not take {typed!r} + Enter",
            )
            await driver.settle("settled screen after Enter")
            assert not submitted(), f"keys typed for the overlay were sent: {submitted()}"
            if burst != "miss+enter":
                assert expected(), (
                    f"Enter did not accept {typed!r}: composer {composer()!r};"
                    f" screen:\n{driver.screen()}"
                )
            else:
                # Enter waits for rows that match the query; none match, so it stays.
                assert opener.drawn(driver) and composer() == "", (
                    f"Enter on a query with no match: overlay drawn={opener.drawn(driver)},"
                    f" composer {composer()!r}; screen:\n{driver.screen()}"
                )
                if opener.field is not None:
                    assert opener.field(driver) == MISS, (
                        f"the overlay query is {opener.field(driver)!r}, typed {MISS!r}"
                    )
        drawn = opener.drawn(driver)
        startup.set()
        # Startup sends its queued prompts in the same step that ends it; wait
        # for any turn they started, so a sent prompt reaches the backend.
        await driver.until(
            lambda: not app._startup_replay_active
            and (app._active_task is None or app._active_task.done()),
            what="startup or its queued turn did not finish",
        )
        await driver.settle("settled screen after startup")
        assert not backend.calls, (
            f"keys typed for the overlay were sent to the model: {submitted()}"
        )
        # The first history page draw clears the transcript: an open overlay
        # stays drawn, and a picker's keys never act on a card that is gone.
        assert opener.drawn(driver) == drawn, (
            f"startup changed the overlay: drawn {drawn} -> {opener.drawn(driver)};"
            f" screen:\n{driver.screen()}"
        )
        if phase == "before-first-page":
            # The first page is drawn under an overlay opened before it.
            assert driver.order(), f"no history after startup; screen:\n{driver.screen()}"
        # A picker's card is drawn once while its keys act, and is never history.
        cards = (_picker_cards(driver), _picker_cards_in_history(app))
        assert cards == (int(app._picker_active), 0), (
            f"picker keys active={app._picker_active}, cards on screen and in"
            f" history {cards}; screen:\n{driver.screen()}"
        )
        if phase == "before-first-page":
            # The history stays once the overlay closes.
            for _ in range(opener.escapes):
                await driver.send(ESCAPE)
                await driver.settle("settled screen after Esc")
            if not (opener.key == CTRL_F and burst == "word+enter"):
                # Every other row ends at the tail; an accepted find moved the view.
                assert _answer(TURNS - 1) in driver.screen(), (
                    f"the newest answer is not drawn after Esc; screen:\n{driver.screen()}"
                )


@pytest.mark.asyncio
async def test_a_prompt_queued_before_a_panel_command_is_still_sent(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The panel opens from its Enter during startup; the prompt typed before it
    # still waits for startup and is sent, and only it.
    startup = _hold_startup(monkeypatch)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("hi")])])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        panel_drawn = asyncio.Event()
        persisted = asyncio.Event()
        prompts: list[object] = []
        append = app.loop.store.append_message_async

        async def record_append(message: Message, **kwargs: object) -> object:
            entry = await append(message, **kwargs)
            if message.role is MessageRole.USER:
                prompts.append(message.content)
                persisted.set()
            return entry

        # The turn stores its prompt before the slow context assembly of this
        # long session, so delivery is observed here, not at the provider.
        monkeypatch.setattr(app.loop.store, "append_message_async", record_append)

        def after_render(_application: object) -> None:
            if _window_drawn(driver, app._tasks_panel_window):
                panel_drawn.set()

        driver.session.app.after_render += after_render
        try:
            assert app._startup_replay_active, "startup finished before the keys"
            driver.pipe.send_bytes(("hello" + ENTER + "/tasks" + ENTER + "zz" + ENTER).encode())
            await await_or_fail(panel_drawn.wait(), what="draw the tasks panel during startup")
            assert app._startup_submissions == [("hello", False, False)]
            assert not prompts, "the prompt was sent before startup ended"
            startup.set()
            await await_or_fail(persisted.wait(), what="store the sent prompt")
            assert prompts == [[TextContent("hello")]], f"sent {prompts}, expected only 'hello'"
            assert app.tasks_panel_active and _window_drawn(driver, app._tasks_panel_window), (
                "the panel closed"
            )
        finally:
            startup.set()
            driver.session.app.after_render -= after_render


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/model", "/accounts", "/remote"])
async def test_a_prompt_queued_before_a_picker_command_closes_the_picker_when_sent(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    # The picker opens from its Enter during startup, over the prompt typed
    # before it. When startup ends the prompt is sent, and never with a picker
    # on screen.
    startup = _hold_startup(monkeypatch)
    _fake_remote_hosts(None, monkeypatch)
    backend = FakeBackend([])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        account_context = getattr(app.loop, "account_context", None)
        _fake_accounts(app, monkeypatch)
        assert app._startup_replay_active, "startup finished before the keys"
        await driver.send("hello" + ENTER + command + ENTER)
        await driver.until(
            lambda: app._picker_active and app._picker_loading is None,
            what=f"{command} did not show its picker during startup",
        )
        await driver.settle("settled screen with the picker")
        assert _picker_cards(driver) == 1 and not backend.calls, (
            f"before startup ends: cards={_picker_cards(driver)}, sent={len(backend.calls)}"
        )
        sent_under: list[bool] = []
        complete = backend.complete

        def recording_complete(*args: object, **kwargs: object) -> object:
            sent_under.append(app._picker_active)
            return complete(*args, **kwargs)

        monkeypatch.setattr(backend, "complete", recording_complete)
        # The turn needs the real account context back; the picker has its rows.
        app.loop.account_context = account_context
        startup.set()
        # The send is the backend call, not the end of the failed turn after it.
        await driver.until(
            lambda: bool(backend.calls), what="the queued prompt was not sent after startup"
        )
        await driver.settle("settled screen after startup")
        sent = [str(messages[-1].content) for messages, _tools in backend.calls]
        assert sent == [str([TextContent("hello")])], f"sent {sent}, expected only 'hello'"
        assert sent_under == [False] and _picker_cards(driver) == 0, (
            f"'hello' was sent with the {command} picker on screen: picker at send"
            f" {sent_under}, cards now {_picker_cards(driver)}; screen:\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_esc_while_a_picker_loads_stops_it(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    startup = _hold_startup(monkeypatch)
    startup.set()
    _fake_remote_hosts(None, monkeypatch)
    loaded = RemoteSessionClient.discover
    gate = asyncio.Event()

    async def held_discover(client: object, hosts: object = None) -> tuple:
        await await_or_fail(gate.wait(), what="remote discovery gate")
        return await loaded(client, hosts)

    monkeypatch.setattr(RemoteSessionClient, "discover", held_discover)
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.settle("settled screen before /remote")
        try:
            await driver.send("/remote" + ENTER)
            await driver.until(lambda: app._picker_active, what="/remote opened nothing")
            await driver.send(ESCAPE)
            await driver.until(lambda: not app._picker_active, what="Esc did not stop the load")
        finally:
            gate.set()
        await driver.settle("settled screen after the load would have ended")
        assert not app.remote_picker_active and driver.session.default_buffer.text == "", (
            f"the picker opened after Esc; screen:\n{driver.screen()}"
        )


def _hold_remote_discovery(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Fake remote hosts whose discovery waits for the returned gate."""

    _fake_remote_hosts(None, monkeypatch)
    loaded = RemoteSessionClient.discover
    gate = asyncio.Event()

    async def held_discover(client: object, hosts: object = None) -> tuple:
        await await_or_fail(gate.wait(), timeout=60, what="remote discovery gate")
        return await loaded(client, hosts)

    monkeypatch.setattr(RemoteSessionClient, "discover", held_discover)
    return gate


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["\x03", "\x04"], ids=["ctrl+c", "ctrl+d"])
async def test_interrupt_and_exit_act_while_a_picker_loads(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    # A loading picker drops typed keys, but never the keys that stop zeta:
    # ctrl+c stops the load (as on main, where it stopped the slash command),
    # and ctrl+d exits.
    startup = _hold_startup(monkeypatch)
    startup.set()
    gate = _hold_remote_discovery(monkeypatch)
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.settle("settled screen before /remote")
        try:
            await driver.send("/remote" + ENTER)
            await driver.until(lambda: app._picker_loading is not None, what="/remote opened nothing")
            await driver.send(key)
            await driver.settle("key taken while /remote loads")
            acted = not app._picker_active if key == "\x03" else app._exit_requested
            assert acted, (
                f"{key!r} did not act while /remote loaded: picker still loading="
                f"{app._picker_loading is not None}, exit requested={app._exit_requested}"
            )
        finally:
            gate.set()
        if key == "\x03":
            await driver.settle("settled screen after the load would have ended")
            assert not app.remote_picker_active, "the picker opened after ctrl+c stopped its load"


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/model", "/accounts", "/remote"])
async def test_an_open_picker_is_one_card_across_history_redraws(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    # PageUp loads older pages and redraws the history: the open picker stays
    # one card, never a history row, and none is left after Esc.
    startup = _hold_startup(monkeypatch)
    startup.set()
    _fake_remote_hosts(None, monkeypatch)
    async with running_tui(root_home) as driver:
        app = driver.app
        _fake_accounts(app, monkeypatch)
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.settle("settled screen before the picker")
        redraws = 0
        draw = app._render_resident_history

        def counted_draw() -> None:
            nonlocal redraws
            redraws += 1
            draw()

        # test-contract: seam counts the history redraws the picker must survive
        monkeypatch.setattr(app, "_render_resident_history", counted_draw)
        await driver.send(command + ENTER)
        await driver.until(
            lambda: app._picker_active and app._picker_loading is None,
            what=f"{command} opened no picker",
        )
        for _ in range(60):
            if redraws >= 3:
                break
            await driver.send(PAGE_UP)
            await driver.settle("PageUp with the picker open")
        assert redraws >= 3, f"PageUp redrew the history {redraws} times"
        cards = (_picker_cards(driver), _picker_cards_in_history(app))
        assert app._picker_active and cards == (1, 0), (
            f"after {redraws} redraws: cards on screen and in history {cards};"
            f" screen:\n{chr(10).join(driver.all_rows())}"
        )
        await driver.send(ESCAPE)
        await driver.settle("settled screen after Esc")
        cards = (_picker_cards(driver), _picker_cards_in_history(app))
        assert not app._picker_active and cards == (0, 0), (
            f"after Esc: cards on screen and in history {cards};"
            f" screen:\n{chr(10).join(driver.all_rows())}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/model", "/accounts", "/remote"])
@pytest.mark.parametrize("close", ["j+enter", "esc"])
async def test_a_picker_opened_before_the_first_page_leaves_no_card_behind(
    root_home: RootHome,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    close: str,
) -> None:
    # The first page draws while the picker is open. Then exactly one card shows,
    # and once the picker closes none is left: not on screen, not in the history,
    # not in the finder's preview rows, and never under a sent prompt.
    startup = _hold_startup(monkeypatch, before_first_page=True)
    _fake_remote_hosts(None, monkeypatch)
    backend = FakeBackend([])
    async with running_tui(root_home, backend, painted=False) as driver:
        app = driver.app
        account_context = getattr(app.loop, "account_context", None)
        _fake_accounts(app, monkeypatch)

        def cards() -> tuple[int, int]:
            return _picker_cards(driver), _picker_cards_in_history(app)

        def rows() -> str:
            return "\n".join(driver.all_rows())

        await driver.send(command + ENTER)
        assert app._picker_active, f"{command} did not claim the picker"
        startup.set()
        await driver.until(
            lambda: not app._startup_replay_active
            and app._picker_loading is None
            and _answer(TURNS - 1) in driver.screen(),
            what="startup did not draw the history under the picker",
        )
        await driver.settle("settled screen with the picker open")
        assert app._picker_active and cards() == (1, 0), (
            f"open picker: cards on screen and in history {cards()}; screen:\n{rows()}"
        )
        if close == "esc":
            await driver.send(ESCAPE)
            await driver.settle("settled screen after Esc")
        else:
            await driver.send("j")
            await driver.settle("settled screen after j")
            assert driver.session.default_buffer.text == "j" and cards() == (0, 0), (
                f"after j: composer {driver.session.default_buffer.text!r}, cards"
                f" {cards()}; screen:\n{rows()}"
            )
            # The fake account list cannot run a turn; the real context can.
            app.loop.account_context = account_context
            await driver.send(ENTER)
            # The send is the backend call; the failed turn's bookkeeping after it
            # is slow on a busy runner and is not what this test checks.
            await driver.until(lambda: bool(backend.calls), what="Enter did not send j")
            assert [str(messages[-1].content) for messages, _tools in backend.calls] == [
                str([TextContent("j")])
            ], f"Enter sent {backend.calls}"
            await driver.settle("settled screen after the send")
        assert not app._picker_active and cards() == (0, 0), (
            f"after {close}: cards on screen and in history {cards()}; screen:\n{rows()}"
        )
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f opened no finder")
        await driver.settle("settled finder")
        assert _picker_cards(driver) == 0, f"a card in the finder preview; screen:\n{rows()}"
        await _close_finder_with_escape(driver)
        await driver.settle("settled screen after the finder")
        assert cards() == (0, 0), (
            f"after the finder: cards on screen and in history {cards()}; screen:\n{rows()}"
        )


LONG_PICKERS = (
    [
        pytest.param(command, count, size, 0, id=f"{command}-{count}-{size.columns}x{size.rows}")
        for command, count in (("/accounts", 6), ("/remote", 40))
        for size in (Size(rows=50, columns=160), Size(rows=24, columns=80))
    ]
    + [pytest.param("/remote", 40, Size(rows=12, columns=80), 0, id="/remote-40-80x12")]
    + [
        # Six children fill the agent list's 6 rows (a page of 5 and its pager).
        pytest.param(
            command,
            count,
            Size(rows=rows, columns=80),
            6,
            id=f"{command}-{count}-80x{rows}-agent-list",
        )
        for command, count in (("/accounts", 6), ("/remote", 40))
        for rows in (12, 16)
    ]
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("command", "count", "size", "children"), LONG_PICKERS)
async def test_every_row_of_a_long_picker_shows_with_its_hint_and_border(
    root_home: RootHome,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    count: int,
    size: Size,
    children: int,
) -> None:
    # Down through every row: the selected row, the key hint, and the bottom
    # border show on each step, at every screen size (6 accounts is henry's
    # real count), with and without the agent list. Enter must never act on a
    # row the user cannot see.
    startup = _hold_startup(monkeypatch)
    _add_running_children(root_home, children)
    startup.set()
    sessions = tuple(
        RemoteSession("lab", f"s{index}", f"session-{index:02d}", None) for index in range(count)
    )

    async def discover(_client: object, _hosts: object = None) -> tuple:
        return sessions, ()

    monkeypatch.setattr(RemoteSessionClient, "discover", discover)
    async with running_tui(root_home, size=size) as driver:
        app = driver.app
        _fake_accounts(app, monkeypatch, count=min(count, 6))
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.until(
            # The list's rows: the root, then each child.
            lambda: len(app._agent_navigation.entries) == (children and children + 1),
            what=f"the agent list did not show {children} children",
        )
        await driver.settle(f"settled screen before {command}")
        await driver.send(command + ENTER)
        await driver.until(
            lambda: app._picker_active and app._picker_loading is None,
            what=f"{command} opened no picker",
        )
        for step in range(count):
            if step:
                await driver.send(DOWN)
            await driver.settle(f"settled screen after Down {step}")
            screen = driver.all_rows()
            selected = (
                f"session-{step:02d}"
                if command == "/remote"
                else f"codex:{app._accounts_picker.highlighted.name}"
            )
            # The hint, however many lines it wraps to, then the bottom border.
            hint = next((index for index, row in enumerate(screen) if "↑/↓" in row), None)
            border = next(
                (index for index, row in enumerate(screen) if "╰" in row and index > (hint or 0)),
                None,
            )
            hint_text = " ".join(
                row.strip(" │") for row in screen[hint:border] if hint is not None
            )
            assert (
                any(SELECTED_MARKER in row and selected in row for row in screen)
                and border is not None
                and hint_text.endswith("esc" if command == "/accounts" else "esc cancel")
            ), (
                f"Down {step}: the selected row {selected!r}, the hint, or the bottom border"
                " is not drawn:\n" + "\n".join(screen)
            )
        if size.rows >= 24:
            # Half the screen is the card's limit: the transcript keeps its rows.
            assert len(driver.rows()) >= 5, "the card squeezed the transcript:\n" + "\n".join(
                driver.all_rows()
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "state"),
    [
        ("/accounts", "loading"),
        ("/remote", "loading"),
        ("/model", "shown"),
        ("/accounts", "shown"),
        ("/remote", "shown"),
    ],
)
async def test_a_letter_typed_at_a_picker_never_sends_a_prompt_under_it(
    root_home: RootHome,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    state: str,
) -> None:
    # While its rows load, a picker owns every key: `j` and Enter do nothing.
    # Once shown, the first letter closes it and goes to the composer, so the
    # Enter after it sends only `j`, with no picker on screen.
    startup = _hold_startup(monkeypatch)
    startup.set()
    gate = asyncio.Event()
    if state == "shown":
        gate.set()
    if command == "/remote":
        _fake_remote_hosts(None, monkeypatch)
        loaded = RemoteSessionClient.discover

        async def held_discover(client: object, hosts: object = None) -> tuple:
            await await_or_fail(gate.wait(), timeout=60, what="remote discovery gate")
            return await loaded(client, hosts)

        monkeypatch.setattr(RemoteSessionClient, "discover", held_discover)
    backend = FakeBackend([])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        account_context = getattr(app.loop, "account_context", None)
        if command == "/accounts":
            _fake_accounts(app, monkeypatch)
            listed = app.loop.account_context.list_snapshot

            async def held_list() -> AccountListSnapshot:
                await await_or_fail(gate.wait(), timeout=60, what="accounts gate")
                return await listed()

            monkeypatch.setattr(app.loop.account_context, "list_snapshot", held_list)
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.settle("settled screen before the picker")

        def sent() -> list[str]:
            return [str(messages[-1].content) for messages, _tools in backend.calls]

        try:
            await driver.send(command + ENTER)
            assert app._picker_active, f"{command} did not claim the picker"
            await driver.until(
                lambda: _picker_card_drawn(driver)
                and (state == "loading" or app._picker_loading is None),
                what=f"{command} drew no picker",
            )
            await driver.settle("picker drawn")
            await driver.send("j")
            await driver.settle("letter typed at the picker")
            if state == "loading":
                await driver.send(ENTER)
                await driver.settle("Enter while the rows load")
                # A turn that the fake account list breaks never reaches the backend.
                assert app._active_task is None and not sent(), (
                    f"keys typed while {command} loaded started a turn: sent {sent()}"
                )
                assert driver.session.default_buffer.text == "", (
                    f"keys typed while {command} loaded wait in the composer:"
                    f" {driver.session.default_buffer.text!r}"
                )
        finally:
            gate.set()
        if state == "loading":
            await driver.settle("rows loaded")
            assert app._active_task is None and app._picker_active and _picker_card_drawn(driver), (
                f"after the load: sent {sent()}, picker active={app._picker_active};"
                f" screen:\n{driver.screen()}"
            )
            return
        assert not app._picker_active and not _picker_card_drawn(driver), (
            f"`j` left {command}'s picker open over the composer; screen:\n{driver.screen()}"
        )
        assert driver.session.default_buffer.text == "j", (
            f"`j` did not reach the composer: {driver.session.default_buffer.text!r}"
        )
        # The fake account list cannot run a turn; the real context can.
        app.loop.account_context = account_context
        await driver.send(ENTER)
        # The send is the backend call, not the end of the failed turn after it.
        await driver.until(lambda: bool(backend.calls), what="Enter did not send the typed text")
        await driver.settle("settled screen after the send")
        assert sent() == [str([TextContent("j")])] and not _picker_card_drawn(driver), (
            f"sent {sent()}; screen:\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_a_panel_behind_a_running_slash_command_owns_its_keys(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    # /compact holds the slash lock; /tasks only shows information, so it opens
    # from its Enter and the keys after it never wait in the composer as a prompt.
    startup = _hold_startup(monkeypatch)
    startup.set()
    gate = asyncio.Event()

    async def held_compact(_app: TUIApp) -> str:
        await await_or_fail(gate.wait(), timeout=60, what="compact gate")
        return "compact: nothing to compact"

    monkeypatch.setattr(TUIApp, "slash_compact", held_compact)
    backend = FakeBackend([])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.settle("settled screen before /compact")
        try:
            await driver.send("/compact" + ENTER)
            await driver.until(
                lambda: app.slash_lock.holder is not None, what="/compact did not start"
            )
            await driver.send("/tasks" + ENTER + "zz" + ENTER)
            await driver.settle("keys taken while /compact runs")
            assert _window_drawn(driver, app._tasks_panel_window), (
                f"/tasks waited for /compact; screen:\n{driver.screen()}"
            )
        finally:
            gate.set()
        await driver.until(
            lambda: app.slash_lock.holder is None
            and (app._active_task is None or app._active_task.done()),
            what="/compact or a queued turn did not end",
        )
        await driver.settle("settled screen after /compact")
        sent = [str(messages[-1].content) for messages, _tools in backend.calls]
        assert not sent and driver.session.default_buffer.text == "", (
            f"keys typed for the panel were sent {sent} or left in the composer"
            f" {driver.session.default_buffer.text!r}"
        )
        assert _window_drawn(driver, app._tasks_panel_window), "the panel closed"


@pytest.mark.asyncio
async def test_a_second_picker_command_replaces_the_one_still_loading(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    startup = _hold_startup(monkeypatch)
    startup.set()
    gate = asyncio.Event()
    async with running_tui(root_home) as driver:
        app = driver.app
        _fake_accounts(app, monkeypatch)
        listed = app.loop.account_context.list_snapshot

        async def held_list() -> AccountListSnapshot:
            await await_or_fail(gate.wait(), what="accounts gate")
            return await listed()

        monkeypatch.setattr(app.loop.account_context, "list_snapshot", held_list)
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.settle("settled screen before /accounts")
        try:
            await driver.send("/accounts" + ENTER + "/accounts" + ENTER)
            await driver.until(
                lambda: _picker_card_drawn(driver), what="/accounts opened nothing"
            )
            await driver.settle("both commands taken")
            assert _picker_cards(driver) == 1, (
                f"two loads for one picker; screen:\n{driver.screen()}"
            )
            await driver.send(ESCAPE)
            await driver.until(lambda: not app._picker_active, what="Esc did not stop the load")
        finally:
            gate.set()
        await driver.settle("settled screen after the loads would have ended")
        assert not app._picker_active and not _picker_card_drawn(driver), (
            f"a picker opened after Esc; screen:\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_esc_while_remote_attaches_lets_the_attach_finish(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One remote session: /remote attaches without a picker. Esc then must not
    # cancel the attach halfway and leave the client attached with no view.
    startup = _hold_startup(monkeypatch)
    startup.set()
    row = RemoteSession("lab", "a1", "alpha", None)
    started, gate = asyncio.Event(), asyncio.Event()
    attached: list[str] = []

    async def discover(_client: object, _hosts: object = None) -> tuple:
        return (row,), ()

    async def attach(_client: object, _host: str, session: RemoteSession) -> None:
        started.set()
        await await_or_fail(gate.wait(), what="attach gate")
        attached.append(session.session_id)

    async def next_event(_client: object) -> str:
        return ""  # the link ended: the view stays, marked disconnected

    monkeypatch.setattr(RemoteSessionClient, "discover", discover)
    monkeypatch.setattr(RemoteSessionClient, "attach", attach)
    monkeypatch.setattr(RemoteSessionClient, "next_event", next_event)
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.settle("settled screen before /remote")
        try:
            await driver.send("/remote" + ENTER)
            await await_or_fail(started.wait(), what="/remote did not attach")
            await driver.send(ESCAPE)
            await driver.settle("Esc taken during the attach")
        finally:
            gate.set()
        await driver.until(lambda: not app._picker_active, what="the attach did not end")
        await driver.settle("settled screen after the attach")
        assert attached == ["a1"] and app._remote_view is not None, (
            f"Esc cut the attach: attached={attached}, view={app._remote_view}"
        )
        await app.slash_detach("")


@pytest.mark.asyncio
async def test_a_remote_row_chosen_during_startup_attaches_after_it(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The attach would replace the view that startup still draws: Enter on a
    # row waits for startup to end, with the picker still open.
    startup = _hold_startup(monkeypatch, before_first_page=True)
    _fake_remote_hosts(None, monkeypatch)
    attached: list[str] = []

    async def attach(_client: object, _host: str, session: RemoteSession) -> None:
        attached.append(session.session_id)

    async def next_event(_client: object) -> str:
        return ""  # the link ended: the view stays, marked disconnected

    monkeypatch.setattr(RemoteSessionClient, "attach", attach)
    monkeypatch.setattr(RemoteSessionClient, "next_event", next_event)
    async with running_tui(root_home, painted=False) as driver:
        app = driver.app
        await driver.send("/remote" + ENTER)
        await driver.until(lambda: app.remote_picker_active, what="/remote opened no picker")
        await driver.send(ENTER)
        await driver.settle("Enter taken during startup")
        assert attached == [] and app._remote_view is None and app.remote_picker_active, (
            f"a row chosen during startup attached at once: attached={attached},"
            f" view={app._remote_view}, picker open={app.remote_picker_active}"
        )
        startup.set()
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.send(ENTER)
        await driver.until(lambda: app._remote_view is not None, what="Enter after startup did not attach")
        assert attached == ["a1"], f"attached {attached}, expected the chosen row once"
        await app.slash_detach("")


def _assert_pages_adjacent(driver: Driver, what: str) -> None:
    """Resident pages touch, come in seq order, and no page or row shows twice."""

    durable = [
        descriptor
        for descriptor in driver.app._agent_navigation.transcript_control.history_pager.descriptors
        if not descriptor.key.startswith("live:")
    ]
    keys = [descriptor.key for descriptor in durable]
    assert len(keys) == len(set(keys)), f"{what}: a page is resident twice {keys}"
    for older, newer in pairwise(durable):
        assert older.page.newer == newer.page.older, (
            f"{what}: pages not adjacent: {older.page.newer} then {newer.page.older}"
        )
    seqs = [
        unit.value.seq
        for descriptor in durable
        for unit in descriptor.page.units
        if ":dependency:" not in unit.entry_id
    ]
    assert seqs == sorted(set(seqs)), f"{what}: resident rows out of seq order"
    driver.assert_in_order(what)


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [11, 23, 37])
async def test_random_navigation_keeps_pages_adjacent_and_in_order(
    root_home: RootHome, seed: int
) -> None:
    rng = random.Random(seed)
    keys = {"ctrl+up": CTRL_UP, "ctrl+down": CTRL_DOWN, "pageup": PAGE_UP, "pagedown": PAGE_DOWN}
    done: list[str] = []
    async with running_tui(root_home) as driver:
        for _step in range(40):
            action = rng.choice([*keys, "find+enter", "find+esc"])
            if action.startswith("find"):
                turn = rng.randrange(TURNS)
                done.append(f"{action} {_prompt(turn)}")
                await driver.send(CTRL_F)
                await driver.until(
                    driver.finder_drawn, what=f"seed {seed}: no finder after {done}"
                )
                await driver.send(_prompt(turn))
                await driver.settle(f"seed {seed}: finder settles after {done}")
                if action == "find+enter":
                    await driver.send(ENTER)
                else:
                    await driver.send(ESCAPE)
                    await driver.settle(f"seed {seed}: first Esc after {done}")
                    await driver.send(ESCAPE)
                await driver.until(
                    lambda: not driver.finder_drawn(),
                    what=f"seed {seed}: the finder stayed open after {done}",
                )
                if action == "find+enter":
                    # Accept leaves match highlighting on, which takes ctrl+f; Esc ends it.
                    await driver.settle(f"seed {seed}: accept settles after {done}")
                    await driver.send(ESCAPE)
            else:
                done.append(action)
                await driver.send(keys[action])
            await driver.settle(f"seed {seed}: screen settles after {done}")
            _assert_pages_adjacent(driver, f"seed {seed} after {done}")


class _RowPages:
    """Fake history source: page i holds the one row ``e{i}``; reads can be gated."""

    def __init__(self, total: int = 20) -> None:
        self.total = total
        self.gates: dict[str, asyncio.Event] = {}
        self.waiting: dict[str, asyncio.Event] = {}

    def row(self, index: int) -> TUIHistoryPage:
        return TUIHistoryPage(
            (TUIPaintSegment((TUIHistoryUnit(f"e{index}", index),)),),
            older=HistoryCursor(str(index)) if index else None,
            newer=HistoryCursor(str(index + 1)) if index + 1 < self.total else None,
        )

    async def _pass(self, name: str) -> None:
        if name in self.gates:
            self.waiting.setdefault(name, asyncio.Event()).set()
            await asyncio.wait_for(self.gates[name].wait(), 10)

    async def page(self, cursor=None, *, direction="older") -> TUIHistoryPage:
        if direction == "newer":
            await self._pass("newer")
            assert cursor is not None, "the pager read newer without a newer cursor"
            return self.row(int(cursor.value))
        return self.row(int(cursor.value) - 1 if cursor else self.total - 1)

    async def reveal(self, entry_id: str) -> TUIHistoryPage:
        await self._pass(entry_id)
        return self.row(int(entry_id[1:]))


def _resident(pager: PagedTranscriptHistory) -> list[str]:
    return [unit.entry_id for page in pager.pages for unit in page.units]


@pytest.mark.asyncio
async def test_a_page_whose_edge_moved_while_it_loaded_is_dropped() -> None:
    source = _RowPages()
    pager = PagedTranscriptHistory(source)
    pager.adopt(source.row(10))
    await pager.load("newer")
    await pager.load("newer")
    source.gates["newer"] = asyncio.Event()
    stale = asyncio.create_task(pager.load("newer"))
    try:
        await await_or_fail(
            asyncio.ensure_future(source.waiting.setdefault("newer", asyncio.Event()).wait()),
            what="the newer read of e13 started",
        )
        # Two older pages evict e12, so e13 no longer touches the newest page.
        await pager.load("older")
        await pager.load("older")
        assert _resident(pager) == ["e8", "e9", "e10", "e11"]
        source.gates["newer"].set()
        await await_or_fail(
            asyncio.gather(stale, return_exceptions=True), what="the stale e13 read"
        )
        # e13 is dropped; the newer edge is read again and e12 comes back.
        assert _resident(pager) == ["e9", "e10", "e11", "e12"], (
            "a page read for an edge that moved was attached"
        )
        await pager.load("older")
        assert _resident(pager) == ["e8", "e9", "e10", "e11"], "older paging is stuck"
    finally:
        stale.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["newer", "older"])
async def test_a_load_queued_behind_the_load_that_ended_its_edge_reads_nothing(
    direction: str,
) -> None:
    # Quick presses: each saw an open edge, but this one's load runs after an
    # earlier load reached the end. Its None cursor must not read the far end.
    source = _RowPages()
    pager = PagedTranscriptHistory(source)
    pager.adopt(source.row(18 if direction == "newer" else 1))
    await pager.load(direction)
    ended = ["e18", "e19"] if direction == "newer" else ["e0", "e1"]
    assert _resident(pager) == ended
    assert not (pager.can_load_newer if direction == "newer" else pager.can_load_older)
    assert not (await pager.load(direction)).segments, "a load past the ended edge read a page"
    assert _resident(pager) == ended, "a load past the ended edge wrapped to the far end"


async def _walk(
    pager: PagedTranscriptHistory, direction: str, what: str, seen: set[int]
) -> list[int]:
    """Load pages at one edge until it ends; every resident window stays whole."""

    for _press in range(1000):
        rows = [
            int(entry_id[1:])
            for entry_id in _resident(pager)
            if not entry_id.startswith("live:")
        ]
        seen.update(rows)
        # Printed notices alone may fill the window at the tail; they page older.
        assert rows or pager.can_load_older, f"{what}: no stored row and no older edge is left"
        assert len(pager.descriptors) <= pager.max_pages, f"{what}: over the page cap"
        assert rows == list(range(rows[0], rows[0] + len(rows))) if rows else True, (
            f"{what}: resident rows are not one gapless run: {rows}"
        )
        if not (pager.can_load_older if direction == "older" else pager.can_load_newer):
            return rows
        assert (await pager.load(direction)).segments, (
            f"{what}: the {direction} edge is set but its page did not attach"
        )
    raise AssertionError(f"{what}: the {direction} edge never ended")


def _print_stored(pager: PagedTranscriptHistory, source: _RowPages, count: int) -> None:
    # The store writes each row before the TUI prints it.
    for _row in range(count):
        source.total += 1
        pager.append_live(f"e{source.total - 1}", source.total - 1, position=source.total - 1)


async def _assert_both_edges(
    pager: PagedTranscriptHistory, source: _RowPages, notices: int, what: str
) -> None:
    seen: set[int] = set()
    newest = await _walk(pager, "newer", what, seen)
    assert newest[-1:] in ([], [source.total - 1]), f"{what}: paging newer stopped at {newest}"
    if notices:
        assert f"live:{notices - 1}" in _resident(pager), f"{what}: the newest notice was lost"
    oldest = await _walk(pager, "older", what, seen)
    assert oldest[0] == 0, f"{what}: paging older stopped at {oldest}"
    assert seen == set(range(source.total)), (
        f"{what}: rows never shown: {sorted(set(range(source.total)) - seen)}"
    )


@pytest.mark.asyncio
# 0 follows the live tail; 1-3 presses keep the tail page resident; 6 evict it.
@pytest.mark.parametrize("presses", [0, 1, 2, 3, 6])
@pytest.mark.parametrize("rows_before", [0, 200])
# One live segment, then more live segments than the page cap.
@pytest.mark.parametrize("rows", [30, 4 * PagedTranscriptHistory.max_segment_rows + 100])
# Printed rows the store never holds stay at the live end, bounded.
@pytest.mark.parametrize("notices", [0, 4 * PagedTranscriptHistory.max_segment_rows + 1])
async def test_live_rows_while_reading_old_history_keep_both_edges(
    presses: int, rows_before: int, rows: int, notices: int
) -> None:
    source = _RowPages()
    pager = PagedTranscriptHistory(source)
    pager.adopt(source.row(19))
    _print_stored(pager, source, rows_before)
    for _press in range(presses):
        await pager.load("older")
    _print_stored(pager, source, rows)
    for notice in range(notices):
        pager.append_live(f"live:{notice}", notice, position=source.total)
    what = f"presses={presses} rows_before={rows_before} rows={rows} notices={notices}"
    await _assert_both_edges(pager, source, notices, what)


@pytest.mark.asyncio
async def test_a_live_burst_after_returning_to_the_tail_keeps_both_edges() -> None:
    source = _RowPages()
    pager = PagedTranscriptHistory(source)
    pager.adopt(source.row(19))
    for _press in range(6):
        await pager.load("older")
    _print_stored(pager, source, 30)
    await _walk(pager, "newer", "return to the tail", set())
    assert not pager.can_load_newer, "the walk did not reach the tail"
    _print_stored(pager, source, 4 * pager.max_segment_rows + 100)
    await _assert_both_edges(pager, source, 0, "burst after the tail")


@pytest.mark.asyncio
# The wheel key is what terminals without mouse reports send for wheel-down.
@pytest.mark.parametrize("key", [PAGE_DOWN, "\x1b[63~"], ids=["pagedown", "wheel"])
async def test_paging_down_at_the_live_tail_of_a_long_turn_keeps_the_newest_rows(
    root_home: RootHome, key: str
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app

        def print_rows(rows: range) -> None:
            for row in rows:
                app.loop.store.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent(f"livemark {row}")])
                )
                app._print(Text(f"livemark {row}"))

        # More rows than the four-segment window holds: live segments evict each other.
        print_rows(range(600))
        await driver.until(lambda: "livemark 599" in driver.screen(), what="the live tail")
        await driver.settle("idle at the live tail")
        await driver.send(key)
        await driver.settle("idle after paging down")
        assert "livemark 599" in driver.screen(), (
            f"paging down at the live tail left the newest row:\n{driver.screen()}"
        )
        print_rows(range(600, 603))
        await driver.until(lambda: "livemark 602" in driver.screen(), what="new rows")
        marks = [int(m) for m in re.findall(r"livemark (\d+)", driver.screen())]
        assert marks == list(range(marks[0], 603)), (
            f"new rows after paging down left a gap: {marks}"
        )


@pytest.mark.asyncio
async def test_paging_up_past_a_long_live_turn_shows_the_rows_above_without_a_jump(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        for row in range(600):
            app.loop.store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"livemark {row}")])
            )
            app._print(Text(f"livemark {row}"))
        await driver.until(lambda: "livemark 599" in driver.screen(), what="the live tail")
        await driver.settle("idle at the live tail")
        # At the tail the widget drops the rows the pager evicted; the press
        # at its top loads older rows and must keep the view where it was.
        pager = app._agent_navigation.transcript_control.history_pager
        oldest = pager.descriptors[0].key
        above_live = loaded_above = 0
        for _press in range(200):
            before = driver.order()
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
            after = driver.order()
            if "livemark" in driver.screen():
                assert above_live == 0, (
                    f"PageUp above the live rows jumped back into them:\n{driver.screen()}"
                )
                continue
            if before and after and after != before:
                # Older rows, touching or overlapping the rows seen before. Folded
                # one-line cards fit a turn on screen, so a press that reaches the
                # resident top shows only an unnumbered marker above the same rows.
                moved_up = min(after) < min(before) or (
                    min(after) == min(before) and max(after) < max(before)
                )
                assert moved_up and (
                    min(before)[0] - 1 <= max(after)[0] and max(after) <= max(before)
                ), (
                    f"PageUp from {min(before)} did not show the rows just above it: "
                    f"{after}\n{driver.screen()}"
                )
                above_live += 1
                loaded_above += pager.descriptors[0].key != oldest
            if loaded_above == 3:
                return
        raise AssertionError(f"PageUp never moved past an older load: {above_live} moves")


@pytest.mark.asyncio
async def test_a_long_live_burst_keeps_the_widget_bounded_and_pages_back_without_gaps(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        pager = app._agent_navigation.transcript_control.history_pager
        resident_rows = pager.max_pages * pager.max_segment_rows
        call = ToolCall("zz193", "read", {"path": "x"})
        app._transcript.start_tool(call.id, call, Text("running before the burst"))
        rows = resident_rows + 300
        _store_and_print(app, range(rows))
        await driver.until(lambda: f"livemark {rows - 1}" in driver.screen(), what="the live tail")
        await driver.settle("idle at the live tail")
        units = app._transcript._units
        assert len(units) <= resident_rows + 8, (
            f"the widget kept {len(units)} units after the pager evicted down to {resident_rows} rows"
        )
        assert any(getattr(unit.value, "call", None) is call for unit in units), (
            "the running tool card started before the burst left the widget"
        )
        seen: set[int] = set()
        for _press in range(400):
            marks = [int(mark) for mark in re.findall(r"livemark (\d+)", driver.screen())]
            assert not marks or marks == list(range(marks[0], marks[0] + len(marks))), (
                f"PageUp showed rows with a gap or a repeat: {marks}\n{driver.screen()}"
            )
            seen.update(marks)
            if 0 in seen:
                break
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
        assert sorted(seen) == list(range(min(seen), rows)) and 0 in seen, (
            f"PageUp to the top missed rows: {sorted(set(range(rows)) - seen)[:20]}"
        )


@pytest.mark.asyncio
async def test_an_eviction_keeps_the_prompt_the_new_front_shows_above_its_failed_turn(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    store = ConversationStore(home / "sessions")
    try:
        for turn in range(300):
            store.append_message(Message(
                MessageRole.USER, [TextContent(f"prompt {turn}")],
                metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
            ))
            store.append_message(Message(
                MessageRole.ASSISTANT, [TextContent(f"answer {turn}")],
                metadata={FAILED_TURN_MARKER: True},
            ))
        failed_home = RootHome(home, store.root_dir, store.session_id)
    finally:
        store.close()
    async with running_tui(failed_home, painted=False) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        pager = app._agent_navigation.transcript_control.history_pager
        for _load in range(pager.max_pages - len(pager.descriptors)):
            await pager.load("older")
        app._render_active_resident_history()
        await driver.settle("idle at the tail of four stored pages")
        # The second stored page starts with a failed turn: its prompt is the
        # dependency row in front of it, shown in the widget by the first page.
        dependency = pager.descriptors[1].page.units[0]
        assert ":dependency:" in dependency.entry_id, pager.descriptors[1].page.units[:2]
        _store_and_print(app, range(1))
        assert pager.descriptors[0].page.units[0] is dependency, "the first stored page stayed"
        shown = [unit.history_identity for unit in app._transcript._units]
        assert (dependency.value.id, 0) in shown, (
            f"the prompt row above the failed turn at the pager front left the widget: {shown[:3]}"
        )


@pytest.mark.asyncio
async def test_text_streamed_under_the_head_row_survives_an_older_load(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        store = app.loop.store
        pager = app._agent_navigation.transcript_control.history_pager
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("head as stored")]))
        # A turn prints its text before it stores the row the text belongs to,
        # so the text is filed under the row before it: the head stored above.
        app._print(Text("streamed under the head"))
        # Enough rows that the startup page leaves and this segment pages older.
        for row in range(3 * pager.max_segment_rows):
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"livemark {row}")]))
            app._print(Text(f"livemark {row}"))
        await driver.settle("idle at the live tail")
        assert all(d.key.startswith("live:") for d in pager.descriptors), pager.descriptors
        # Any page load repaints the view from the pager; then its top row is resident.
        app._render_active_resident_history()
        await driver.settle("idle after the repaint")
        oldest = pager.descriptors[0].key
        for _press in range(100):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
            if pager.descriptors[0].key != oldest:
                break
        else:
            raise AssertionError(f"PageUp never loaded older rows:\n{driver.screen()}")
        # The older page ends before the head row, so its stored form cannot replace the text.
        assert "streamed under the head" in driver.screen(), (
            f"an older load replaced the streamed text with its stored row:\n{driver.screen()}"
        )


def _store_and_print(app: TUIApp, rows: range) -> None:
    for row in rows:
        app.loop.store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"livemark {row}")])
        )
        app._print(Text(f"livemark {row}"))


def _lines(driver: Driver) -> list[str]:
    return [row.strip() for row in driver.rows() if row.strip()]


@pytest.mark.asyncio
async def test_notices_of_a_long_turn_come_back_in_place_after_an_older_reload(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        pager = app._agent_navigation.transcript_control.history_pager
        for row in range(600):
            _store_and_print(app, range(row, row + 1))
            if row % 50 == 49:
                app._print_system(f"notice after {row}")
        await driver.until(lambda: "livemark 599" in driver.screen(), what="the live tail")
        await driver.settle("idle at the live tail")
        # PageUp to the startup rows: the older load there reads stored pages
        # around them and drops every printed segment of the turn.
        for _press in range(200):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
            if not any(d.key.startswith("live:") for d in pager.descriptors):
                break
        else:
            raise AssertionError(f"PageUp never reloaded older rows:\n{driver.screen()}")
        seen: set[str] = set()
        for _press in range(300):
            lines = _lines(driver)
            for index, line in enumerate(lines):
                if line.startswith("system · notice after "):
                    row = line.rsplit(" ", 1)[1]
                    seen.add(row)
                    assert index == 0 or lines[index - 1] == f"livemark {row}", (
                        f"notice after {row} is not under its row:\n{driver.screen()}"
                    )
            if "livemark 599" in driver.screen() and not pager.can_load_newer:
                break
            await driver.send(PAGE_DOWN)
            await driver.settle("idle after PageDown")
        else:
            raise AssertionError(f"PageDown never reached the tail:\n{driver.screen()}")
        assert seen == {str(row) for row in range(49, 600, 50)}, (
            f"notices lost after the older reload: {sorted(seen, key=int)}"
        )


class _AnswerHeldMidStream(FakeBackend):
    """Streams the first half of an answer, then waits for ``release``."""

    def __init__(self) -> None:
        super().__init__([])
        self.release = asyncio.Event()

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent("answer zz-mid"))
        await await_or_fail(self.release.wait(), what="the test released the answer")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(role=MessageRole.ASSISTANT, content=[TextContent("answer zz-mid")]),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("turn", ["prompt", "child completion wake"])
async def test_a_notice_printed_mid_answer_stays_under_the_answer_after_a_reload(
    root_home: RootHome, turn: str
) -> None:
    backend = _AnswerHeldMidStream()
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        if turn == "prompt":
            await driver.send("prompt zz-mid" + ENTER)
        else:
            await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
            # A wake turn stores delivery rows between the stream and the answer row.
            seed_completion(app.loop.store, "zzchild", child_session_path=str(root_home.home / "zzchild"),
                            description="zzchild", status="completed", text="zz done")
            app.loop.notify_background_persisted()
        await driver.until(lambda: "answer zz-mid" in driver.screen(), what="the streamed answer")
        # The answer is on screen but not stored yet.
        app._print_system("notice zz-mid")
        backend.release.set()
        await driver.until(lambda: app._loop_state == "idle", what="the end of the turn")
        await driver.settle("idle after the turn")

        def order() -> list[str]:
            marks = ("prompt zz-mid", "zzchild", "answer zz-mid", "notice zz-mid")
            return [mark for line in _lines(driver) for mark in marks if mark in line]

        live = order()
        assert live.index("answer zz-mid") < live.index("notice zz-mid"), driver.screen()
        # The theme change path: a reset reload from the stored rows.
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert order() == live, f"the reload moved the notice:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_a_wake_turn_completion_card_precedes_its_answer_live_and_after_a_reload(
    root_home: RootHome,
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("answer zz-wake")])])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        seed_completion(app.loop.store, "zzchild", child_session_path=str(root_home.home / "zzchild"),
                        description="zzchild", status="completed", text="zz done")
        app.loop.notify_background_persisted()
        await driver.until(lambda: "answer zz-wake" in driver.screen(), what="the wake answer")
        await driver.until(lambda: app._loop_state == "idle", what="the end of the turn")
        await driver.settle("idle after the turn")

        def order() -> list[str]:
            marks = ("turn started by", "zzchild", "answer zz-wake")
            return [mark for line in _lines(driver) for mark in marks if mark in line]

        live = order()
        # The wake-cause row stays out of the transcript; the causing card shows.
        assert live == ["zzchild", "answer zz-wake"], driver.screen()
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert order() == live, f"the reload moved the card:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_a_finished_background_child_shows_its_reply_once_live_and_after_a_reload(
    root_home: RootHome,
) -> None:
    """ZETA-480: the spawn card is painted from stored rows, so the view no longer tracks it."""
    from zeta.agent.receipt import receipt_tool_result
    from zeta.tools.agent import agent_result

    call = ToolCall("zzspawn", "agent", {"prompt": "inspect", "description": "zzchild", "background": True})

    def receipt(text: str, status: str) -> ToolResult:
        turns = 0 if status == "running" else 3
        return receipt_tool_result(call.id, agent_result(
            text, error=False, turns_used=turns, child_session_path=str(root_home.home / "zzchild"),
            status=status, stats={"turns_used": turns, "elapsed": 5.0, "tool_calls": 2},
        ))

    backend = FakeBackend([ScriptedTurn(content=[TextContent("answer zz-wake")])])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        store = app.loop.store
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        started = receipt("background agent started", "running")
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(Message(MessageRole.TOOL_RESULT, [TextContent(started.content)], tool_result=started))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("answer zz-spawned")]))
        app._rebuild_transcript()
        await driver.until(lambda: "answer zz-spawned" in driver.screen(), what="the stored spawn rows")
        note = seed_completion(store, "zzchild", child_session_path=str(root_home.home / "zzchild"),
                               description="zzchild", status="completed", text="zz done")
        app._handle_background_event(StreamEvent(
            StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=receipt("zz done", "completed"),
            data={"notification_id": note.id},
        ))
        app.loop.notify_background_persisted()
        await driver.until(lambda: "answer zz-wake" in driver.screen(), what="the wake answer")
        await driver.until(lambda: app._loop_state == "idle", what="the end of the turn")
        await driver.settle("idle after the turn")

        def replies() -> int:
            return sum("zz done" in line for line in _lines(driver))

        assert replies() == 1, f"the reply shows more than once live:\n{driver.screen()}"
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert replies() == 1, f"the reply shows more than once after a reload:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_an_approval_row_and_a_wake_card_keep_their_place_after_a_reload_and_a_resume(
    root_home: RootHome,
) -> None:
    call = ToolCall("zz374", "bash", {"command": "echo zz-out"})
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[call]),
        ScriptedTurn(content=[TextContent("answer zz-tool")]),
        ScriptedTurn(content=[TextContent("answer zz-wake")]),
    ])
    marks = (
        "approval · approved bash · echo zz-out", "bash echo zz-out", "answer zz-tool",
        "turn started by", "zzchild", "answer zz-wake",
    )
    # The wake-cause row stays out of the transcript live, after a reload and a resume.
    expected = [mark for mark in marks if mark != "turn started by"]

    def order(driver: Driver) -> list[str]:
        found = [mark for line in _lines(driver) for mark in marks if mark in line]
        # The live tool card's in-place update can show it twice until the next
        # repaint (also on main); only that repeat is collapsed, so a doubled
        # card or approval row still fails.
        tool = "bash echo zz-out"
        return [mark for index, mark in enumerate(found)
                if mark != tool or index == 0 or found[index - 1] != tool]

    async with running_tui(root_home, backend, ask_approval=True) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.send("prompt zz-tool" + ENTER)
        await driver.until(lambda: app.pending_approvals, what="the bash approval")
        await driver.send(f"/approve {call.id}" + ENTER)
        await driver.until(lambda: "answer zz-tool" in driver.screen(), what="the tool answer")
        await driver.until(lambda: app._loop_state == "idle", what="the end of the tool turn")
        seed_completion(app.loop.store, "zzchild", child_session_path=str(root_home.home / "zzchild"),
                        description="zzchild", status="completed", text="zz done")
        app.loop.notify_background_persisted()
        await driver.until(lambda: "answer zz-wake" in driver.screen(), what="the wake answer")
        await driver.until(lambda: app._loop_state == "idle", what="the end of the wake turn")
        await driver.settle("idle after the turns")
        live = order(driver)
        assert live == expected, driver.screen()
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert order(driver) == live, f"the reload moved or lost a row:\n{driver.screen()}"
    async with running_tui(root_home, FakeBackend([]), painted=False) as driver:
        await driver.until(lambda: "answer zz-wake" in driver.screen(), what="the resumed tail")
        await driver.settle("idle after the resume")
        assert order(driver) == live, f"the resume moved or lost a row:\n{driver.screen()}"


class _AcceptedThenHeld(FakeBackend):
    """Accepts the first request and holds it; later requests answer."""

    def __init__(self) -> None:
        super().__init__([])
        self.held = asyncio.Event()

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append((list(messages), list(tool_schemas)))
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if len(self.calls) == 1:
            self.held.set()
            await await_or_fail(asyncio.Event().wait(), what="the test abort")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(role=MessageRole.ASSISTANT, content=[TextContent("answer zz-retry")]),
        )


@pytest.mark.asyncio
async def test_a_card_shown_before_an_abort_is_not_shown_again_by_the_retry(
    root_home: RootHome,
) -> None:
    backend = _AcceptedThenHeld()
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        notification = seed_completion(app.loop.store, "zzchild", child_session_path=str(root_home.home / "zzchild"),
                                       description="zzchild", status="completed", text="zz done")
        app.loop.notify_background_persisted()
        await await_or_fail(backend.held.wait(), what="the accepted wake request")
        await driver.until(lambda: "zzchild" in driver.screen(), what="the card at acceptance")
        aborted = app._active_task
        app.abort_active()
        await driver.until(lambda: aborted.done() and not app._submissions.active, what="the aborted turn")
        # The abort came before the acknowledgement: the model gets the notification again.
        assert [entry.id for entry in app.loop.store.agent_notifications()] == [notification.id]
        app.loop.notify_background_persisted()
        await driver.until(lambda: "answer zz-retry" in driver.screen(), what="the retry answer")
        await driver.until(lambda: app._loop_state == "idle", what="the end of the retry")
        await driver.settle("idle after the retry")

        def cards() -> int:
            return sum("zzchild" in line for line in _lines(driver))

        assert len(backend.calls) == 2
        assert app.loop.store.agent_notifications() == []
        assert cards() == 1, driver.screen()
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert cards() == 1, f"the reload showed the card again:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_an_older_load_keeps_an_evicted_notice_on_the_top_row(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        pager = app._agent_navigation.transcript_control.history_pager
        assert not any(d.key.startswith("live:") for d in pager.descriptors), pager.descriptors
        segment = pager.max_segment_rows
        # One full printed segment; the next one starts with the notice.
        _store_and_print(app, range(segment))
        app._print_system("top notice")
        # Three more full segments: the first one and the startup page leave.
        _store_and_print(app, range(segment, 4 * segment))
        await driver.until(
            lambda: f"livemark {4 * segment - 1}" in driver.screen(), what="the live tail"
        )
        await driver.settle("idle at the live tail")
        # Any page load repaints the view from the pager; then the notice is its top row.
        app._render_active_resident_history()
        await driver.settle("idle after the repaint")
        # Off the tail, the widget keeps the rows the pager evicts next.
        await driver.send(PAGE_UP)
        await driver.settle("idle after PageUp")
        # One more segment evicts the notice's segment; the view still shows it.
        _store_and_print(app, range(4 * segment, 5 * segment))
        await driver.settle("idle after more rows")
        oldest = pager.descriptors[0].key
        for _press in range(200):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
            if pager.descriptors[0].key != oldest:
                break
        else:
            raise AssertionError(f"PageUp never loaded older rows:\n{driver.screen()}")
        assert driver.top().strip() == "system · top notice", (
            f"the older load moved the view off the notice:\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_background_and_remote_notices_come_back_in_place_after_a_reload(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        _store_and_print(app, range(2))
        app._handle_background_notice("zz background notice")
        app._handle_background_event(
            StreamEvent(StreamEventType.ERROR, error=ErrorInfo("backend_error", "zz background error"))
        )
        app._print_on_screen("zz remote notice")
        _store_and_print(app, range(2, 4))
        await driver.until(lambda: "livemark 3" in driver.screen(), what="the live tail")
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        lines = _lines(driver)
        for notice in ("zz background notice", "zz background error", "system · zz remote notice"):
            shown = [index for index, line in enumerate(lines) if notice in line]
            assert len(shown) == 1, f"{notice!r} shown {len(shown)} times after the reload:\n{driver.screen()}"
            assert lines.index("livemark 1") < shown[0] < lines.index("livemark 2"), (
                f"{notice!r} is not under its row:\n{driver.screen()}"
            )


@pytest.mark.asyncio
async def test_a_background_config_change_shows_once_with_its_stored_row_after_a_reload(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        _store_and_print(app, range(2))
        # The live config owner shows the change now and stores its harness row at the next boundary.
        app.loop._live_config_notices.append(("skills: zzadded", True))
        app._handle_background_event(
            StreamEvent(StreamEventType.CONFIG_CHANGED, data={"message": "skills: zzadded"})
        )
        await app.loop._flush_live_config_notices()
        _store_and_print(app, range(2, 4))
        await driver.until(lambda: "livemark 3" in driver.screen(), what="the live tail")
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        shown = [line for line in _lines(driver) if "zzadded" in line]
        assert len(shown) == 1, f"the config change shown {len(shown)} times:\n{driver.screen()}"


async def _rows_before_and_after_a_reload(
    driver: Driver, shown: Callable[[str], bool]
) -> tuple[list[str], list[str]]:
    await driver.settle("idle before the reload")
    before = [line for line in _lines(driver) if shown(line)]
    driver.app._rebuild_transcript()
    await driver.settle("idle after the reload")
    return before, [line for line in _lines(driver) if shown(line)]


@pytest.mark.asyncio
async def test_an_output_limit_recovery_shows_once_after_a_reload(root_home: RootHome) -> None:
    backend = FakeBackend(
        [ScriptedTurn(stop_reason="max_tokens"), ScriptedTurn(content=[TextContent("answer zzol")])]
    )
    async with running_tui(root_home, backend) as driver:
        await driver.send("prompt zz-ol" + ENTER)
        await driver.until(lambda: "answer zzol" in driver.screen(), what="the answer")
        before, after = await _rows_before_and_after_a_reload(
            driver, lambda line: "output token limit" in line or "output-limit" in line
        )
        assert len(before) == 1, driver.screen()
        assert len(after) == 1, f"the recovery shown {len(after)} times after the reload:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_a_turn_error_with_no_stored_row_survives_a_reload(root_home: RootHome) -> None:
    # max_turns stops the turn without a failed-turn row.
    backend = FakeBackend([ScriptedTurn(tool_calls=[ToolCall("zzc1", "nosuchtool", {})])] * 3)
    async with running_tui(root_home, backend) as driver:
        driver.app.loop.max_turns = 1
        await driver.send("prompt zz-maxturns" + ENTER)
        await driver.until(lambda: "max_turns" in driver.screen(), what="the error card")
        before, after = await _rows_before_and_after_a_reload(driver, lambda line: "max_turns" in line)
        assert len(before) == 1, driver.screen()
        assert len(after) == 1, f"the error card shown {len(after)} times after the reload:\n{driver.screen()}"


class _FailingBackend(CompletionBackend):
    """A provider error: the loop stores its failed-turn row first."""

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo("backend_error", "zz provider down"))


@pytest.mark.asyncio
async def test_a_turn_error_with_a_stored_row_shows_once_after_a_reload(root_home: RootHome) -> None:
    async with running_tui(root_home, _FailingBackend()) as driver:  # type: ignore[arg-type]
        await driver.send("prompt zz-fail" + ENTER)
        await driver.until(lambda: "zz provider down" in driver.screen(), what="the error card")
        before, after = await _rows_before_and_after_a_reload(driver, lambda line: "zz provider down" in line)
        assert len(before) == 1, driver.screen()
        assert len(after) == 1, f"the error card shown {len(after)} times after the reload:\n{driver.screen()}"


class _ToolCallThenCutBackend(CompletionBackend):
    """A stream cut after a tool call: the loop stores the failed row, then a cancelled tool result."""

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [ToolUseContent(ToolCall("zzt1", "read", {"path": "x"}))]),
            data={"truncated": True},
        )


@pytest.mark.asyncio
async def test_a_failed_turn_with_a_tool_call_shows_its_error_once_after_a_reload(root_home: RootHome) -> None:
    async with running_tui(root_home, _ToolCallThenCutBackend()) as driver:  # type: ignore[arg-type]
        await driver.send("prompt zz-cut" + ENTER)
        await driver.until(lambda: "stream_error" in driver.screen(), what="the error card")
        store = driver.app.loop.store
        assert store.entry(store.last_message_ref()).data["message"]["role"] == "tool_result"
        before, after = await _rows_before_and_after_a_reload(driver, lambda line: "stream_error" in line)
        assert len(before) == 1, driver.screen()
        assert len(after) == 1, f"the error card shown {len(after)} times after the reload:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_a_new_error_after_an_older_failed_row_survives_a_reload(root_home: RootHome) -> None:
    async with running_tui(root_home, _FailingBackend()) as driver:  # type: ignore[arg-type]
        app = driver.app
        await driver.send("prompt zz-fail" + ENTER)
        await driver.until(lambda: "zz provider down" in driver.screen(), what="the error card")
        await driver.settle("idle after the failed turn")
        # As after /retry: no new row, so the head is still the older failed row with another error.
        event = StreamEvent(StreamEventType.ERROR, error=ErrorInfo("max_turns", "zz new error"))
        await await_or_fail(
            app._print_special_event(
                event,
                render_event(event),
                suppress_errors=False,
                user_text="",
                retry_message=Message(MessageRole.USER, []),
            ),
            what="the new error row",
        )
        await driver.until(lambda: "zz new error" in driver.screen(), what="the new error card")
        before, after = await _rows_before_and_after_a_reload(driver, lambda line: "zz new error" in line)
        assert len(before) == 1, driver.screen()
        assert len(after) == 1, f"the new error shown {len(after)} times after the reload:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_a_presented_completion_card_survives_a_reload(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        _store_and_print(app, range(2))
        seed_completion(app.loop.store, "zzchild", child_session_path=str(root_home.home / "zzchild"),
                        description="zzchild", status="completed", text="zz done")
        flow = await app.loop._ensure_step_delivery()
        await flow.prepare_request("terminal_fallback", [])
        event = app.loop._delivery_publication_events(flow.active_publications)[0]
        assert await await_or_fail(
            app._present_agent_notification(event, blank_before=True), what="the presented card"
        )
        _store_and_print(app, range(2, 4))
        await driver.until(lambda: "livemark 3" in driver.screen(), what="the live tail")
        before, after = await _rows_before_and_after_a_reload(driver, lambda line: "zzchild" in line)
        assert len(before) == 1, driver.screen()
        assert len(after) == 1, f"the card shown {len(after)} times after the reload:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_a_relay_notice_shows_once_after_a_reload(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        _store_and_print(app, range(2))
        app.loop._notice_relay("rejoined")
        await await_or_fail(app.loop._relay_notice_task, what="the relay notice")
        await driver.until(lambda: "joined again" in driver.screen(), what="the relay notice row")
        before, after = await _rows_before_and_after_a_reload(driver, lambda line: "joined again" in line)
        assert len(before) == 1, driver.screen()
        assert len(after) == 1, f"the relay notice shown {len(after)} times after the reload:\n{driver.screen()}"


class _EarlyCloseOnceBackend(CompletionBackend):
    """The first stream ends early, so the completion owner retries and says so."""

    def __init__(self) -> None:
        self.calls = 0

    async def _completion_wait(self, delay: float) -> None:
        del delay

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.calls += 1
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if self.calls == 1:
            return
        reply = Message(MessageRole.ASSISTANT, [TextContent("answer zz-retry")])
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=reply.content[0])
        yield StreamEvent(StreamEventType.MESSAGE_END, message=reply)


class _PartialThenRetryBackend(CompletionBackend):
    """The first stream ends after a partial answer; the retry waits for ``release``."""

    def __init__(self) -> None:
        self.calls = 0
        self.waiting, self.release = asyncio.Event(), asyncio.Event()

    async def _completion_wait(self, delay: float) -> None:
        del delay
        self.waiting.set()
        await await_or_fail(self.release.wait(), what="the test released the retry")

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.calls += 1
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if self.calls == 1:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent("partial zz-discarded"))
            return
        reply = Message(MessageRole.ASSISTANT, [TextContent("answer zz-retry")])
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=reply.content[0])
        yield StreamEvent(StreamEventType.MESSAGE_END, message=reply)


class _AnswerWriteHold:
    """Holds the answer row's write before it takes the store lock, or while it holds it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, where: str) -> None:
        self.entered, self.release = threading.Event(), threading.Event()
        # In the lock, the turn's last write waits too, so a check lands before the turn ends.
        self.tail_entered, self.tail_release = threading.Event(), threading.Event()
        if where == "before the lock":
            append = ConversationStore.append_message_with_approval_requests_async

            async def held_append(store: ConversationStore, message: Message, *args: object) -> object:
                if message.role is MessageRole.ASSISTANT:
                    self.entered.set()
                    while not self.release.is_set():
                        # test-contract: latency poll a thread event without blocking the loop
                        await asyncio.sleep(0.01)
                return await append(store, message, *args)

            # test-contract: seam holds the answer write before it reaches the store
            monkeypatch.setattr(
                ConversationStore, "append_message_with_approval_requests_async", held_append
            )
        elif where == "in the lock":
            write_bytes = ConversationStore._write_bytes

            def held_write_bytes(store: ConversationStore, data: bytes) -> None:
                # Never hold the event loop's thread: only the off-loop answer write waits.
                off_loop = threading.current_thread() is not threading.main_thread()
                if b"answer zz-" in data and off_loop:
                    self.entered.set()
                    self.release.wait(10)
                elif b"pending_queue_closed" in data and off_loop and self.release.is_set():
                    self.tail_entered.set()
                    self.tail_release.wait(10)
                write_bytes(store, data)

            # test-contract: seam holds the answer write while it holds the store lock
            monkeypatch.setattr(ConversationStore, "_write_bytes", held_write_bytes)
            install = ConversationStore._before_committed_install
            self.install_release = asyncio.Event()

            async def held_install(store: ConversationStore) -> None:
                # The loop learns of the answer write only after the reload painted its page.
                if self.release.is_set() and not self.install_release.is_set():
                    await await_or_fail(self.install_release.wait(), what="the answer install released")
                await install(store)

            # test-contract: seam holds the loop's install of the answer write
            monkeypatch.setattr(ConversationStore, "_before_committed_install", held_install)
        else:
            # The backend holds the stream or its retry wait: the answer is not written.
            self.entered.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "hold"),
    [
        ("answer streaming", "stream"),
        ("answer printed", "before the lock"),
        ("answer printed", "in the lock"),
        ("retry row", "before the lock"),
        ("notice under the answer", "before the lock"),
        ("queued page load", "before the lock"),
        ("finder reveal", "before the lock"),
        ("discarded attempt", "retry wait"),
    ],
)
async def test_a_reload_while_the_answer_is_not_stored_shows_it_once_in_place(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch, case: str, hold: str
) -> None:
    # A reset reload (theme, branch, repair) or a reveal (finder, ctrl+down) can land
    # after the answer is printed and before its row is stored: the printed answer
    # must neither go nor double.
    write = _AnswerWriteHold(monkeypatch, hold)
    if hold == "stream":
        backend: CompletionBackend = _AnswerHeldMidStream()
        answer = "answer zz-mid"
    elif case == "retry row":
        backend, answer = _EarlyCloseOnceBackend(), "answer zz-retry"
    elif case == "discarded attempt":
        backend, answer = _PartialThenRetryBackend(), "answer zz-retry"
    else:
        backend = FakeBackend([ScriptedTurn(content=[TextContent("answer zz-held")])])
        answer = "answer zz-held"
    retried = case in {"retry row", "discarded attempt"}
    marks = ["prompt zz-", *(["retry scheduled"] if retried else []), answer]
    if case == "notice under the answer":
        marks.append("notice zz-held")
    all_marks, shown_marks = marks, marks[:-1]
    # A held retry has printed no answer yet: only the rows before it show.
    answer_due = False

    def assert_once_in_order(when: str) -> None:
        lines = _lines(driver)
        assert not any("zz-discarded" in line for line in lines), (
            f"{when}: the partial of a reset attempt came back:\n{driver.screen()}"
        )
        marks = shown_marks if hold == "retry wait" and not answer_due else all_marks
        shown = [[index for index, line in enumerate(lines) if mark in line] for mark in marks]
        assert all(len(at) == 1 for at in shown), f"{when}: {marks} shown {shown}:\n{driver.screen()}"
        assert [at[0] for at in shown] == sorted(at[0] for at in shown), (
            f"{when}: rows out of order:\n{driver.screen()}"
        )

    async with running_tui(root_home, backend) as driver:  # type: ignore[arg-type]
        app = driver.app
        try:
            await driver.send("prompt zz-table" + ENTER)
            if isinstance(backend, _PartialThenRetryBackend):
                # The reset attempt's partial is gone from the screen; the retry waits.
                await driver.until(backend.waiting.is_set, what="the retry wait")
            else:
                await driver.until(lambda: answer in driver.screen(), what="the printed answer")
            await driver.until(write.entered.is_set, what="the answer write held")
            if case == "notice under the answer":
                app._print_system("notice zz-held")
            if case == "finder reveal":
                # The finder previews an old match (a reveal), and Esc reveals the tail.
                await driver.send(CTRL_F)
                await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
                await driver.send(OLD_WORDS[3])
                await driver.until(
                    lambda: _prompt(3) in driver.screen() and driver.idle(),
                    what="the finder did not preview the old match",
                )
                # vi insert mode: the first Esc leaves insert mode, the second closes.
                await driver.send(ESCAPE)
                await driver.until(driver.idle, what="settled screen after the first Esc")
                await driver.send(ESCAPE)
                await driver.until(lambda: not driver.finder_drawn(), what="Esc did not close the finder")
            else:
                app._rebuild_transcript()
            if hold == "in the lock":
                # The held write holds the reload's read too. Its page lands before the loop
                # installs the answer write; the answer shows once then and after the
                # install, before the turn ends.
                write.release.set()
                await driver.settle("idle after the reload")
                assert_once_in_order("the reload painted before the loop installed the answer write")
                write.install_release.set()
                await driver.until(write.tail_entered.is_set, what="the turn's last write held")
                await driver.settle("idle after the install")
                assert_once_in_order("the loop installed the answer write before the turn ended")
            else:
                await driver.settle("idle after the reload")
                assert_once_in_order("reloaded before the answer row is stored")
            if case == "queued page load":
                # Quick presses queue loads while the answer row is not stored (ZETA-282).
                for key in (PAGE_UP, PAGE_UP, PAGE_DOWN, PAGE_DOWN, PAGE_DOWN, PAGE_DOWN):
                    await driver.send(key)
        finally:
            write.release.set()
            write.tail_release.set()
            if hold == "in the lock":
                write.install_release.set()
            if isinstance(backend, (_AnswerHeldMidStream, _PartialThenRetryBackend)):
                backend.release.set()
        answer_due = True
        await driver.until(lambda: app._loop_state == "idle", what="the end of the turn")
        await driver.settle("idle after the turn")
        pager = app._agent_navigation.transcript_control.history_pager

        async def to_the_tail() -> None:
            for _press in range(20):
                if not pager.can_load_newer and answer in driver.screen():
                    return
                await driver.send(PAGE_DOWN)
                await driver.settle("idle after PageDown")

        await to_the_tail()
        assert _prompt(0) not in driver.screen(), f"a load wrapped to the first page:\n{driver.screen()}"
        assert_once_in_order("after the turn")
        app._rebuild_transcript()
        await driver.settle("idle after the reload of the stored turn")
        await to_the_tail()
        assert_once_in_order("reloaded after the turn")


def _painted(app: TUIApp) -> str:
    """The plain text of every row the transcript holds, on screen or not."""

    return "\n".join(_painted_unit(app, unit) for unit in app._transcript._units)


def _painted_unit(app: TUIApp, unit: object) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", app._transcript._render_unit(unit, 120))


_LONG_TURN_CASES = {
    "one answer": (["prompt zz-a"], [ScriptedTurn(content=[TextContent("answer zz-a")])], []),
    "two answers": (
        ["prompt zz-a", "prompt zz-b"],
        [ScriptedTurn(content=[TextContent("answer zz-a")]), ScriptedTurn(content=[TextContent("answer zz-b")])],
        [],
    ),
    "tool call": (
        ["prompt zz-a"],
        [
            ScriptedTurn(
                content=[TextContent("answer zz-a")],
                tool_calls=[ToolCall("zzcall", "read", {"path": "zz-missing.txt"})],
            ),
            ScriptedTurn(content=[TextContent("answer zz-b")]),
        ],
        # The tool card prints with the turn and comes with the stored tool result row.
        ["read path=zz-missing.txt"],
    ),
    "thinking answer": (
        ["prompt zz-a"],
        [ScriptedTurn(content=[ThinkingContent("thought zz-t"), TextContent("answer zz-a")])],
        # The store keeps no unsigned thought: the printed thought stays, folded.
        ["✱ thought ·"],
    ),
    "signed thinking answer": (
        ["prompt zz-a"],
        [ScriptedTurn(content=[ThinkingContent("thought zz-t", "sig-t"), TextContent("answer zz-a")])],
        # The stored answer paints its thought folded, above its text.
        ["✱ thought"],
    ),
    # The second prompt is typed while the first answer streams, after its last
    # tool boundary: it prints then, and is stored a whole turn later.
    "late steer": (
        ["prompt zz-a", "prompt zz-late"],
        [ScriptedTurn(content=[TextContent("answer zz-a")], delay=1.5), ScriptedTurn(content=[TextContent("answer zz-b")])],
        [],
    ),
}


@pytest.mark.parametrize("case", list(_LONG_TURN_CASES))
@pytest.mark.asyncio
async def test_scrolling_back_over_long_turns_shows_each_row_once(root_home: RootHome, case: str) -> None:
    # More printed rows than one live segment follow the turns. Scrolling up evicts
    # the newest live segment but keeps the one with the printed answers; scrolling
    # down then reads their stored rows in while those printed copies are resident.
    prompts, turns, extra = _LONG_TURN_CASES[case]
    answers = sorted({block.text for turn in turns for block in turn.content if isinstance(block, TextContent)})
    marks = [*prompts, *answers, *extra, "prompt zz-unstored"]
    backend = FakeBackend(turns)
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        pager = app._agent_navigation.transcript_control.history_pager
        for sent, prompt in enumerate(prompts, 1):
            await driver.send(prompt + ENTER)
            if case == "late steer" and sent < len(prompts):
                await driver.until(lambda: len(backend.calls) == 1, what="the first turn streams")
                continue
            calls = len(turns) if sent == len(prompts) else sent
            await driver.until(
                lambda calls=calls: len(backend.calls) == calls and app._loop_state == "idle", what="the turn"
            )
        await driver.settle("idle after the turns")
        # A prompt the store never holds (a retry, a cancelled send) prints after
        # a stored row no page shows yet: it stays its own row, not that row's copy.
        app.loop.store.append_message(Message(MessageRole.ASSISTANT, [TextContent("zz-head")]))
        app._print_user(Message(MessageRole.USER, [TextContent("prompt zz-unstored")]))
        _store_and_print(app, range(pager.max_segment_rows + 2))
        await driver.settle("idle at the live tail")

        def shown(when: str) -> None:
            painted = _painted(app)
            counts = {mark: painted.count(mark) for mark in marks}
            assert all(count == 1 for count in counts.values()), f"{when}: {counts}\n{painted}"
            if case.endswith("thinking answer"):
                # The printed thought stays above its answer (ZETA-342).
                assert painted.index("✱ thought") < painted.index("answer zz-a"), f"{when}: thought below its answer\n{painted}"

        shown("at the live tail")
        for _press in range(200):
            if pager.can_load_newer:
                break
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
        else:
            raise AssertionError(f"PageUp never evicted the newest live rows:\n{driver.screen()}")
        for _press in range(200):
            if not pager.can_load_newer and "livemark 129" in driver.screen():
                break
            await driver.send(PAGE_DOWN)
            await driver.settle("idle after PageDown")
        else:
            raise AssertionError(f"PageDown never reached the tail:\n{driver.screen()}")
        shown("back at the tail")


@pytest.mark.asyncio
async def test_a_repaint_after_the_turn_shows_the_stored_answer_once(root_home: RootHome) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("answer zz-a")])])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        await driver.send("prompt zz-a" + ENTER)
        await driver.until(lambda: backend.calls and app._loop_state == "idle", what="the turn")
        await driver.settle("idle after the turn")
        # The answer's printed rows became its stored row: a plain repaint of the
        # resident pages still holds it.
        app._paint_loaded_history(app._transcript, active=False)
        await driver.settle("idle after the repaint")
        painted = _painted(app)
        assert painted.count("answer zz-a") == 1, f"the repaint shows the answer {painted.count('answer zz-a')}x:\n{painted}"


@pytest.mark.asyncio
async def test_a_repaint_keeps_the_finished_thought_header_and_its_fold(root_home: RootHome) -> None:
    turn = ScriptedTurn(content=[ThinkingContent("plan zz-t"), TextContent("answer zz-t")])
    backend = FakeBackend([turn])
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        await driver.send("prompt zz-t" + ENTER)
        await driver.until(lambda: backend.calls and app._loop_state == "idle", what="the turn")
        await driver.settle("idle after the turn")
        app._paint_loaded_history(app._transcript, active=False)
        await driver.settle("idle after the repaint")
        painted = _painted(app)
        assert painted.count("✱ thought ·") == 1, f"the repaint lost the thought header:\n{painted}"
        assert "plan zz-t" not in painted, f"a finished thought shows folded:\n{painted}"
        # Opened, it stays open with its header through the next repaint.
        (thought,) = (unit for unit in app._transcript._units if "✱ thought" in _painted_unit(app, unit))
        assert app._transcript.toggle_fold(thought)
        app._paint_loaded_history(app._transcript, active=False)
        await driver.settle("idle after the second repaint")
        painted = _painted(app)
        assert painted.count("✱ thought ·") == 1 and painted.count("plan zz-t") == 1, painted


_THOUGHT_CASES = {
    "before the answer": (
        [ScriptedTurn(content=[ThinkingContent("plan zz-t", "sig-t"), TextContent("answer zz-a")])],
        ["prompt zz-a", "✱ thought", "answer zz-a"],
    ),
    "before a tool call": (
        [
            ScriptedTurn(
                content=[ThinkingContent("plan zz-t", "sig-t")],
                tool_calls=[ToolCall("zz439", "read", {"path": "zz-missing.txt"})],
            ),
            ScriptedTurn(content=[TextContent("answer zz-a")]),
        ],
        ["prompt zz-a", "✱ thought", "read path=zz-missing.txt", "answer zz-a"],
    ),
}


@pytest.mark.parametrize("case", list(_THOUGHT_CASES))
@pytest.mark.asyncio
async def test_a_thought_keeps_its_folded_row_live_after_a_reload_and_a_resume(
    root_home: RootHome, case: str
) -> None:
    # ZETA-439: a resume lost every thought row, and a thought before a tool call
    # was gone live as soon as its message ended.
    turns, expected = _THOUGHT_CASES[case]
    backend = FakeBackend(turns)

    def order(app: TUIApp) -> list[str]:
        return [mark for line in _painted(app).splitlines() for mark in expected if mark in line]

    async with running_tui(root_home, backend) as driver:
        app = driver.app
        await driver.send("prompt zz-a" + ENTER)
        await driver.until(lambda: len(backend.calls) == len(turns) and app._loop_state == "idle", what="the turn")
        await driver.settle("idle after the turn")
        assert order(app) == expected, f"live:\n{_painted(app)}"
        # Opened on its live row, the thought stays open when the stored row repaints it.
        (thought,) = (unit for unit in app._transcript._units if "✱ thought" in _painted_unit(app, unit))
        assert app._transcript.toggle_fold(thought)
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert order(app) == expected, f"the reload moved or lost a row:\n{_painted(app)}"
        assert "plan zz-t" in _painted(app), f"the reload folded the opened thought:\n{_painted(app)}"
    async with running_tui(root_home, FakeBackend([]), painted=False) as driver:
        app = driver.app
        await driver.until(lambda: "answer zz-a" in driver.screen(), what="the resumed tail")
        await driver.settle("idle after the resume")
        assert order(app) == expected, f"the resume moved or lost a row:\n{_painted(app)}"
        # The replayed thought is folded and opens like a live one.
        assert "plan zz-t" not in _painted(app), _painted(app)
        (thought,) = (unit for unit in app._transcript._units if "✱ thought" in _painted_unit(app, unit))
        assert app._transcript.toggle_fold(thought)
        assert "plan zz-t" in _painted(app), _painted(app)


def test_a_print_under_a_collapsed_answer_keeps_the_answer() -> None:
    source = _RowPages()
    pager = PagedTranscriptHistory(source)
    pager.adopt(source.row(19))
    pager.append_live("live:1", "answer printed", position=20)
    pager.collapse_live([("live:1", 0)], TUIHistoryUnit("a20", "answer stored"))
    # A later print under the stored head row takes the next free ordinal.
    pager.append_live("a20", "notice", position=20, unit_ordinal=pager.next_ordinal("a20"))
    units = [(unit.entry_id, unit.unit_ordinal, unit.value) for page in pager.pages for unit in page.units]
    assert units[-2:] == [("a20", 0, "answer stored"), ("a20", 1, "notice")], units


@pytest.mark.asyncio
async def test_a_reload_keeps_the_view_on_the_printed_row_at_its_top(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        _store_and_print(app, range(80))
        await driver.until(lambda: "livemark 79" in driver.screen(), what="the live tail")
        await driver.settle("idle at the live tail")
        for _press in range(20):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
            if driver.top().strip().startswith("livemark ") and "livemark 79" not in driver.screen():
                break
        else:
            raise AssertionError(f"PageUp never left the tail:\n{driver.screen()}")
        top = driver.top().strip()
        # A reset reload (theme change) repaints from stored rows while the view
        # top is a row printed live: the view stays on that row.
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert driver.top().strip() == top, f"the reload moved the view off {top!r}:\n{driver.screen()}"


def _small_root_home(path: Path) -> RootHome:
    path.mkdir(mode=0o700)
    store = ConversationStore(path / "sessions")
    try:
        store.append_message(
            Message(
                MessageRole.USER,
                [TextContent("session start")],
                metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
            )
        )
        return RootHome(path, store.root_dir, store.session_id)
    finally:
        store.close()


async def _end_past_an_evicted_tail_follows_it(shared_root_home: SharedRootHome) -> None:
    async with running_tui(await shared_root_home.clean()) as driver:
        await _ctrl_up_past(driver, TURNS - 30)
        await driver.settle("idle in old history")
        app = driver.app
        pager = app._agent_navigation.transcript_control.history_pager
        assert pager.can_load_newer, "the resident pages reach the session tail"
        keys = tuple(descriptor.key for descriptor in pager.descriptors)
        # End in the empty composer goes to the bottom and reads the session tail page.
        await driver.send(END)
        await driver.until(
            lambda: tuple(descriptor.key for descriptor in pager.descriptors) != keys,
            what="End loaded the newer page",
        )
        await driver.settle("idle after End")
        assert app._viewed_transcript().follow_tail, (
            f"End left the view off the tail; top={driver.top()!r}\n{driver.screen()}"
        )
        assert _answer(TURNS - 1) in driver.screen(), f"End did not show the last answer:\n{driver.screen()}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["back-at-tail", "turns-after-scroll", "mid-transcript", "collapsed-answer", "end-past-evicted-tail"],
)
async def test_a_rebuild_keeps_the_tail_or_the_scrolled_row(
    tmp_path: Path, shared_root_home: SharedRootHome, case: str
) -> None:
    if case == "end-past-evicted-tail":
        await _end_past_an_evicted_tail_follows_it(shared_root_home)
        return
    home = await asyncio.to_thread(_small_root_home, tmp_path / "home")
    # Blank lines keep each line of the two first answers its own row: 49 rows each.
    long = [
        ScriptedTurn(content=[TextContent("\n\n".join(f"zzanswer-{n} line {i}" for i in range(25)))])
        for n in (1, 2)
    ]
    # A tool row printed live is shorter than the same row rebuilt from the store.
    tool = ScriptedTurn(tool_calls=[ToolCall("zzt1", "nosuchtool", {})])
    short = [ScriptedTurn(content=[TextContent(f"zzanswer-{n} line 24")]) for n in (3, 4, 5)]
    backend = FakeBackend([*long, tool, *short])

    async def turn(n: int) -> None:
        await driver.settle("idle before the prompt")
        await driver.send(f"zzprompt-{n}" + ENTER)
        await driver.until(lambda: f"zzanswer-{n} line 24" in driver.screen(), what=f"answer {n}", seconds=30)
        await driver.settle("idle after the answer")

    async with running_tui(home, backend, painted=False) as driver:
        transcript = driver.app._transcript
        await turn(1)
        await turn(2)
        scrolled = case in {"mid-transcript", "collapsed-answer"}
        if case != "collapsed-answer":
            # Rows painted from the store name their stored entries, so a rebuild finds them.
            driver.app._rebuild_transcript()
            await driver.settle("idle after the first rebuild")
        # Else the view stays on answers printed live and collapsed into their stored rows.
        await turn(3)
        for _press in range(2):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
        assert not transcript.follow_tail, "PageUp never left the tail"
        if not scrolled:
            for _press in range(20):
                if transcript.follow_tail:
                    break
                await driver.send(PAGE_DOWN)
                await driver.settle("idle after PageDown")
            assert transcript.follow_tail, "PageDown never reached the tail"
        if case == "turns-after-scroll":
            await turn(4)
            await turn(5)
        top = driver.top().strip()
        # A theme change rebuilds the root transcript from stored rows.
        driver.app._rebuild_transcript()
        await driver.settle("idle after the rebuild")
        if scrolled:
            assert not transcript.follow_tail, f"the rebuild left {top!r} for the tail:\n{driver.screen()}"
            assert driver.top().strip() == top, f"the rebuild moved the view off {top!r}:\n{driver.screen()}"
            # The first frame after the rebuild draws the restored line, not line 1.
            status = transcript.position_indicator()
            assert status in "\n".join(driver.all_rows()), f"the status row does not show {status}"
        else:
            newest = 5 if case == "turns-after-scroll" else 3
            assert transcript.follow_tail and f"zzanswer-{newest} line 24" in driver.screen(), (
                f"the rebuild left the tail: indicator={transcript.position_indicator()}\n{driver.screen()}"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "//"], ids=["prompt", "escaped-slash"])
async def test_a_prompt_sent_while_scrolled_up_brings_the_view_to_its_reply(
    tmp_path: Path, prefix: str
) -> None:
    home = await asyncio.to_thread(_small_root_home, tmp_path / "home")
    long = ScriptedTurn(content=[TextContent("\n\n".join(f"zzanswer-1 line {i}" for i in range(25)))])
    backend = FakeBackend([long, ScriptedTurn(content=[TextContent("zzanswer-2 line 24")])])
    async with running_tui(home, backend, painted=False) as driver:
        transcript = driver.app._transcript
        await driver.settle("idle before the first prompt")
        await driver.send("zzprompt-1" + ENTER)
        await driver.until(lambda: "zzanswer-1 line 24" in driver.screen(), what="answer 1", seconds=30)
        await driver.settle("idle after answer 1")
        for _press in range(3):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
        assert not transcript.follow_tail, "PageUp never left the tail"
        await driver.send(f"{prefix}zzprompt-2" + ENTER)
        await driver.until(lambda: len(backend.calls) >= 2 and driver.app._loop_state == "idle", what="turn 2", seconds=30)
        await driver.settle("idle after answer 2")
        assert transcript.follow_tail and "zzanswer-2 line 24" in driver.screen(), (
            f"the sent prompt left the view scrolled up: {transcript.position_indicator()}\n{driver.screen()}"
        )
        assert "zzprompt-2" in driver.screen(), f"the sent prompt is off-screen:\n{driver.screen()}"


@pytest.mark.asyncio
async def test_an_approval_that_arrives_while_scrolled_up_brings_the_view_to_its_card(
    tmp_path: Path,
) -> None:
    home = await asyncio.to_thread(_small_root_home, tmp_path / "home")
    long = ScriptedTurn(content=[TextContent("\n\n".join(f"zzanswer-1 line {i}" for i in range(25)))])
    call = ToolCall("zz440", "bash", {"command": "echo zz-approve-me"})
    backend = FakeBackend([long, ScriptedTurn(tool_calls=[call])])
    async with running_tui(home, backend, painted=False, ask_approval=True) as driver:
        app = driver.app
        transcript = app._transcript
        await driver.settle("idle before the first prompt")
        await driver.send("zzprompt-1" + ENTER)
        await driver.until(lambda: "zzanswer-1 line 24" in driver.screen(), what="answer 1", seconds=30)
        await driver.settle("idle after answer 1")
        for _press in range(3):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
        assert not transcript.follow_tail, "PageUp never left the tail"
        # A wake turn, not a typed prompt, asks for the approval: nothing else moves the view.
        seed_completion(app.loop.store, "zzchild", child_session_path=str(home.home / "zzchild"),
                        description="zzchild", status="completed", text="zz done")
        app.loop.notify_background_persisted()
        await driver.until(lambda: app.pending_approvals, what="the bash approval", seconds=30)
        await driver.settle("idle with the approval pending")
        assert transcript.follow_tail and "zz-approve-me" in driver.screen(), (
            f"the approval card stayed below a scrolled-up view: {transcript.position_indicator()}\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_an_answer_stored_while_a_rebuild_reads_comes_in_at_the_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The answer ends printed but unstored, the rebuild reads before it is stored,
    # and the turn ends while that read is in flight: the newer edge must load it.
    home = await asyncio.to_thread(_small_root_home, tmp_path / "home")
    backend = FakeBackend([ScriptedTurn(content=[TextContent("zzanswer-1 line 24")])])
    write_released = asyncio.Event()
    append = ConversationStore.append_message_with_approval_requests_async

    async def held_append(store: ConversationStore, message: Message, *args: object) -> object:
        if message.role is MessageRole.ASSISTANT:
            await await_or_fail(write_released.wait(), what="the answer write released")
        return await append(store, message, *args)

    # test-contract: seam holds the answer write before it reaches the store
    monkeypatch.setattr(ConversationStore, "append_message_with_approval_requests_async", held_append)
    read_done, read_released = asyncio.Event(), asyncio.Event()
    page = RootTUIHistorySource.page
    gate_reads = False

    async def gated_page(source: RootTUIHistorySource, *args: object, **kwargs: object) -> TUIHistoryPage:
        result = await page(source, *args, **kwargs)
        if gate_reads:
            read_done.set()
            await await_or_fail(read_released.wait(), what="the gated rebuild read")
        return result

    # test-contract: seam holds the rebuild read after its snapshot, before its page lands
    monkeypatch.setattr(RootTUIHistorySource, "page", gated_page)
    try:
        async with running_tui(home, backend, painted=False) as driver:
            app = driver.app
            await driver.settle("idle before the prompt")
            await driver.send("zzprompt-1" + ENTER)
            await driver.until(
                lambda: "zzanswer-1 line 24" in driver.screen()
                and app._pending_answer.active
                and not app._pending_answer.printing,
                what="the answer printed and ended, not stored",
            )
            gate_reads = True
            app._rebuild_transcript()
            await await_or_fail(read_done.wait(), what="the rebuild read before the store write")
            write_released.set()
            await driver.until(lambda: not app._pending_answer.active, what="the turn end")
            gate_reads = False
            read_released.set()
            await driver.settle("idle after the rebuild")
            assert "ui_error" not in driver.screen(), (
                f"the newer edge failed with no stored page resident:\n{driver.screen()}"
            )
            assert not app._root_pager.can_load_newer, "the unread count outlived the read of its row"
            assert app._transcript.follow_tail and "zzanswer-1 line 24" in driver.screen(), (
                f"the stored answer never came in at the tail:\n{driver.screen()}"
            )
    finally:
        write_released.set()
        read_released.set()


@pytest.mark.asyncio
async def test_a_checkpoint_result_shows_once_after_a_reload(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.send("/checkpoint zzck" + ENTER)
        await driver.until(lambda: "checkpoint 'zzck'" in driver.screen(), what="the checkpoint")
        await driver.settle("idle after /checkpoint")
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        # The result echoes the stored checkpoint row; the reload shows that row only.
        shown = [line for line in _lines(driver) if "checkpoint 'zzck'" in line]
        assert len(shown) == 1, f"the checkpoint shows {shown} after the reload:\n{driver.screen()}"


@pytest.mark.asyncio
@pytest.mark.platform
async def test_serve_operation_is_private_through_tui_checkpoint_replay(tmp_path: Path) -> None:
    from tests.test_server_new_session_operation import FEATURE, _serve
    from zeta.core.session_operation import OPERATION_FILE

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    operation = "private-operation-key-for-checkpoint"
    transient = "private-host-command-value"
    async with _serve(home, features=(FEATURE, "session_host_commands")) as (_, call, _):
        result = (await call("new_session", {
            "operation_id": operation,
            "host_commands": [{"name": "probe", "executable": "/usr/bin/true", "summary": "probe",
                               "environment": {"TRANSIENT_VALUE": transient}}],
        }))["result"]
    sid = result["session"]["session_id"]
    root = RootHome(home, home / "sessions", sid)
    session = root.root / sid
    record = json.loads((session / OPERATION_FILE).read_bytes())
    private = (operation, transient, record["operation_digest"], record["request_identity_digest"], OPERATION_FILE)
    checkpoint = "checkpoint 'public-checkpoint'"
    async with running_tui(root, painted=False) as driver:
        await driver.until(lambda: not driver.app._startup_replay_active, what="startup replay")
        await driver.send("/checkpoint public-checkpoint" + ENTER)
        await driver.until(lambda: checkpoint in driver.screen(), what="checkpoint drawn")
        assert not any(value in "\n".join(driver.all_rows()) for value in private)

    async with running_tui(root, painted=False) as driver:
        await driver.until(lambda: checkpoint in driver.screen(), what="persisted checkpoint replay")
        assert sum(checkpoint in row for row in driver.rows()) == 1
        assert not any(value in "\n".join(driver.all_rows()) for value in private)
    journal = (session / "conversation.jsonl").read_text()
    assert "public-checkpoint" in journal
    assert not any(value in journal for value in private)


@pytest.mark.asyncio
async def test_revealing_a_notice_reveals_the_stored_row_it_follows() -> None:
    source = _RowPages()
    pager = PagedTranscriptHistory(source)
    pager.adopt(source.row(10))
    notice = pager.append_notice("n5", after="e5", position=6)
    await pager.reveal(notice)
    resident = _resident(pager)
    assert resident[resident.index("e5") + 1] == notice, resident


def test_kept_notices_hold_the_newest_128_rows_and_1_mib() -> None:
    pager = PagedTranscriptHistory(_RowPages())
    for row in range(200):
        pager.append_notice(f"n{row}", after="e1", position=1)
    assert [unit.value for _after, unit, _size in pager._notices] == [
        f"n{row}" for row in range(72, 200)
    ]
    assert pager._notice_bytes == sum(size for *_, size in pager._notices)
    big = "x" * (400 * 1024)
    for _row in range(3):
        pager.append_notice(big, after="e1", position=1)
    assert [unit.value for _after, unit, _size in pager._notices] == [big, big]
    assert pager._notice_bytes == 2 * len(big)


@pytest.mark.asyncio
async def test_a_newer_load_keeps_the_view_on_the_same_row_of_a_multi_row_entry(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        store = app.loop.store
        pager = app._agent_navigation.transcript_control.history_pager
        segment = pager.max_segment_rows
        # Five printed segments; the fourth ends with 60 printed rows of one entry.
        _store_and_print(app, range(4 * segment - 60))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("entry head")]))
        for row in range(60):
            app._print(Text(f"entry row {row}"))
        _store_and_print(app, range(4 * segment, 5 * segment))
        await driver.until(
            lambda: f"livemark {5 * segment - 1}" in driver.screen(), what="the live tail"
        )
        await driver.settle("idle at the live tail")
        app._render_active_resident_history()
        await driver.settle("idle after the repaint")

        def place() -> tuple[int, int]:
            top = driver.top().strip()
            kind, _, number = top.rpartition(" ")
            assert kind in {"livemark", "entry row"}, f"unexpected top row {top!r}"
            return (int(number), 0) if kind == "livemark" else (4 * segment - 60, int(number) + 1)

        # PageUp to the widget top: the older load evicts the newest segment,
        # so the window ends before the tail with the entry's rows still resident.
        for _press in range(200):
            await driver.send(PAGE_UP)
            await driver.settle("idle after PageUp")
            if pager.can_load_newer:
                break
        else:
            raise AssertionError(f"PageUp never loaded older rows:\n{driver.screen()}")
        # PageDown to the window's end and past it: the newer load repaints with
        # the entry's rows on top, and the press moves on from the same row.
        before = place()
        for _press in range(200):
            await driver.send(PAGE_DOWN)
            await driver.settle("idle after PageDown")
            after = place()
            assert after >= before, (
                f"PageDown moved the view up from {before} to {after}:\n{driver.screen()}"
            )
            before = after
            if not pager.can_load_newer:
                break
        else:
            raise AssertionError(f"PageDown never reached the tail:\n{driver.screen()}")


@pytest.mark.asyncio
async def test_a_fork_drops_live_rows_that_page_from_the_old_branch(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        store = app.loop.store
        for row in range(300):
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"livemark {row}")]))
            app._print(Text(f"livemark {row}"))
        await driver.settle("idle at the live tail")
        forked = app.slash_fork("1")
        if not isinstance(forked, str):
            forked = await await_or_fail(forked, what="the fork")
        assert forked.startswith("forked"), forked
        await driver.settle("idle after the fork")
        pager = app._agent_navigation.transcript_control.history_pager
        # Live positions count rows of the old branch; one left would page older from there.
        stale = [
            d.key
            for d in pager.descriptors
            if d.key.startswith("live:")
            and d.page.older is not None
            and int(d.page.older.value) > store.active_branch_length()
        ]
        assert not stale, f"live segments still page from the old branch: {stale}"


@pytest.mark.asyncio
async def test_an_earlier_reveal_that_finishes_last_is_dropped() -> None:
    source = _RowPages()
    pager = PagedTranscriptHistory(source)
    source.gates["e3"] = asyncio.Event()
    first = asyncio.create_task(pager.reveal("e3"))
    try:
        await await_or_fail(
            asyncio.ensure_future(source.waiting.setdefault("e3", asyncio.Event()).wait()),
            what="the first reveal started",
        )
        await pager.reveal("e15")
        source.gates["e3"].set()
        await await_or_fail(first, what="the first reveal")
        assert _resident(pager)[0] == "e15", (
            f"the older reveal replaced the newer one: {_resident(pager)}"
        )
    finally:
        first.cancel()


async def _close_finder_with_escape(driver: Driver) -> None:
    # vi insert mode: the first Esc leaves insert mode, the second closes.
    await driver.send(ESCAPE)
    await driver.until(
        lambda: driver.session.app.vi_state.input_mode is InputMode.NAVIGATION,
        what="the first Esc did not leave insert mode",
    )
    await driver.send(ESCAPE)
    await driver.until(lambda: not driver.finder_drawn(), what="Esc did not close the finder")


@pytest.mark.asyncio
async def test_finder_escape_before_the_old_match_lands_keeps_the_view(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.settle("settled tail before the finder")
        tail = driver.rows()
        source = driver.app._agent_navigation.transcript_control.history_pager.source
        real_reveal, entered, gate = source.reveal, asyncio.Event(), asyncio.Event()

        async def gated_reveal(entry_id: str) -> TUIHistoryPage:
            entered.set()
            await asyncio.wait_for(gate.wait(), 10)
            return await real_reveal(entry_id)

        source.reveal = gated_reveal
        try:
            await driver.send(CTRL_F)
            await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
            await driver.send(OLD_WORDS[3])
            await await_or_fail(
                asyncio.ensure_future(entered.wait()), what="the old match started to load"
            )
            await _close_finder_with_escape(driver)
        finally:
            gate.set()
        await driver.settle("settled screen after the old match loaded")
        assert driver.rows() == tail, (
            f"the cancelled match moved the view; screen:\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_clearing_the_query_before_the_old_match_lands_keeps_the_view(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.settle("settled tail before the finder")
        pager = driver.app._agent_navigation.transcript_control.history_pager
        tail_pages = _resident(pager)
        source = pager.source
        real_search, entered, gate = source.search, asyncio.Event(), asyncio.Event()

        async def gated_search(query: str, **kwargs: object) -> object:
            entered.set()
            await asyncio.wait_for(gate.wait(), 10)
            return await real_search(query, **kwargs)

        source.search = gated_search
        try:
            await driver.send(CTRL_F)
            await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
            await driver.send(OLD_WORDS[3])
            await await_or_fail(
                asyncio.ensure_future(entered.wait()), what="the old-history search started"
            )
            await driver.send(BACKSPACE * len(OLD_WORDS[3]))
            await driver.until(
                lambda: not driver.session.app.invalidated, what="the cleared query was drawn"
            )
        finally:
            gate.set()
        await driver.settle("settled screen after the old search ended")
        assert _resident(pager) == tail_pages, (
            "the search of a cleared query replaced the resident pages"
        )
        assert _prompt(3) not in driver.screen(), (
            f"the search of a cleared query drew its old match:\n{driver.screen()}"
        )


@pytest.mark.asyncio
async def test_finder_shows_searching_until_old_history_answers(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        source = app._agent_navigation.transcript_control.history_pager.source
        real_search, entered, gate = source.search, asyncio.Event(), asyncio.Event()

        async def gated_search(query: str, **kwargs: object) -> object:
            entered.set()
            await asyncio.wait_for(gate.wait(), 10)
            return await real_search(query, **kwargs)

        source.search = gated_search
        try:
            await driver.send(CTRL_F)
            await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
            await driver.send(OLD_WORDS[3])
            await await_or_fail(
                asyncio.ensure_future(entered.wait()), what="the old-history search started"
            )
            await driver.until(
                lambda: app._finder_prepare_task is None
                and app._finder_rank_task is None
                and not driver.session.app.invalidated,
                what="resident rows ranked",
            )
            drawn = "\n".join(driver.all_rows())
            assert "searching…" in drawn and "no matches" not in drawn, (
                f"the finder did not show that old history is still searched:\n{drawn}"
            )
            await driver.send(ENTER)
            await driver.until(
                lambda: not driver.session.app.invalidated, what="Enter was drawn"
            )
            assert driver.finder_drawn(), "Enter accepted before the old-history answer"
        finally:
            gate.set()
        await driver.until(
            lambda: not driver.finder_drawn() and _prompt(3) in driver.screen(),
            what="Enter did not open the old match once it was found",
        )


@pytest.mark.asyncio
async def test_finder_shows_no_matches_once_old_history_finds_nothing(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        await driver.send("zzqqxx")
        await driver.until(
            lambda: driver.app._agent_navigation.transcript_control.search_task is not None
            and driver.app._agent_navigation.transcript_control.search_task.done(),
            what="durable search for a query with no hit",
        )
        await driver.settle("screen after the empty search")
        drawn = "\n".join(driver.all_rows())
        assert "no matches" in drawn and "searching…" not in drawn, (
            f"the finder still shows searching after the search ended:\n{drawn}"
        )


@pytest.mark.asyncio
async def test_finder_escape_returns_the_composer_to_insert_mode(
    root_home: RootHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    startup = _hold_startup(monkeypatch)
    startup.set()
    async with running_tui(root_home) as driver:
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        await driver.send(OLD_WORDS[40])
        await driver.settle("the finder settles")
        await _close_finder_with_escape(driver)
        await driver.settle("finder closed")
        # In vi normal mode "x" deletes and "a" appends, so this draws differently.
        await driver.send("xabc")
        await driver.settle("typed text drawn")
        composer = [row for row in driver.all_rows() if row.strip()][-6:]
        assert any("› xabc" in row for row in composer), (
            "typed text after finder Esc did not reach the composer as typed:\n"
            + "\n".join(composer)
        )


@pytest.mark.asyncio
async def test_page_up_while_a_reveal_loads_newer_pages_keeps_paging(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        app = driver.app
        await _ctrl_up_past(driver, TURNS - 30)
        await driver.settle("settled old history")
        source = app._agent_navigation.transcript_control.history_pager.source
        real_page, entered, gate = source.page, asyncio.Event(), asyncio.Event()

        async def gated_page(cursor=None, *, direction="older"):
            if direction == "newer":
                entered.set()
                await asyncio.wait_for(gate.wait(), 10)
            return await real_page(cursor, direction=direction)

        source.page = gated_page
        try:
            # ctrl+down past the resident pages reveals the next prompt from the
            # store, then reads newer pages after it.
            for _press in range(TURNS):
                rows = driver.rows()
                await driver.send(CTRL_DOWN)
                await driver.until(
                    lambda rows=rows: entered.is_set()
                    or (driver.rows() != rows and driver.idle()),
                    what="ctrl+down neither moved nor read a newer page",
                )
                if entered.is_set():
                    break
            assert entered.is_set(), "ctrl+down never revealed a prompt from the store"
            held = app._agent_navigation.transcript_control.history_pager.scalar_tokens[1]
            for press in range(400):
                await driver.send(PAGE_UP)
                await driver.until(
                    lambda: not driver.session.app.invalidated
                    and not any(key[2] == "older" for key in app._agent_navigation.transcript_control.history_pager._loads),
                    what=f"PageUp {press + 1} during the held reveal",
                )
                if app._agent_navigation.transcript_control.history_pager.scalar_tokens[1] != held:
                    break
            assert app._agent_navigation.transcript_control.history_pager.scalar_tokens[1] != held, (
                "PageUp never evicted the page the held newer read extends"
            )
        finally:
            gate.set()
        await driver.settle("settled after the held newer read")
        _assert_pages_adjacent(driver, "after a newer read whose edge moved")
        await _page_down_to_tail(driver)


@pytest.mark.asyncio
async def test_a_burst_of_ctrl_down_moves_one_prompt_per_press(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        await _ctrl_up_past(driver, TURNS - 40)
        await driver.settle("settled old prompt")
        start = int(driver.top()[7:11])
        # Six presses in one write, before any reveal finishes.
        await driver.send(CTRL_DOWN * 6)
        await driver.settle("settled after the burst")
        await driver.until(
            lambda: _prompt(start + 6) in driver.top(),
            what=f"six ctrl+down from {_prompt(start)} did not put {_prompt(start + 6)} on top",
        )


@pytest.mark.asyncio
async def test_ctrl_f_after_an_accepted_match_opens_a_new_search(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        await driver.send(OLD_WORDS[40])
        await driver.settle("the finder settles on the first query")
        await driver.send(ENTER)
        await driver.until(
            lambda: not driver.finder_drawn() and _prompt(40) in driver.screen(),
            what="Enter on the first query did not show its match",
        )
        await driver.settle("accept settles")
        # The match highlight is still on; ctrl+f starts a new search anyway.
        await driver.send(CTRL_F)
        await driver.until(
            driver.finder_drawn, what="ctrl+f during the accepted search drew no finder"
        )
        await driver.send(OLD_WORDS[3])
        await driver.settle("the finder settles on the second query")
        await driver.send(ENTER)
        await driver.until(
            lambda: not driver.finder_drawn() and _prompt(3) in driver.screen(),
            what="Enter on the second query did not show its match",
        )
        composer = [row for row in driver.all_rows() if row.lstrip().startswith("›")]
        assert composer and not any(OLD_WORDS[3] in row for row in composer), (
            f"the second query went into the composer: {composer}"
        )


def _add_running_children(home: RootHome, count: int) -> None:
    """Give the root session ``count`` running children with its own history."""

    log = (home.root / home.session_id / "conversation.jsonl").read_text().splitlines()
    for number in range(1, count + 1):
        child = home.root / home.session_id / "agents" / str(number)
        child.mkdir(parents=True)
        header = json.loads(log[0])
        header["data"]["session_id"] = str(number)
        (child / "conversation.jsonl").write_text(
            "\n".join([json.dumps(header), *log[1:]]) + "\n"
        )
        (child / "agent_lifecycle.json").write_text(
            json.dumps(
                {"agent_type": "worker", "description": "child", "depth": 1, "state": "running"}
            )
        )


async def _enter_the_child(driver: Driver) -> None:
    navigation = driver.app._agent_navigation
    await driver.until(lambda: bool(navigation.entries), what="no child in the agent list")
    # Down's binding also needs startup replay to be over; the last answer can be
    # drawn before it is.
    await driver.until(
        lambda: driver.app.interaction_ready() and driver.app.composer_can_focus_agent_list(),
        what="agent list not reachable",
    )
    await driver.send("\x1b[B")
    await driver.until(navigation.list_focused, what="Down did not focus the agent list")
    while navigation.entries[navigation.selected_index].path.name != "1":
        before = navigation.selected_index
        await driver.send("\x1b[B")
        await driver.until(
            lambda before=before: navigation.selected_index != before, what="no next row"
        )
    await driver.send(ENTER)
    await driver.until(
        lambda: navigation.child_view_active and _answer(TURNS - 1) in driver.screen(),
        what="the child view did not show its newest answer",
        seconds=90,
    )
    await navigation.wait_for_publication()


@pytest.mark.asyncio
@pytest.mark.parametrize("view", ["root", "child"])
@pytest.mark.parametrize("last_key", ["a", BACKSPACE], ids=["miss", "cleared"])
async def test_finder_typed_one_key_per_frame_searches_the_view_it_opened_on(
    root_home: RootHome, last_key: str, view: str
) -> None:
    # "q" alone matches only turn 3's quokka, far behind the tail, so its search
    # replaces the pages. The next key must not leave the finder ranking those
    # pages: "qa" fuzzy-matches quokka but no text holds "qa", and a burst of the
    # same keys finds nothing.
    if view == "child":
        _add_running_children(root_home, 1)
    async with running_tui(root_home) as driver:
        if view == "child":
            await _enter_the_child(driver)
        await driver.settle("settled tail before the finder")
        pager = driver.app._agent_navigation.transcript_control.history_pager
        tail_pages, tail = _resident(pager), driver.rows()
        await driver.send(CTRL_F)
        await driver.until(driver.finder_drawn, what="ctrl+f did not draw the finder")
        await driver.send("q")
        await driver.until(
            lambda: _prompt(3) in driver.screen() and driver.idle(),
            what="the search for 'q' did not reveal turn 3",
        )
        await driver.settle("settled on 'q'")
        await driver.send(last_key)
        await driver.settle(f"settled after {last_key!r}")
        await driver.send(ENTER)
        await driver.settle("settled after Enter")
        if last_key == "a":
            assert driver.finder_drawn(), (
                "Enter on 'qa' accepted a row that only the search for 'q' brought in;"
                f" screen:\n{driver.screen()}"
            )
            await _close_finder_with_escape(driver)
            await driver.settle("settled after Esc")
            assert driver.rows() == tail, f"Esc did not restore the tail:\n{driver.screen()}"
        else:
            # An empty query lists the newest rows of the view the finder opened on.
            assert not driver.finder_drawn() and _answer(TURNS - 1) in driver.screen(), (
                "Enter on the cleared query jumped into pages the search for 'q'"
                f" revealed; screen:\n{driver.screen()}"
            )
        assert _resident(pager) == tail_pages, "the pages 'q' revealed are still resident"


@pytest.mark.asyncio
async def test_a_write_to_the_root_home_is_gone_for_the_next_case(tmp_path: Path) -> None:
    # Its own instance: this test resets twice, and the module's home stays untouched.
    shared = SharedRootHome(tmp_path / "home")
    home = await shared.clean()
    draft = home.root / home.session_id / "draft"
    draft.write_text("typed by an earlier case")
    _add_running_children(home, 1)
    home = await shared.clean()
    assert not draft.exists() and not (home.root / home.session_id / "agents").exists(), (
        "the next case saw the earlier case's draft or child"
    )


class _AnswerResumedAfterHold(FakeBackend):
    """Streams part of an answer, waits for ``release``, then streams the rest."""

    def __init__(self) -> None:
        super().__init__([])
        self.release = asyncio.Event()

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent("answer zz-head"))
        await await_or_fail(self.release.wait(), what="the test released the answer")
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent(" zz-tail"))
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(role=MessageRole.ASSISTANT, content=[TextContent("answer zz-head zz-tail")]),
        )


@pytest.mark.asyncio
async def test_a_reset_mid_stream_keeps_the_answer_above_a_later_notice(root_home: RootHome) -> None:
    # A theme change reloads the pages while the answer streams: the streamed part
    # stays in place, keeps streaming, and a notice printed under it stays under it.
    backend = _AnswerResumedAfterHold()
    async with running_tui(root_home, backend) as driver:
        app = driver.app
        try:
            await driver.send("prompt zz-reset" + ENTER)
            await driver.until(lambda: "answer zz-head" in driver.screen(), what="the streamed answer")
            app._print_system("notice zz-reset")

            def order() -> list[str]:
                marks = ("prompt zz-reset", "answer zz-head", "zz-tail", "notice zz-reset")
                return [mark for line in _lines(driver) for mark in marks if mark in line]

            app._rebuild_transcript()
            await driver.settle("idle after the reset")
            assert order() == ["prompt zz-reset", "answer zz-head", "notice zz-reset"], (
                f"the reset moved the streamed answer:\n{driver.screen()}"
            )
        finally:
            backend.release.set()
        await driver.until(lambda: app._loop_state == "idle", what="the end of the turn")
        await driver.settle("idle after the turn")
        assert order() == ["prompt zz-reset", "answer zz-head", "zz-tail", "notice zz-reset"], (
            f"the answer moved below the notice:\n{driver.screen()}"
        )
        app._rebuild_transcript()
        await driver.settle("idle after the reload")
        assert order() == ["prompt zz-reset", "answer zz-head", "zz-tail", "notice zz-reset"], driver.screen()


@pytest.mark.asyncio
async def test_an_approval_row_cut_inside_a_color_code_shows_no_partial_code(
    root_home: RootHome,
) -> None:
    # The row keeps 60 characters of the command: the cut lands inside "\x1b[31m".
    call = ToolCall("zz457", "bash", {"command": "x" * 54 + "\x1b[31mzzred tail"})
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[call]),
        ScriptedTurn(content=[TextContent("answer zz-457")]),
    ])
    async with running_tui(root_home, backend, ask_approval=True) as driver:
        app = driver.app
        await driver.until(lambda: not app._startup_replay_active, what="startup did not finish")
        await driver.send("prompt zz-457" + ENTER)
        await driver.until(lambda: app.pending_approvals, what="the bash approval")
        await driver.send(f"/approve {call.id}" + ENTER)
        await driver.until(lambda: "answer zz-457" in driver.screen(), what="the tool answer")
        await driver.settle("idle after the turn")
        row = next(line for line in _lines(driver) if "approval · approved bash" in line)
        # The cut drops the split code whole: no "\x1b[" eats the "..." that ends the row.
        assert row.endswith(" · " + "x" * 54 + "..."), f"the cut code garbled the row: {row!r}"


@pytest.mark.asyncio
async def test_home_with_empty_composer_reveals_first_entry(root_home: RootHome) -> None:
    async with running_tui(root_home) as driver:
        await driver.until(driver.idle, what="settled tail before Home")
        assert _answer(TURNS - 1) in driver.screen()
        assert driver.app._root_pager.can_load_older

        await driver.send(HOME)
        await driver.until(
            lambda: _prompt(0) in driver.screen() and driver.idle(),
            what="Home did not reveal the first entry",
        )
        assert not driver.app._root_pager.can_load_older
        assert driver.app._transcript.at_resident_top
        driver.assert_in_order("after Home")

        await driver.send(END)
        await driver.until(
            lambda: _answer(TURNS - 1) in driver.screen() and driver.idle(),
            what="End did not return to the tail",
        )


@pytest.mark.asyncio
async def test_home_with_composer_text_moves_cursor_and_does_not_scroll(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.until(driver.idle, what="settled tail before typing")
        tail_rows = driver.rows()
        buf = driver.session.default_buffer

        await driver.send("hello")
        await driver.until(
            lambda: buf.text == "hello" and buf.cursor_position == 5 and driver.idle(),
            what="composer did not receive typed text",
        )

        # With text in the composer and cursor not at 0, Home moves the cursor and does not scroll.
        await driver.send(HOME)
        await driver.until(
            lambda: buf.cursor_position == 0 and driver.idle(),
            what="Home did not move the cursor to position 0",
        )
        assert buf.text == "hello"
        assert driver.rows() == tail_rows
        assert _answer(TURNS - 1) in driver.screen()
        assert _prompt(0) not in driver.screen()

        # Once the cursor is at position 0, Home jumps to the first entry.
        await driver.send(HOME)
        await driver.until(
            lambda: _prompt(0) in driver.screen() and driver.idle(),
            what="Home at cursor position 0 did not reveal the first entry",
        )
        assert buf.text == "hello"
        assert not driver.app._root_pager.can_load_older
        assert driver.app._transcript.at_resident_top


@pytest.mark.asyncio
async def test_ctrl_home_with_composer_text_always_reveals_first_entry(
    root_home: RootHome,
) -> None:
    async with running_tui(root_home) as driver:
        await driver.until(driver.idle, what="settled tail before Ctrl+Home")
        buf = driver.session.default_buffer

        await driver.send("hello")
        await driver.until(
            lambda: buf.text == "hello" and buf.cursor_position == 5 and driver.idle(),
            what="composer did not receive typed text",
        )

        await driver.send(CTRL_HOME)
        await driver.until(
            lambda: _prompt(0) in driver.screen() and driver.idle(),
            what="Ctrl+Home did not reveal the first entry",
        )
        assert buf.text == "hello"
        assert buf.cursor_position == 5
        assert not driver.app._root_pager.can_load_older
        assert driver.app._transcript.at_resident_top
