"""Keyboard-first setup. Only presentation and key dispatch run on the UI loop."""

from __future__ import annotations

import asyncio
import base64
import threading
import webbrowser
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, replace
from typing import Any

import httpx
from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import (
    BufferControl,
    ConditionalContainer,
    FormattedTextControl,
    HSplit,
    Layout,
    Window,
)

from ..._unix_permissions import UnsafeDirectory
from ...accounts.inspection import inspect
from ...accounts.login import login_failure_message, named_login
from ...accounts.selection import select_account, select_provider
from ...accounts.store import AccountId, AccountStore
from ...config import home_settings
from ...core.login_flow import run_login
from ...core.project_context import discover_project
from ...first_run import LaunchInput, NeedsSetup, Ready, RecoveryStep, check
from ...first_run.presentation import message, text_lines
from ...models.catalog import default_model
from ...providers.login import build_login_provider, pkce_values
from ...providers.ollama import ollama_endpoint
from ...web_service import hint as web_hint

_NAMES = {"claude": "Claude", "codex": "Codex", "ollama": "Ollama"}
_ACCOUNT_REASONS = {"provider_missing", "login_required", "account_default_missing", "account_unavailable"}


class SetupCancelled(Exception):
    """Leave setup without starting a session."""


class _LabelTaken(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _Choice:
    text: str
    provider: str
    account: AccountId | None = None
    available: bool = False
    add: bool = False
    relogin: bool = False


class _Work:
    """Cancellation crosses the thread seam and drains the OAuth owner before exit."""

    def __init__(self) -> None:
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._oauth: tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]] | None = None

    def stop(self) -> None:
        self.cancelled.set()
        with self._lock:
            if self._oauth is not None:
                loop, task = self._oauth
                loop.call_soon_threadsafe(task.cancel)

    def checkpoint(self) -> None:
        if self.cancelled.is_set():
            raise SetupCancelled

    def login(self, flow: Coroutine[Any, Any, Any]) -> None:
        async def run() -> None:
            with self._lock:
                task = asyncio.create_task(flow)
                if self.cancelled.is_set():
                    task.cancel()
                self._oauth = asyncio.get_running_loop(), task
            try:
                await task
            except asyncio.CancelledError:
                raise SetupCancelled from None
            finally:
                with self._lock:
                    self._oauth = None
        asyncio.run(run())


def _probe_ollama(launch: LaunchInput) -> bool:
    discovery = discover_project(launch.cwd, user_home=launch.user_home)
    loaded = home_settings.load_launch_settings(launch.home, (discovery.primary_root or discovery.cwd) / ".zeta")
    url = ollama_endpoint(loaded.settings.ollama_base_url)
    expected = default_model("ollama")
    try:
        response = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=2.0)
        response.raise_for_status()
        return any(isinstance(model, dict) and (model.get("name") or model.get("model")) == expected
                   for model in response.json().get("models", []))
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return False


def guide(launch: LaunchInput, setup: NeedsSetup) -> Ready:
    """Run setup, restore the terminal, then hand a ready snapshot to bootstrap."""
    return asyncio.run(_Guide(launch, setup).run())


class _Guide:
    def __init__(self, launch: LaunchInput, setup: NeedsSetup) -> None:
        self.launch = launch
        self.setup = setup
        self.notice: str | None = None
        self.web = web_hint(launch.home)
        self.choices = self._choices()
        self.index = 0
        self.offset = 0
        self.page = "pick"
        self.status = ""
        self.url = ""
        self.pending: _Choice | None = None
        self.retry: Callable[[], None] | None = None
        self.task: asyncio.Task[None] | None = None
        self.work: _Work | None = None
        self.buffer = Buffer()
        label = BufferControl(buffer=self.buffer)
        display = FormattedTextControl(self._content, focusable=True, show_cursor=False)
        self.label = label
        self.display = display
        body = Window(display, wrap_lines=True, always_hide_cursor=True)
        self.app: Application[Ready | None] = Application(
            layout=Layout(HSplit([
                Window(FormattedTextControl(self._heading), height=2),
                body,
                ConditionalContainer(Window(label, height=1, get_line_prefix=lambda *_: "label: "),
                                     Condition(lambda: self.page == "label" and not self._tiny())),
                Window(FormattedTextControl(self._help), height=2, wrap_lines=True),
            ]), focused_element=display),
            full_screen=True, key_bindings=self._bindings(),
        )

    async def run(self) -> Ready:
        try:
            result = await self.app.run_async()
        finally:
            if self.work is not None:
                self.work.stop()
            if self.task is not None:
                await self.task
        if result is None:
            raise SetupCancelled
        return result

    def _choices(self) -> list[_Choice]:
        if self.setup.reason not in _ACCOUNT_REASONS:
            return []
        rows = []
        for provider in ([self.setup.provider] if self.setup.provider else ["claude", "codex"]):
            assert provider is not None
            named = [row for row in self.setup.accounts if row.provider == provider]
            for row in named:
                account = AccountId(*row.account.split(":", 1))
                identity = row.account if account.name == row.label else f"{row.account} (label: {row.label})"
                action = "available" if row.available else "unavailable · re-login"
                rows.append(_Choice(f"{identity} — {action}", provider, account, row.available, relogin=not row.available))
            if not self.setup.accounts and not self.setup.accounts_truncated:
                rows.append(_Choice(f"{_NAMES[provider]} — log in", provider, self._default(provider)))
            rows.append(_Choice(f"{_NAMES[provider]} — add another", provider, add=True))
        if self.setup.provider is None:
            rows.append(_Choice("Ollama — use local models", "ollama"))
        return rows

    @staticmethod
    def _default(provider: str) -> AccountId:
        return AccountId("anthropic" if provider == "claude" else "codex", "default")

    def _tiny(self) -> bool:
        size = self.app.output.get_size()
        return size.columns < 30 or size.rows < 10

    def _heading(self) -> str:
        size = self.app.output.get_size()
        if self._tiny():
            return "terminal too small"
        if size.columns < 60 or size.rows < 16:
            return "zeta setup\n──────────"
        return "zeta · first-run setup\n──────────────────────"

    def _content(self) -> list[tuple[str, str]]:
        if self._tiny():
            return [("", "resize to at least 30 × 10\n")]
        lines: list[tuple[str, str]] = []
        def add(text: str, focused: bool = False) -> None:
            if focused:
                lines.append(("[SetCursorPosition]", ""))
            lines.append(("reverse" if focused and self.choices and self.page == "pick" else "", text + "\n"))
        if self.page == "pick" and self.choices:
            add(message(self.setup))
            for index, row in enumerate(self.choices):
                if row.provider != (self.choices[index - 1].provider if index else None):
                    add(_NAMES[row.provider])
                add(("> " if index == self.index else "  ") + row.text, index == self.index)
            if self.setup.accounts_truncated:
                add("more accounts not shown")
            if self.web is not None:
                add("")
                add(self.web)
        else:
            details: list[str]
            if self.page == "pick":
                details = text_lines(self.setup)
            elif self.page == "label":
                details = [f"add another {_NAMES[self.pending.provider]} account"] if self.pending else []
            elif self.page == "confirm" and self.pending is not None:
                choice = self.pending
                action = "use" if choice.available else "re-login to" if choice.relogin else "log in to"
                details = [f"{action} {choice.account}?" if choice.account else "check Ollama and use it for this launch?"]
            else:
                details = self.status.splitlines() or ["working…"]
                if self.url and self.page in ("working", "error"):
                    width = max(1, self.app.output.get_size().columns - 1)
                    details.extend(self.url[i:i + width] for i in range(0, len(self.url), width))
            for index, line in enumerate(details):
                add(line, index == min(self.offset, max(0, len(details) - 1)))
        if self.page == "label" and self.status:
            add(self.status)
        return lines

    def _help(self) -> str:
        if self._tiny():
            return "ctrl-c cancel"
        if self.page == "pick" and self.choices:
            return "↑/↓ move · enter select · esc cancel"
        if self.page == "confirm":
            return "enter confirm · esc back · ctrl-c cancel"
        if self.page == "label":
            return "enter confirm label · esc back · ctrl-c cancel"
        if self.page == "working":
            return ("ctrl-y copy URL · " if self.url else "") + "esc back · ctrl-c cancel"
        return "r retry · esc back/cancel · ctrl-c cancel" + (" · ctrl-y copy URL" if self.url else "")

    def _bindings(self) -> KeyBindings:
        keys = KeyBindings()
        @keys.add("c-c", eager=True)
        @keys.add("<sigint>", eager=True)
        def cancel(event) -> None:
            if self.work is not None:
                self.work.stop()
            event.app.exit(result=None)

        @keys.add("escape", eager=True)
        def back(event) -> None:
            if self.page == "pick":
                event.app.exit(result=None)
            elif self.work is not None:
                self.status = "stopping…"
                self.work.stop()
            else:
                self._pick()

        active = Condition(lambda: not self._tiny())
        @keys.add("up", filter=active & Condition(lambda: self.page != "label"))
        @keys.add("down", filter=active & Condition(lambda: self.page != "label"))
        def move(event) -> None:
            step = 1 if event.key_sequence[-1].key == "down" else -1
            if self.page == "pick" and self.choices:
                self.index = max(0, min(self.index + step, len(self.choices) - 1))
            else:
                self.offset = max(0, min(self.offset + step, self._detail_count() - 1))

        @keys.add("c-y", filter=active & Condition(lambda: bool(self.url)))
        def copy(event) -> None:
            # OSC 52 copies the complete URL (including wrapped lines) on supporting terminals.
            encoded = base64.b64encode(self.url.encode()).decode("ascii")
            event.app.output.write_raw(f"\x1b]52;c;{encoded}\x07")
            event.app.output.flush()

        @keys.add("r", filter=active & Condition(lambda: self.page in ("pick", "error") and not (self.page == "pick" and self.choices)))
        def retry(event) -> None:
            if self.retry is not None:
                self.retry()
            else:
                self._start(lambda work, _: check(self.launch))

        @keys.add("enter", filter=active)
        def enter(event) -> None:
            if self.page == "pick" and self.choices:
                choice = self.pending = self.choices[self.index]
                if choice.add:
                    self._start(lambda work, _: self._prefill(choice.provider))
                else:
                    self.page = "confirm"
            elif self.page == "label" and self.pending is not None:
                try:
                    account = AccountId(self._default(self.pending.provider).provider, self.buffer.text.strip())
                except ValueError:
                    self.status = "enter a valid, unused account label"
                else:
                    self.pending = replace(self.pending, account=account)
                    self._confirm()
            elif self.page == "confirm":
                self._confirm()
        return keys

    def _detail_count(self) -> int:
        if self.page == "pick":
            return len(text_lines(self.setup))
        width = max(1, self.app.output.get_size().columns - 1)
        return max(1, len(self.status.splitlines())) + (len(self.url) + width - 1) // width

    def _prefill(self, provider: str) -> str:
        assert provider in ("claude", "codex")
        state, = inspect(self.launch.account_home, provider).providers
        return "" if state.has_accounts else "default"

    def _pick(self) -> None:
        self.page, self.url, self.status, self.offset = "pick", "", "", 0
        self.retry = None
        self.app.layout.focus(self.display)

    def _confirm(self) -> None:
        choice = self.pending
        assert choice is not None
        self.retry = self._confirm
        self._start(lambda work, announce: self._perform(choice, work, announce))

    def _perform(self, choice: _Choice, work: _Work, announce: Callable[[str], None]) -> Ready | NeedsSetup:
        launch = self.launch
        # Re-read homes/settings/registry immediately before intentional setup writes.
        prior = check(launch)
        if isinstance(prior, NeedsSetup) and prior.reason not in _ACCOUNT_REASONS:
            return prior
        work.checkpoint()
        if choice.account is None:
            if not _probe_ollama(launch):
                return NeedsSetup("local_provider_unavailable", "ollama", recoveries=(
                    (RecoveryStep("ollama serve"),), (RecoveryStep("ollama pull qwen3:4b"),),
                ))
            selection = select_provider(launch.home, "ollama", checkpoint=work.checkpoint)
        else:
            store = AccountStore(launch.account_home)
            if not choice.available:
                if choice.add and store.registered_reference(choice.account) is not None:
                    raise _LabelTaken
                with named_login(store, choice.account, replace_existing=choice.relogin) as account:
                    work.checkpoint()
                    work.login(run_login(build_login_provider(account.provider, store.home, account.name),
                                         pkce_values, on_authorization_url=announce))
            work.checkpoint()
            selection = select_account(store, launch.home, choice.account, checkpoint=work.checkpoint)
        work.checkpoint()
        self.notice = selection.notice
        self.launch = replace(launch, cli_provider=selection.provider)
        return check(self.launch)

    def _start(self, operation) -> None:
        if self.work is not None:
            return
        work = self.work = _Work()
        self.page, self.status, self.url, self.offset = "working", "working…", "", 0
        self.app.layout.focus(self.display)
        loop = asyncio.get_running_loop()

        def update(url: str, browser_failed: bool = False) -> None:
            if self.work is not work or work.cancelled.is_set():
                return
            self.url = url
            self.status = ("browser did not open; copy this URL and open it manually"
                           if browser_failed else "complete login in your browser, or copy this URL")
            self.app.invalidate()

        def announce(url: str) -> None:
            loop.call_soon_threadsafe(update, url)
            def open_browser() -> None:
                try:
                    opened = not work.cancelled.is_set() and webbrowser.open(url)
                except Exception:  # noqa: BLE001 - a browser failure must not stop OAuth
                    opened = False
                if not opened and not work.cancelled.is_set() and not loop.is_closed():
                    loop.call_soon_threadsafe(update, url, True)
            threading.Thread(target=open_browser, daemon=True, name="zeta-first-run-browser").start()

        async def finish() -> None:
            try:
                result = await asyncio.to_thread(operation, work, announce)
            except SetupCancelled:
                self._pick()
            except _LabelTaken:
                self.page, self.status = "label", "that account label already exists; choose another"
                self.app.layout.focus(self.label)
            except TimeoutError:
                self.page, self.status = "error", "login timed out; retry, go back, or cancel"
            except (home_settings.HomeSettingsError, UnsafeDirectory) as exc:
                refreshed = await asyncio.to_thread(check, self.launch)
                if isinstance(refreshed, NeedsSetup) and refreshed.reason not in _ACCOUNT_REASONS:
                    self.setup, self.choices = refreshed, []
                    self._pick()
                else:
                    self.page, self.status = "error", login_failure_message(exc)
            except Exception as exc:  # noqa: BLE001 - report a safe failure, not a provider body
                self.page, self.status = "error", login_failure_message(exc)
            else:
                if work.cancelled.is_set():
                    self._pick()
                elif isinstance(result, Ready):
                    if self.notice:
                        result = replace(result, loaded_settings=replace(
                            result.loaded_settings, notices=(*result.loaded_settings.notices, self.notice)))
                    if self.app.is_running and not self.app.is_done:
                        self.app.exit(result=result)
                elif isinstance(result, NeedsSetup):
                    if result.reason == "local_provider_unavailable":
                        self.page, self.status = "error", "\n".join(text_lines(result))
                    else:
                        self.setup = result
                        self.choices = self._choices()
                        self.index = 0
                        self._pick()
                else:
                    self.buffer.set_document(Document(result, cursor_position=len(result)))
                    self.page, self.status = "label", ""
                    self.app.layout.focus(self.label)
            finally:
                self.work = None
                self.app.invalidate()
        self.task = asyncio.create_task(finish())
