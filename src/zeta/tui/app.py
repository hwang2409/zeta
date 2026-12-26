"""Composition root for the full-screen zeta terminal UI."""
from __future__ import annotations

import asyncio
import shlex
import subprocess
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app, run_in_terminal
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import ConditionalKeyBindings
from prompt_toolkit.styles import DynamicStyle, Style
from rich.cells import cell_len
from rich.console import Console, RenderableType
from rich.padding import Padding
from rich.text import Text

from ..config.settings import (
    DEFAULT_VOICE_ENGINE,
    DEFAULT_VOICE_MODEL,
)
from ..core.approval import ApprovalPolicy
from ..core.process_env import subprocess_env
from ..core.project_context import (
    discover_project,
    project_instructions_editor_command,
)
from ..core.session import SessionMetadata, env_home
from ..core.slash import (
    SlashStatus,
    UsageTracker,
    _format_status,
    build_slash_status,
    create_slash_registry,
)
from ..protocol.types import Message, StreamEvent
from ..runtime.foreground_events import ForegroundEventPublisher
from ..runtime.loop import AgentLoop
from ..runtime.loop.persistence import DraftPersistence
from ..submission.pipeline import SubmissionPipeline
from ..telemetry import Telemetry
from ..tools._shared.user_discovery import ExternalToolDiscovery
from . import overlay, render, theme
from .agent_card import (
    AgentNavigation,
    AgentRunCommandMixin,
    agent_navigation_style_rules,
)
from .bootstrap import build_backend
from .cards.mcp_manager import MCPManager
from .cards.shared import wrap_by_cells
from .checkpoints import CheckpointTranscriptMixin, session_replay_provider
from .composer import (
    ComposerAttachmentMixin,
    ComposerCompleter,
    FullScreenPromptSession,
    SubmissionMixin,
    TurnConsumerMixin,
    UndoCandidate,
    build_key_bindings,
    parse_submission,
)
from .fork_session import ForkRuntimeMixin, OwnedApproval, own_approvals
from .hyperlinks import link_wrapped
from .layout import (
    CONTENT_MARGIN,
    content_width,
    status_toolbar,
)
from .models import MODEL_CATALOGS
from .models import load_model_catalog as _load_model_catalog
from .overlay import OverlayControl
from .paste_runtime import PasteRuntime
from .runtime.overlay_opener import OverlayOpenerMixin
from .runtime.prompt import PromptRuntimeMixin
from .runtime.stream import StreamEventMixin
from .runtime.voice import VoiceInputMixin
from .runtime_close import RuntimeCloseMixin
from .session_prompt_history import SessionPromptHistory
from .slash_handlers import SlashHandlerMixin
from .slash_handlers.accounts_picker import AccountsPicker
from .slash_handlers.command_runtime import CommandRuntimeMixin
from .slash_handlers.decisions_panel import DecisionsMixin
from .slash_handlers.fork_view import ForkViewMixin
from .slash_handlers.key_prompt import KeyPrompt
from .slash_handlers.mcp_manager import MCPManagerMixin
from .slash_handlers.model_picker import ModelPicker
from .slash_handlers.remote import RemoteViewMixin
from .slash_handlers.tasks_panel import BackgroundTasksMixin
from .theme import RICH_THEME
from .todo import TodoWidget
from .transcript import (
    TranscriptPresenter,
    TranscriptWidget,
)
from .transcript.finder_runtime import FinderRuntimeMixin
from .transcript.history_finder import HistoryFinder
from .transcript.paged_history import PagedTranscriptHistory, TUIHistoryUnit
from .transcript.pending_answer import UNSTORED_ANSWER, PendingAnswer
from .transcript.root_history_source import RootTUIHistorySource, owning_entry_id
from .user import displayed_user_text


def _wrap_status_line(line: str, width: int) -> list[overlay.FragmentLine]:
    body = overlay.value("")[0]
    if cell_len(line) <= width:
        return link_wrapped(line, [line], body)
    label, separator, value = line.partition(": ")
    prefix = f"{label}{separator}" if separator else line[: -len(line.lstrip())]
    if cell_len(prefix) >= width:
        return link_wrapped(line, wrap_by_cells(line, width), body)
    source = value if separator else line.lstrip()
    wrapped = link_wrapped(
        source, wrap_by_cells(source, width - cell_len(prefix)), body
    )
    return [
        [overlay.value(prefix if index == 0 else " " * len(prefix)), *fragments]
        for index, fragments in enumerate(wrapped)
    ]


# Bare commands that open a picker; the other panel commands only show information.
_PICKER_COMMANDS = frozenset({"/model", "/accounts", "/remote"})
_STATUS_NOTICE_SECONDS = 5.0


def _status_card_lines(
    status: SlashStatus | None, width: int | None = None, *, process: str | None = None,
) -> list[overlay.FragmentLine]:
    # None: the card is open while its status is built.
    formatted = ["loading…"] if status is None else _format_status(status).splitlines()
    if process is not None:
        formatted.insert(0, process)
    body = (
        [[overlay.value(line)] for line in formatted]
        if width is None
        else [row for line in formatted for row in _wrap_status_line(line, width)]
    )
    return [
        overlay.title("Status"),
        overlay.rule(),
        *body,
        overlay.rule(),
        overlay.hint("↑/↓ or j/k scroll · pgup/pgdn page · home/end jump · esc close"),
    ]

def _prompt_style_with_background(
    foreground: str, background: str, *, background_first: bool = False
) -> str:
    """Build a prompt-toolkit style without emitting an empty ``bg:`` token."""

    background_style = f"bg:{background}" if background else ""
    parts = (
        (background_style, foreground)
        if background_first
        else (foreground, background_style)
    )
    return " ".join(part for part in parts if part)

class TUIApp(
    SubmissionMixin,
    TurnConsumerMixin,
    CheckpointTranscriptMixin,
    ComposerAttachmentMixin,
    CommandRuntimeMixin,
    SlashHandlerMixin,
    RemoteViewMixin,
    MCPManagerMixin,
    BackgroundTasksMixin,
    DecisionsMixin,
    ForkRuntimeMixin,
    ForkViewMixin,
    RuntimeCloseMixin,
    AgentRunCommandMixin,
    FinderRuntimeMixin,
    OverlayOpenerMixin,
    StreamEventMixin,
    PromptRuntimeMixin,
    VoiceInputMixin,
):
    """Full-screen transcript, persistent composer, and follow-up queue."""

    def __init__(
        self,
        loop: AgentLoop,
        *,
        provider: str,
        model: str,
        zeta_home: str | Path | None = None,
        verbose: bool = False,
        console: Console | None = None,
        session: PromptSession[str] | None = None,
        draft_path: str | Path | None = None,
        approval_policy: ApprovalPolicy | None = None,
        cli_yolo: bool | None = None,
        enforce_approvals: bool = False,
        context_files: Sequence[str] = (),
        on_model_change: Callable[[str], Awaitable[SessionMetadata]] | None = None,
        vim_mode: bool = True,
        on_vim_mode_change: Callable[[bool], Awaitable[None]] | None = None,
        on_budget_change: Callable[[int], Awaitable[None]] | None = None,
        model_catalog_loader: Callable[[str], frozenset[str] | None] | None = None,
        startup_notices: Sequence[str] = (),
        startup_warnings: Sequence[str] = (),
        startup_alerts: Sequence[str] = (),
        external_tools: ExternalToolDiscovery | None = None,
        workspace_snapshot_cap: int | None = None,
        ephemeral_root: Path | None = None,
        session_name: str = "",
        on_name_change: Callable[[str], Awaitable[None]] | None = None,
        key_remap: Any | None = None,
        project_dir: str | Path | None = None,
        project_eligible: bool | None = None,
        on_session_close: Callable[[], Awaitable[None]] | None = None,
        foreground_event_publisher: ForegroundEventPublisher | None = None,
        observer_host: Any | None = None,
        telemetry: Telemetry | None = None,
        otel_endpoint: str | None = None,
        codex_proxy_configured: bool = False,
        voice_engine: str = DEFAULT_VOICE_ENGINE,
        voice_model: str = DEFAULT_VOICE_MODEL,
    ) -> None:
        app = weakref.proxy(self)
        self.loop = loop
        self._cli_yolo = cli_yolo
        self._enforce_approvals = enforce_approvals
        self.foreground_event_publisher = (
            foreground_event_publisher or ForegroundEventPublisher()
        )
        self.observer_host = observer_host
        self._observer_start: asyncio.Task[None] | None = None
        self.telemetry = telemetry or Telemetry.disabled()
        self._otel_endpoint = otel_endpoint
        self._codex_proxy_configured = codex_proxy_configured
        self._proxy_process_status = None
        self._status_values = None
        self._workspace_snapshot_cap = workspace_snapshot_cap
        self.loop.tool_registry.background_tasks.set_notice_sink(
            lambda message: app._handle_background_notice(message)
        )
        self._hooks = loop.hooks
        if self._hooks is not None:
            self._hooks.notice_sink = lambda message: (
                app._defer_startup_notice(message, hook=True)
                or app._print_hook_notice(message)
            )
        self.provider = provider
        self.model = model
        self.verbose = verbose
        self.console = console or Console(theme=RICH_THEME)
        self._active_task: asyncio.Task[None] | None = None
        self._paste_runtime = PasteRuntime(app)
        self._on_session_close = on_session_close
        self._init_runtime_close()
        self._init_fork_runtime()
        self._startup_replay_active = False
        self._startup_submissions: list[tuple[str, bool, bool]] = []
        self._pending_attachments: list[Path] = []
        self._pending_attachment_tokens: dict[str, Path] = {}
        self._next_image_token = 1
        self._composer_insertions: list[str] = []
        self._exit_requested = False
        self._terminal_restored = False
        self._loop_state = "idle"
        self._usage: dict[str, Any] = {}
        self._usage_tracker = UsageTracker(
            self.loop.context_assembler, provider=provider
        )
        self._assistant_chunks: list[str] = []
        self._thinking_chunks: list[str] = []
        self._thinking_duration: float | None = None
        self._thinking_started_at: float | None = None
        self._stream_kind: str | None = None
        self._stream_identity: tuple[str, object] | None = None
        self._partial = ""
        self._streaming = False
        self._spinner_active = False
        self._spinner_frame = 0
        self._spinner_reset = asyncio.Event()
        self._stream_invalidation_handle: asyncio.TimerHandle | None = None
        self._stream_invalidation_pending = False
        self._background_invalidation_handle: asyncio.TimerHandle | None = None
        self._abort_requested = False
        self._macro_receipts = deque()
        self._last_passthrough: str = ""
        self._input_loop_active = False
        self._active_turn_submission_id: int | None = None
        self._session = session
        session_dir = self.loop.store.session_dir
        self._history_source = RootTUIHistorySource(
            self.loop.store,
            replay_provider_loader=lambda: session_replay_provider(session_dir),
        )
        self._root_pager = PagedTranscriptHistory(self._history_source)
        self._root_rebuild: object | None = None
        self._user_nav_presses: deque[str] = deque()
        self._user_nav_task: asyncio.Task[None] | None = None
        # Root view from before the finder opened: (top row, None at the tail; pages).
        self._finder_return: tuple[Any, tuple[str, ...]] | None = None
        self._history_marker_tasks: set[asyncio.Task[None]] = set()
        # Background events queued behind a stored card's marker write.
        self._background_queue: deque[StreamEvent] = deque()
        self._background_drain: asyncio.Task[None] | None = None
        self._rendering_history = False
        self._live_sequence = 0
        self._live_entry_id: str | None = None
        self._live_unit_ordinal = 0
        self._printing_notice = False
        # The user's message while its prompt prints: ``_pending_answer`` owns the row.
        self._printing_prompt: Message | None = None
        prompt_history = SessionPromptHistory(self._history_source)
        storage_lease = self.loop.store._storage_lease if draft_path is None else None
        self._draft = DraftPersistence(
            draft_path or self.loop.store.session_dir / "draft",
            directory_fd=self.loop.store.directory_fd if draft_path is None else None,
            storage_lease=storage_lease,
            notice_sink=lambda message: app._handle_background_notice(message),
        )
        self._draft_session: PromptSession[str] | None = None
        self._undo_candidate: UndoCandidate | None = None
        self._approval_policy = approval_policy
        self._context_files = tuple(context_files)
        self._on_model_change = on_model_change
        self.vim_mode = vim_mode
        self._on_vim_mode_change = on_vim_mode_change
        self._on_budget_change = on_budget_change
        account_context = getattr(loop, "account_context", None)
        self._model_catalog_loader = model_catalog_loader or (lambda provider: _load_model_catalog(provider, account_context=account_context))
        self._model_catalog: frozenset[str] | None = MODEL_CATALOGS.get(provider)
        self._model_catalog_loaded = self._model_catalog is not None
        self._model_catalog_task: asyncio.Task[None] | None = None
        self._model_catalog_refresh_requested = False
        self._model_catalog_load_finished = asyncio.Event()
        if self._model_catalog_loaded:
            self._model_catalog_load_finished.set()
        self._model_picker: ModelPicker | None = None
        self._accounts_picker: AccountsPicker | None = None
        self._picker_loading: asyncio.Future[Any] | None = None
        self._picker_loading_name = ""
        self._key_prompt = KeyPrompt()
        self._account_switch_task: asyncio.Task[None] | None = None
        self._account_switch_pending = False
        self._account_switch_finished = asyncio.Event()
        self._account_switch_finished.set()
        self._zeta_home = Path(zeta_home).resolve() if zeta_home is not None else None
        self._init_voice(self._zeta_home or env_home(), voice_engine, voice_model)
        if project_dir is None:
            discovery = discover_project(self.loop.store.cwd)
            repo_root = discovery.primary_root or discovery.cwd
            project_eligible = discovery.eligible and discovery.primary_root is not None
        else:
            repo_root = Path(project_dir).resolve()
        skill_catalog = self.loop.tool_registry.skill_catalog
        self._slash_commands = create_slash_registry(
            zeta_home=self._zeta_home,
            project_dir=repo_root,
            project_eligible=project_eligible,
            skill_catalog=skill_catalog, project_registry_state=self.loop.tool_registry.project_registry_state,
            include_tui_only=True,
        )
        self.loop.add_live_config_listener(self._slash_commands)
        self.loop.set_mcp_prompt_refresh(
            lambda mount: app._slash_commands.set_mcp_prompts(mount.prompt_entries)
        )
        self._submissions = SubmissionPipeline(app)
        self._turn_had_visible_output = False
        self._failed_turn: tuple[str, Message] | None = None
        self._active_session: PromptSession[str] | None = None
        self._restart_idle_buffers: set[int] = set()
        self._prompt_styles: dict[bool, Style] = {}
        self._transcript = TranscriptWidget()
        self._pending_answer = PendingAnswer(self._root_pager, self._transcript)
        self._init_remote_view()
        self._history_finder = HistoryFinder(
            lambda: app._agent_navigation.transcript_control.prompt_history.snapshot(
                app._viewed_session_path()
            ),
            on_accept=lambda: app._clear_pending_attachments(),
        )
        self._active_finder = self._transcript
        self._status_card = OverlayControl()
        self._init_finder_runtime()
        self._composer_restore_document: Document | None = None
        self._status_card_open = False
        self._mcp_manager_open = False
        self._init_background_tasks_panel()
        self._init_decisions_panel()
        self._init_telemetry_panel()
        self._startup_presented = False
        self._mcp_wizard_active = False
        self._mcp_wizard_dialog_active = False
        self._mcp_wizard_task: asyncio.Task[None] | None = None
        self._mcp_manager = MCPManager(self.loop._mcp_management)
        self._status_restore_text = ""
        self.status_notice: str | None = None
        self._status_notice_handle: asyncio.TimerHandle | None = None
        self._status_restore_cursor = 0
        self._agent_navigation = AgentNavigation(self.loop.store, self._root_pager)
        self._agent_navigation._main_transcript_widget = self._transcript
        self._agent_navigation.transcript_control.approval_cards = lambda path: (
            app.child_approval_cards(app._agent_navigation.child_handle(path))
        )
        self._agent_navigation._on_view_change = lambda: app._viewed_session_changed()
        self._agent_navigation.transcript_control.configure_history(
            root_path=self.loop.store.session_dir,
            root_source=self._history_source,
            root_transcript=self._transcript,
            prompt_history=prompt_history,
            current_path=lambda: app._viewed_session_path(),
            prepare_path=self._agent_navigation._prepare_view_path,
            begin_path=self._agent_navigation._begin_view_transition,
            commit_path=self._agent_navigation._commit_view_path,
            rollback_path=self._agent_navigation._rollback_view_transition,
            finish_path=self._agent_navigation._finish_view_transition,
            render_active=lambda: app._render_active_resident_history(),
            invalidate=lambda: app._invalidate_prompt(),
        )
        self._agent_navigation.transcript_control.on_history_edge = (
            lambda direction, keep_view=False: app._request_history_edge(
                direction, keep_view=keep_view
            )
        )
        self._init_fork_view()
        self._todo_widget = TodoWidget(
            self.loop.store, selected_snapshot=self._agent_navigation.todo_snapshot
        )
        self._presenter = TranscriptPresenter(
            self._transcript,
            self.console,
            lambda: app._full_screen_active(),
            lambda renderable: app._print(renderable),
            self.loop.store.agent_children,
        )
        self.loop.set_background_event_sink(
            lambda event: app._handle_background_event(event)
        )
        self.loop.set_background_wake_callback(lambda: app._schedule_background_wake())
        self.loop.set_mcp_notice_sink(
            lambda message: app._handle_background_notice(message)
        )
        self._fork_rebuilt = False
        self._startup_notices: tuple[str, ...] = tuple(startup_notices)
        self._startup_warnings: tuple[str, ...] = tuple(startup_warnings)
        self._startup_alerts: tuple[str, ...] = tuple(startup_alerts)
        self._external_tools = external_tools
        self._ephemeral_root = ephemeral_root
        self._new_session_requested = False
        self._session_name = session_name
        self._on_name_change = on_name_change
        self._key_remap: dict[str, str] = dict(key_remap or {})

    @property
    def ephemeral_root(self) -> Path | None:
        return self._ephemeral_root
    @property
    def _transcript_lines(self) -> list[str]:
        """Expose rendered lines for diagnostics while keeping logical units in the widget."""
        width = content_width(get_app().output.get_size().columns)
        return self._transcript.lines(width)

    @property
    def queued_messages(self) -> tuple[str, ...]:
        return tuple(
            displayed_user_text(message)
            for message, _candidate in self._submissions.queued
        )

    @property
    def active(self) -> bool:
        return self._submissions.active or (
            self._active_task is not None and not self._active_task.done()
        )

    @property
    def approval_policy(self) -> ApprovalPolicy | None:
        return self._approval_policy

    def _start_model_catalog_load(self) -> None:
        if self._model_catalog_task is not None:
            self._model_catalog_refresh_requested = True
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._model_catalog_loaded = False
        self._model_catalog_load_finished.clear()
        self._model_catalog_task = loop.create_task(
            self._load_model_catalog_in_background()
        )

    async def _load_model_catalog_in_background(self) -> None:
        try:
            catalog = await asyncio.to_thread(
                self._model_catalog_loader, self.provider
            )
            if catalog is not None:
                self._model_catalog = catalog
        except Exception:  # noqa: S110 - catalog refresh must not affect the TUI
            pass
        finally:
            self._model_catalog_loaded = True
            self._model_catalog_task = None
            self._model_catalog_load_finished.set()
            if not (self._closing or self._closed):
                self.refresh_model_picker()
                if self._model_catalog_refresh_requested:
                    self._model_catalog_refresh_requested = False
                    self._start_model_catalog_load()

    def _prompt_style(self) -> Style:
        focused = get_app().current_buffer.name == "DEFAULT_BUFFER"
        style = self._prompt_styles.get(focused)
        if style is None:
            style = Style.from_dict(
                {
                    "": f"fg:{theme.BODY}",
                    "prompt": f"fg:{theme.ACCENT} bold",
                    "placeholder": f"italic fg:{theme.COMPOSER_PLACEHOLDER}",
                    "status-bar": f"noreverse fg:{theme.CHROME}",
                    "frame": "",
                    "frame.border": (
                        f"fg:{theme.COMPOSER_FOCUS}"
                        if focused
                        else f"fg:{theme.COMPOSER_BORDER}"
                    ),
                    "text-area": _prompt_style_with_background(
                        f"fg:{theme.BODY}", theme.COMPOSER_FILL
                    ),
                    "text-area.prompt": _prompt_style_with_background(
                        f"fg:{theme.ACCENT} bold", theme.COMPOSER_FILL
                    ),
                    # Prompt-toolkit's gray default is unreadable on a dark terminal.
                    # Rows use the highlight background; the current row takes
                    # the accent so the pick is unmistakable.
                    "completion-menu": _prompt_style_with_background(
                        f"fg:{theme.BODY}", theme.MENU_BG, background_first=True
                    ),
                    "completion-menu.completion": _prompt_style_with_background(
                        f"fg:{theme.BODY}", theme.MENU_BG, background_first=True
                    ),
                    "completion-menu.completion.current": _prompt_style_with_background(
                        f"fg:{theme.ON_ACCENT} bold",
                        theme.ACCENT,
                        background_first=True,
                    ),
                    "completion-menu.meta.completion": _prompt_style_with_background(
                        f"fg:{theme.DIM}", theme.MENU_BG, background_first=True
                    ),
                    "completion-menu.meta.completion.current": _prompt_style_with_background(
                        f"fg:{theme.ON_ACCENT}", theme.ACCENT, background_first=True
                    ),
                    "scrollbar.background": _prompt_style_with_background(
                        "", theme.MENU_BG
                    ),
                    "scrollbar.button": _prompt_style_with_background("", theme.DIM),
                    **agent_navigation_style_rules(),
                }
            )
            self._prompt_styles[focused] = style
        return style

    def _make_session(self) -> PromptSession[str]:
        app = weakref.proxy(self)
        bindings = build_key_bindings(
            on_interrupt=lambda: app.abort_active(),
            on_exit=lambda: app.request_exit(),
            on_submit=lambda value, steer: app._submit_input(value, steer=steer),
            on_paste=lambda event: app._paste_from_keybinding(event),
            on_voice_toggle=lambda: app._toggle_voice(),
            on_voice_cancel=lambda: app._cancel_voice(),
            voice_active=lambda: app.voice_active,
            on_status_close=lambda: app.close_status_card(),
            status_active=lambda: app.status_card_active,
            on_status_scroll=lambda amount: app._status_move(amount),
            on_status_page=lambda amount: app._status_card.page(amount),
            on_status_top=lambda: app._status_card.top(),
            on_status_bottom=lambda: app._status_card.bottom(),
            on_status_action=lambda key: app._status_action(key),
            tasks_active=lambda: app.tasks_panel_active,
            on_tasks_key=lambda key: app._tasks_key(key),
            decisions_active=lambda: app.decisions_panel_active,
            decisions_answering=lambda: app._decisions_panel.mode == "answer",
            on_decisions_open=lambda: app.open_decisions_panel(),
            on_decisions_key=lambda key: app._decisions_key(key),
            telemetry_active=lambda: app.telemetry_panel_active,
            on_telemetry_key=lambda key: app._telemetry_key(key),
            on_page_up=lambda: app._page_history_up(),
            on_page_down=lambda: app._page_history_down(),
            on_history_bottom=lambda: app._history_bottom(),
            on_finder_open=lambda: app._finder_open(),
            on_history_finder_open=lambda buffer: app._history_finder_open(buffer),
            on_history_previous=lambda buffer: app._history_previous(buffer),
            on_history_next=lambda buffer: app._history_next(buffer),
            history_navigation_active=lambda: app._agent_navigation.transcript_control.prompt_history.navigating,
            on_history_detach=lambda: app._agent_navigation.transcript_control.prompt_history.detach(),
            finder_active=lambda: app._active_finder.finder_active,
            history_finder_active=lambda: app._history_finder.finder_active,
            on_finder_move=lambda delta: app._finder_move(delta),
            on_finder_accept=lambda: app._finder_accept(),
            on_finder_cancel=lambda: app._finder_cancel(),
            on_finder_toggle_preview=lambda: app._finder_toggle_preview(),
            search_active=lambda: app._viewed_transcript().search_active,
            on_search_next=lambda: app._navigate_history_search(1),
            on_search_previous=lambda: app._navigate_history_search(-1),
            on_search_end=lambda: app._end_history_search(),
            on_previous_user=lambda: app._navigate_history_user("older"),
            on_next_user=lambda: app._navigate_history_user("newer"),
            on_toggle_agent=lambda: app._viewed_transcript().toggle_fold_in_view(),
            on_toggle_all_folds=lambda: app._viewed_transcript().toggle_all_folds(),
            on_retry=lambda: app.retry_failed_turn(),
            retry_available=lambda: app.retry_available(),
            on_undo=lambda: app.undo_sent_turn(),
            append_history=False,
            on_approve=lambda: app._answer_first_pending("approve"),
            on_deny=lambda: app._answer_first_pending("deny"),
            approval_active=lambda: bool(app.approvals_in_view),
            on_plan_toggle=lambda: app.toggle_plan_mode(),
            on_scroll_up=lambda: app._scroll_history_up(),
            on_scroll_down=lambda: app._scroll_history_down(),
            on_picker_move=lambda delta: app._picker_move(delta),
            on_picker_select=lambda: app._picker_select(),
            on_picker_cancel=lambda: app._picker_cancel(),
            on_picker_default=lambda: app.accounts_picker_default(),
            on_picker_login=lambda: app.accounts_picker_login(),
            on_picker_logout=lambda: app.accounts_picker_logout(),
            on_picker_rename=lambda: app.accounts_picker_rename(),
            on_picker_refresh=lambda: app.accounts_picker_refresh(),
            picker_active=lambda: app._picker_active,
            picker_loading=lambda: app._picker_loading is not None,
            uncancellable_step=lambda: app._uncancellable_step is not None,
            on_uncancellable_key=lambda: app.note_uncancellable_step(),
            on_agent_list_down=lambda: app._focus_agent_list(),
            agent_list_active=lambda: app._agent_navigation.list_focused(),
            on_agent_list_move=lambda delta: (
                app.clear_fork_return_arm(),
                app._agent_navigation.move_selection(delta),
            )[-1],
            on_agent_list_open=lambda: app._agent_navigation.open_selected(),
            on_agent_list_back=lambda: app._agent_navigation.list_back(),
            on_agent_navigation_exit=lambda: (
                app.clear_fork_return_arm(),
                app._agent_navigation.exit_navigation(),
            )[-1],
            child_view_active=lambda: app._agent_navigation.child_view_active,
            child_view_focused=lambda: app._agent_navigation.child_view_focused(),
            on_child_view_back=lambda: app._agent_navigation.back_to_parent(),
            on_child_view_down=lambda: app._agent_navigation.focus_child_list(),
            child_view_has_list=lambda: app._agent_navigation.list_visible,
            on_child_view_scroll=lambda amount: app._agent_navigation.child_scroll(
                amount
            ),
            on_child_view_half_page=lambda amount: (
                app._agent_navigation.child_half_page(amount)
            ),
            on_child_view_top=lambda: app._agent_navigation.child_top(),
            on_child_view_bottom=lambda: app._agent_navigation.child_bottom(),
            composer_agent_navigation_ready=lambda: (
                app.composer_can_focus_agent_list()
            ),
            interaction_ready=lambda: app.interaction_ready(),
            key_remap=self._key_remap,
        )
        session = FullScreenPromptSession(
            message=[("class:prompt", " › ")],
            placeholder=lambda: [("class:placeholder", app._composer_placeholder())],
            history=None,
            key_bindings=ConditionalKeyBindings(bindings, Condition(lambda: not app._key_prompt.active)),
            completer=ComposerCompleter(
                self._slash_commands,
                self.loop.store.cwd,
                model_choices=lambda: app.model_choices(),
                current_model=lambda: app.model,
            ),
            reserve_space_for_menu=0,
            multiline=True,
            mouse_support=True,
            editing_mode=EditingMode.VI if self.vim_mode else EditingMode.EMACS,
            bottom_toolbar=lambda: app._status_toolbar(),
            erase_when_done=True,
            show_frame=False,
            style=DynamicStyle(lambda: app._prompt_style()),
        )
        composer_window = next(
            window
            for window in session.app.layout.find_all_windows()
            if getattr(window.content, "buffer", None) is session.default_buffer
        )
        composer_window.style = "class:text-area"
        self._attach_draft(session)
        if self._composer_restore_document is not None:
            session.default_buffer.set_document(
                self._composer_restore_document, bypass_readonly=True
            )
            self._composer_restore_document = None
        return session

    def _attach_draft(self, session: PromptSession[str]) -> None:
        if self._draft_session is session:
            return
        self._attach_draft_state(session.default_buffer, self._draft.load_state())
        self._draft_session = session

    def _viewed_session_path(self) -> Path:
        if self._agent_navigation.child_view_active:
            return self._agent_navigation.current_path
        return self.loop.store.session_dir
    def _viewed_transcript(self) -> TranscriptWidget:
        return self._agent_navigation.viewed_transcript
    def _viewed_session_changed(self) -> None:
        path = self._viewed_session_path()
        owner = self._agent_navigation.transcript_control
        if path == owner.view_path:
            return
        owner.view_path = path
        self._telemetry_view_generation += 1
        self._cancel_voice()  # a late transcript must not reach another session
        self._agent_navigation.transcript_control.prompt_history.reset_navigation()
        finder = self._active_finder
        if finder.finder_active:
            self._finder_return = None
            FinderRuntimeMixin._finder_cancel(self)
        else:
            self._cancel_finder_workers()
        self._active_finder = self._viewed_transcript()

    def _render_active_resident_history(self) -> None:
        if self._agent_navigation.child_view_active:
            self._agent_navigation.transcript_control.render_pages(
                self._agent_navigation.transcript_control.history_pager.pages
            )
        else:
            self._render_root_resident_history()
        # The redraw replaced the units an open finder's rows point at.
        transcript = self._viewed_transcript()
        if self._active_finder is transcript and transcript.finder_active:
            self._publish_history_search_target(transcript, None, self._finder_field.text)

    def _render_root_resident_history(self) -> None:
        self._render_resident_history()
        if self.pending_approvals:
            self._approval_units.clear()
            self._present_pending_approvals()

    def _request_history_edge(self, direction: str, *, keep_view: bool = False) -> None:
        """Load the page at the edge the viewed transcript met."""

        transcript = self._viewed_transcript()
        pager = self._agent_navigation.transcript_control.history_pager
        if direction == "older":
            if not pager.can_load_older or not transcript.at_resident_top:
                return
        elif not pager.can_load_newer or not transcript.follow_tail:
            return
        asyncio.create_task(
            self._load_transcript_page(direction=direction, keep_view=keep_view)
        )

    def _move_history(self, direction: str, move: Callable[[], None]) -> None:
        """Own scrolling: move the view and load the page at the edge it meets."""

        owner = self._agent_navigation.transcript_control
        owner.cancel_finder_return()
        transcript = self._viewed_transcript()
        pager = owner.history_pager
        if direction == "newer":
            if transcript.follow_tail and pager.can_load_newer:
                # The resident tail is not the session tail: load first so this
                # press moves into the newer rows instead of doing nothing.
                asyncio.create_task(
                    self._load_transcript_page(direction="newer", then=move, keep_view=True)
                )
                return
            move()
            return
        move()
        if pager.can_load_older and transcript.at_resident_top:
            asyncio.create_task(self._load_transcript_page(direction="older"))

    def _page_history_up(self) -> None:
        self._move_history("older", lambda: self._viewed_transcript().page_up())

    def _scroll_history_up(self) -> None:
        self._move_history("older", lambda: self._viewed_transcript().scroll_up())

    def _page_history_down(self) -> None:
        self._move_history("newer", lambda: self._viewed_transcript().page_down())

    def _scroll_history_down(self) -> None:
        self._move_history("newer", lambda: self._viewed_transcript().scroll_down())

    def _history_bottom(self) -> None:
        navigation = self._agent_navigation
        if navigation.child_view_active:
            navigation.child_bottom()
            return
        navigation.transcript_control.cancel_finder_return()
        transcript = self._viewed_transcript()
        transcript.scroll_to_bottom()
        if transcript is self._transcript and navigation.transcript_control.history_pager.can_load_newer:
            # The resident pages end before the session tail: read the tail page as a rebuild does.
            self._rebuild_transcript()

    @property
    def approvals_in_view(self) -> tuple[OwnedApproval, ...]:
        """The requests y/n and a bare /approve answer: none unless the y/n card is on the screen."""

        approvals = self._owned_pending_approvals()
        if not approvals or not self._full_screen_active():
            # Without the full screen, cards print straight to the terminal: each is shown.
            return approvals
        navigation = self._agent_navigation
        if navigation.child_view_active:
            approvals = own_approvals(approvals, navigation.child_instance_id())
            # The child's first card carries the y/n hint.
            shortcut = next(iter(navigation.transcript_control.approval_units), None)
        else:
            shortcut = next(
                (unit for unit, has_shortcut in self._approval_units.values() if has_shortcut),
                None,
            )
        if shortcut is None or not self._viewed_transcript().shows_unit(shortcut):
            return ()
        return approvals

    @property
    def viewed_child_approvals(self) -> tuple[OwnedApproval, ...]:
        """The pending requests the viewed child asked for itself; none at the root."""

        return own_approvals(
            self._owned_pending_approvals(), self._agent_navigation.child_instance_id()
        )

    def _approval_cards_changed(self) -> None:
        self._agent_navigation.transcript_control.render_approval_cards()

    def _show_arrived_approval(self) -> None:
        # A new card prints at the tail of the view that shows it; another child's view keeps its place.
        if not self._agent_navigation.child_view_active or self.viewed_child_approvals:
            self._history_bottom()

    def _navigate_history_user(self, direction: str) -> None:
        self._agent_navigation.transcript_control.cancel_finder_return()
        # Presses wait for the reveal before them, so each moves one prompt.
        self._user_nav_presses.append(direction)
        if self._user_nav_task is None or self._user_nav_task.done():
            self._user_nav_task = asyncio.create_task(self._run_user_nav_presses())

    async def _run_user_nav_presses(self) -> None:
        transcript = self._viewed_transcript()
        while self._user_nav_presses:
            direction = self._user_nav_presses.popleft()
            moved = (
                transcript.previous_user_message()
                if direction == "older"
                else transcript.next_user_message()
            )
            if not moved:
                await self._reveal_adjacent_user(direction)

    async def _reveal_adjacent_user(self, direction: str) -> None:
        """Page to the adjacent prompt the resident rows cannot put on the top row."""

        owner = self._agent_navigation.transcript_control
        pager = owner.history_pager
        path = self._viewed_session_path()
        transcript = self._viewed_transcript()
        if direction == "newer" and not pager.can_load_newer:
            # The session tail is resident, so the next prompt is too close to
            # the end to reach the top row: show the end instead.
            transcript.scroll_to_bottom()
            self._invalidate_prompt()
            return
        target = transcript.next_user_entry() if direction == "newer" else None
        if target is not None:
            if not (await pager.reveal(target)).segments:
                # A later reveal or reset owns the view now.
                return
        else:
            generation = pager.generation
            durable = [
                unit.entry_id
                for page in pager.pages
                for unit in page.units
                if owning_entry_id(unit.entry_id) == unit.entry_id
            ]
            if durable:
                target = await pager.navigate_user(
                    durable[0 if direction == "older" else -1], direction
                )
            if target is None and generation != pager.generation:
                return
        if path != self._viewed_session_path() or pager is not owner.history_pager:
            return
        if target is not None:
            self._render_active_resident_history()
            if transcript.restore_durable_scroll_anchor((target, 0, 0)):
                self._invalidate_prompt()
                return
        if direction == "newer":
            await self._load_transcript_page(reset=True)
            if path == self._viewed_session_path() and pager is owner.history_pager:
                transcript.scroll_to_bottom()
                self._invalidate_prompt()

    def _resident_page_keys(self) -> tuple[str, ...]:
        pager = self._agent_navigation.transcript_control.history_pager
        return tuple(descriptor.key for descriptor in pager.descriptors)

    def _finder_open(self) -> None:
        navigation = getattr(self, "_agent_navigation", None)
        if navigation is not None:
            navigation.transcript_control.cancel_finder_return()
        transcript = self._viewed_transcript()
        if transcript.search_active:
            # A new search replaces the accepted one and its match keys.
            self._end_history_search()
        # The view the finder opened on, root or child: Esc and a query whose
        # search finds nothing return to it.
        self._finder_return = (
            None
            if navigation is None
            else (transcript.durable_scroll_anchor, self._resident_page_keys())
        )
        FinderRuntimeMixin._finder_open(self)

    def _finder_cancel(self) -> None:
        saved, self._finder_return = getattr(self, "_finder_return", None), None
        FinderRuntimeMixin._finder_cancel(self)
        # A search or reveal still in flight must not move the view after Esc.
        navigation = getattr(self, "_agent_navigation", None)
        if navigation is None:
            return
        owner = navigation.transcript_control
        if owner.search_task is not None:
            owner.search_task.cancel()
        if saved is not None and saved[1] != self._resident_page_keys():
            # A durable preview replaced the pages: the line index no longer
            # points at the old rows, so load them back.
            owner.start_finder_return(
                lambda: self._return_to_view(saved[0])
            )

    async def _return_to_view(self, anchor: Any) -> None:
        transcript = self._viewed_transcript()
        tail = anchor is None
        pager = self._agent_navigation.transcript_control.history_pager
        if not (await pager.reveal(None if tail else anchor[0])).segments:
            return
        self._render_active_resident_history()
        if tail:
            transcript.scroll_to_bottom()
        else:
            transcript.restore_durable_scroll_anchor(anchor)
        self._invalidate_prompt()

    def _publish_history_search_target(
        self, transcript: TranscriptWidget, target: Any, query: str
    ) -> None:
        self._cancel_finder_workers()
        self._active_finder = transcript
        self._start_finder_preparation(transcript.restart_finder())
        transcript.finder_set_query(query)
        self._invalidate_prompt()

    def _finder_input(self, query: str) -> None:
        owner = self._agent_navigation.transcript_control
        owner.end_search()
        FinderRuntimeMixin._finder_input(self, query)
        prompt_history = owner.prompt_history
        if (
            prompt_history is not None
            and self._active_finder is getattr(self, "_history_finder", None)
        ):
            self._hold_overlay_keys(
                self._scan_prompt_history(query), self._finder_accept_when_ready
            )
        transcript = self._viewed_transcript()
        if self._active_finder is not transcript:
            return
        owner.start_search(
            query,
            transcript,
            lambda target, value: self._publish_history_search_target(
                transcript, target, value
            ),
            lambda: self._return_finder_to_its_view(transcript, query),
        )
        if owner.search_task is not None:
            owner.search_task.add_done_callback(self._history_search_ended)

    async def _return_finder_to_its_view(
        self, transcript: TranscriptWidget, query: str
    ) -> None:
        # Pages an earlier query's search revealed do not belong to this query:
        # rank it over the view the finder opened on, as a burst of keys would.
        saved = getattr(self, "_finder_return", None)
        if saved is None or saved[1] == self._resident_page_keys():
            return
        await self._return_to_view(saved[0])
        self._publish_history_search_target(transcript, None, query)

    def _navigate_history_search(self, delta: int) -> bool:
        transcript = self._viewed_transcript()
        owner = self._agent_navigation.transcript_control
        if not owner.search_results:
            return (
                transcript.next_search_match()
                if delta > 0
                else transcript.previous_search_match()
            )
        if not owner.navigate_search(
            delta,
            transcript,
            lambda target, query: self._publish_history_search_target(
                transcript, target, query
            ),
        ):
            return False
        owner.search_task.add_done_callback(self._history_search_ended)
        return True

    def _history_search_ended(self, _task: asyncio.Task[None]) -> None:
        # The finder reads "searching…" until this task ends; redraw without a key.
        self._invalidate_prompt()
        self._finder_accept_when_ready()

    def _finder_loading(self) -> bool:
        navigation = getattr(self, "_agent_navigation", None)
        if navigation is None or self._active_finder is not self._viewed_transcript():
            return FinderRuntimeMixin._finder_loading(self)
        control = navigation.transcript_control
        task = control.search_task
        return (
            FinderRuntimeMixin._finder_loading(self)
            or (task is not None and not task.done())
            # Startup has not drawn the first history page: its rows are coming.
            or (self._startup_replay_active and not self._history_pages_resident())
        )

    def _end_history_search(self) -> None:
        self._agent_navigation.transcript_control.end_search()
        self._viewed_transcript().end_search()

    async def _close_history_search(self) -> None:
        await self._agent_navigation.transcript_control.close_search()

    async def _close_history_view(self) -> None:
        await self._agent_navigation.transcript_control.cancel_activation()

    async def _close_history_markers(self) -> None:
        tasks = tuple(self._history_marker_tasks)
        if tasks:
            await asyncio.gather(*tasks)

    async def _close_history_pager(self) -> None:
        transcript = self._viewed_transcript()
        self._closed_history_snapshot = (
            (transcript, transcript.units)
            if self._terminal_restored
            else None
        )
        self._transcript.release_card_sources()
        self._agent_navigation.transcript_control.transcript.release_card_sources()
        await self._root_pager.close()

    def _restore_closed_history(self) -> None:
        snapshot = getattr(self, "_closed_history_snapshot", None)
        if snapshot is not None:
            transcript, units = snapshot
            transcript.clear()
            transcript.adopt_units(units)
        self._closed_history_snapshot = None

    def _publish_prompt_history_snapshot(self, snapshot: tuple[str, ...]) -> None:
        request = self._history_finder.set_snapshot(snapshot)
        if request is None:
            return
        if self._finder_prepare_task is not None:
            self._finder_prepare_task.cancel()
        if self._finder_rank_task is not None:
            self._finder_rank_task.cancel()
        self._start_finder_preparation(request)

    def _scan_prompt_history(self, query: str) -> asyncio.Task[None]:
        """Read prompt history for ``query``; Enter waits for it."""

        prompt_history = self._agent_navigation.transcript_control.prompt_history
        prompt_history.start_finder_scan(query, self._publish_prompt_history_snapshot)
        return prompt_history.finder_task

    def _history_finder_open(self, buffer: Any) -> None:
        prompt_history = self._agent_navigation.transcript_control.prompt_history
        if prompt_history is None:
            FinderRuntimeMixin._history_finder_open(self, buffer)
            return
        prompt_history.bind(
            self._viewed_session_path(), self._agent_navigation.transcript_control.history_pager.source
        )
        FinderRuntimeMixin._history_finder_open(
            self, buffer, lambda: self._scan_prompt_history(buffer.text)
        )

    def _history_previous(self, buffer: Any) -> None:
        path = self._viewed_session_path()
        document = self._agent_navigation.transcript_control.prompt_history.older(path, buffer.document)
        if document is not None:
            self._agent_navigation.transcript_control.prompt_history.apply(buffer, document)
            return

        navigation_revision = self._agent_navigation.transcript_control.prompt_history.navigation_revision

        async def load() -> None:
            await self._agent_navigation.transcript_control.prompt_history.load_older()
            if (
                path != self._viewed_session_path()
                or not self._agent_navigation.transcript_control.prompt_history.navigation_is_current(navigation_revision)
            ):
                return
            document = self._agent_navigation.transcript_control.prompt_history.older(path, buffer.document)
            if document is not None:
                self._agent_navigation.transcript_control.prompt_history.apply(buffer, document)
                self._invalidate_prompt()

        asyncio.create_task(load())

    def _history_next(self, buffer: Any) -> None:
        path = self._viewed_session_path()
        document = self._agent_navigation.transcript_control.prompt_history.newer(path)
        if document is not None:
            self._agent_navigation.transcript_control.prompt_history.apply(buffer, document)
            return

        navigation_revision = self._agent_navigation.transcript_control.prompt_history.navigation_revision

        async def load() -> None:
            await self._agent_navigation.transcript_control.prompt_history.load_newer()
            if (
                path != self._viewed_session_path()
                or not self._agent_navigation.transcript_control.prompt_history.navigation_is_current(navigation_revision)
            ):
                return
            document = self._agent_navigation.transcript_control.prompt_history.newer(path)
            if document is not None:
                self._agent_navigation.transcript_control.prompt_history.apply(buffer, document)
                self._invalidate_prompt()

        asyncio.create_task(load())

    def _record_prompt(self, value: str, draft_revision: int | None = None) -> None:
        self._agent_navigation.transcript_control.prompt_history.append(self._viewed_session_path(), value)
        if draft_revision is None:
            self._draft.clear()
        else:
            self._draft.clear_submitted(draft_revision)

    def _insert_paste_token(self, token: str) -> None:
        if isinstance(self._active_session, FullScreenPromptSession):
            self._active_session.app.current_buffer.insert_text(token)
        else:
            self._composer_insertions.append(token)


    def _answer_first_pending(self, verb: str) -> None:
        """Answer the request the y/n shortcuts point at, if it is still there."""

        key = self.first_pending_approval_key
        if key is not None:
            self._submit_input(f"/{verb} {key}", internal=True)

    def _submit_input(self, value: str, *, internal: bool = False, steer: bool = False) -> bool:
        if not internal and self._open_panel_command(value):
            return True
        if self._startup_replay_active and self._input_loop_active:
            self._startup_submissions.append((value, internal, steer))
            return True
        action = value.strip().split(maxsplit=1)[0] if value.strip() else "submission"
        if self._reject_during_startup_replay(action):
            return False
        # A prompt is never sent with a picker on screen. Typed text closes a
        # picker first; this catches a prompt queued before the picker opened.
        prompt = not internal and value.strip() and not value.lstrip().startswith(("/", "!"))
        if prompt and self._picker_active:
            self._picker_cancel()
        if self._agent_navigation.child_view_active and not value.lstrip().startswith("/"):
            return self._send_to_child(value)
        text = parse_submission(value)[0]
        if (
            not internal
            and self._remote_view is None
            and text is not None
            and (not text.lstrip().startswith("/") or text.lstrip().startswith("//"))
        ):
            # A sent prompt goes to the tail and follows its reply, also when scrolled up.
            self._history_bottom()
        self._paste_runtime.advance_buffer_generation()
        super()._submit_input(value, internal=internal, steer=steer)
        return True

    def _open_panel_command(self, value: str) -> bool:
        """Open a bare panel command's overlay from the Enter that submits it.

        Through the pipeline (or the startup queue) the panel would open a loop
        step later, after keys typed in the same read reached the composer, and
        one more Enter would send them as a prompt.
        """

        command = value.strip()
        parts = command.split()
        account_login = parts[:2] == ["/accounts", "login"]
        paste = parts[:3] == ["/accounts", "login", "openai"] and "--paste" in parts[3:]
        open_panel = {
            "/tasks": self.open_tasks_panel,
            "/status": self._open_status_panel,
            "/mcp": self.open_mcp_manager,
            "/decisions": self.open_decisions_panel,
            "/model": self._open_model_command,
            "/accounts": lambda: self._open_loading_picker(
                "accounts", lambda: self._slash_commands.dispatch_async(self, command)
            ),
            "/remote": lambda: self._open_loading_picker(
                "remote", lambda: self._slash_commands.dispatch_async(self, command)
            ),
        }.get(command)
        if account_login:
            def open_panel():
                if paste:
                    self._key_prompt.open(self._active_session.layout)
                status = "key import" if paste else "OpenRouter login" if parts[2:3] == ["openai"] else "account login"
                self._open_loading_picker(status, lambda: self._run_account_login(command, paste=paste))

        if (
            open_panel is None
            or not self._full_screen_active()
            or (account_login and self._picker_loading is not None)
            # A remote view is read only; /remote still picks another session.
            or (self._remote_view is not None and command != "/remote")
            # A picker behind a running slash command waits its turn; a panel
            # only shows information and opens at once.
            or (self.slash_lock.holder is not None and (command in _PICKER_COMMANDS or account_login))
            # /model answers that it cannot change the model now.
            or (command == "/model" and (self.active or self.pending_approvals))
        ):
            return False
        self._dismiss_model_picker()
        self._paste_runtime.advance_buffer_generation()
        self._consume_overlay_submission()
        self._record_prompt(command)
        open_panel()
        return True

    def _open_status_panel(self) -> None:
        snapshot = self._status_snapshot()

        async def load() -> None:
            # Counting compactions can read the whole transcript: off the loop.
            status = await asyncio.to_thread(build_slash_status, snapshot)
            if self._status_card_open and not self._mcp_manager_open:
                self._set_status_card(status)

        def show() -> bool:
            self.open_status_card(None)
            return self._status_card_open

        self._open_overlay(show, load)

    def show_status_notice(self, text: str) -> None:
        """Show a short reply in the status bar for a few seconds: it is in view wherever the user scrolled."""

        self.clear_status_notice()
        self.status_notice = text
        self._status_notice_handle = asyncio.get_running_loop().call_later(
            _STATUS_NOTICE_SECONDS, self.clear_status_notice
        )
        self._invalidate_prompt()

    def clear_status_notice(self) -> None:
        if self._status_notice_handle is not None:
            self._status_notice_handle.cancel()
            self._status_notice_handle = None
        if self.status_notice is not None:
            self.status_notice = None
            self._invalidate_prompt()

    def _status_toolbar(self) -> list[tuple[str, str]]:
        return status_toolbar(self, get_app().output.get_size().columns)

    def _consume_overlay_submission(self) -> None:
        session = self._active_session
        if isinstance(session, FullScreenPromptSession):
            session.default_buffer.reset()
            self._draft.clear()

    @property
    def status_card_active(self) -> bool:
        return self._status_card_open and self._full_screen_active()

    def open_status_card(self, status: SlashStatus | None) -> None:
        session = self._active_session
        if not isinstance(session, FullScreenPromptSession):
            return
        buffer = session.default_buffer
        self._status_restore_text = buffer.text
        self._status_restore_cursor = buffer.cursor_position
        self._set_status_card(status)
        self._status_card_open = True
        session.layout.focus(self._status_card_window)
        self._invalidate_prompt()

    def _set_status_card(self, status: SlashStatus | None) -> None:
        self._status_values = status
        process = self._proxy_status_text()
        self._status_card.set_lines(
            _status_card_lines(status, process=process),
            line_factory=lambda width: _status_card_lines(status, width, process=process),
        )
        self._invalidate_prompt()

    def close_status_card(self) -> None:
        if not self._status_card_open or self._mcp_wizard_active:
            return
        session = self._active_session
        self._status_card_open = False
        self._mcp_manager_open = False
        if isinstance(session, FullScreenPromptSession):
            session.default_buffer.set_document(
                Document(self._status_restore_text, self._status_restore_cursor)
            )
            session.layout.focus(session.default_buffer)
        self._invalidate_prompt()

    def _full_screen_active(self) -> bool:
        return isinstance(self._active_session, FullScreenPromptSession)

    def interaction_ready(self) -> bool:
        return not self._startup_replay_active

    def composer_can_focus_agent_list(self) -> bool:
        session = self._active_session
        if not isinstance(session, FullScreenPromptSession):
            return False
        buffer = session.default_buffer
        return (
            not self._agent_navigation.transcript_control.prompt_history.navigating
            and self._agent_navigation.list_visible
            and buffer.document.cursor_position_row >= buffer.document.line_count - 1
        )

    def _focus_agent_list(self) -> None:
        self._agent_navigation.focus_list()

    def _append_transcript(self, renderable: RenderableType | None) -> None:
        # The root widget and pager stay live while a child view is shown.
        if renderable is None:
            return
        if self._rendering_history:
            self._transcript.append(renderable)
            return
        # Taken before the settle: a repaint in it prints stored prompts of its own.
        prompt, self._printing_prompt = self._printing_prompt, None
        pager = self._root_pager
        pending = self._pending_answer
        self._settle_pending_answer()
        front = pager.descriptors[0].key if pager.descriptors else None
        entry_id = self.loop.store.active_branch_head_id()
        # The head is the newest branch row; a notice follows it.
        position = self.loop.store.active_branch_length()
        unit_ordinal = 0
        if self._printing_notice:
            # Under an answer not stored yet, the answer's row becomes the anchor.
            after = UNSTORED_ANSWER if pending.active else entry_id
            entry_id = pager.append_notice(renderable, after=after, position=position)
            if pending.active:
                pending.noticed(entry_id, renderable)
        elif (
            entry_id is None
            or entry_id == pager.endpoint_id
            # A prompt is no copy of the head row: its own row is not stored yet.
            or prompt is not None
            # Nor is a print under an answer not stored yet; behind the tail, the
            # newer edge reads the stored answer instead.
            or (pending.printing and not pager.can_load_newer)
        ):
            self._live_sequence += 1
            entry_id = f"live:{self._live_sequence}"
            pager.append_live(entry_id, renderable, position=position)
        else:
            position -= 1
            if entry_id != self._live_entry_id:
                self._live_entry_id = entry_id
                # A collapsed answer already holds the row's first ordinal.
                self._live_unit_ordinal = pager.next_ordinal(entry_id)
            unit_ordinal = self._live_unit_ordinal
            self._live_unit_ordinal += 1
            pager.append_live(entry_id, renderable, position=position, unit_ordinal=unit_ordinal)
        if prompt is not None:
            pending.prompted(
                prompt,
                TUIHistoryUnit(entry_id, renderable, unit_ordinal),
                self.loop.store.active_branch_length(),
            )
        elif not self._printing_notice:
            pending.printed(entry_id, unit_ordinal, renderable)
        # The row names its place now, as a repaint would, so a reload restores the view to it.
        self._transcript.begin_history_entry(entry_id, unit_ordinal)
        self._transcript.append(renderable)
        self._transcript.end_history_entry()
        if front is not None and pager.descriptors[0].key != front:
            # The pager evicted its oldest segment: the widget drops what it showed.
            self._transcript.drop_older_than(pager.descriptors[0].page.units)

    def _settle_pending_answer(self, *, end: bool = False) -> None:
        """Settle the printed answer; repaint when that changed the pager's printed rows."""

        store = self.loop.store
        settled = self._pending_answer.end(store) if end else self._pending_answer.settle(store)
        # A root rebuild reset the pager and paints when its read lands: a paint
        # now shows no rows and drops the place the view was scrolled to.
        if settled and self._root_rebuild is None:
            self._paint_loaded_history(self._transcript, active=False)
        if end and not self._agent_navigation.child_view_active:
            # A stored answer no page shows yet comes in at the newer edge.
            self._request_history_edge("newer")

    def _print_notice(
        self, renderable: RenderableType | None, *, blank_before: bool | None = False
    ) -> None:
        """Print a row the store never holds: the one path for every notice.

        Paging keeps a notice next to the stored row it follows. Other prints echo
        rows the store writes, and a reload shows those stored rows instead.
        ``blank_before=None`` prints the row raw, with no unit spacing.
        """

        self._printing_notice = True
        try:
            if blank_before is None:
                self._print(renderable)
            else:
                self._print_unit(renderable, blank_before=blank_before)
        finally:
            self._printing_notice = False

    def _print_event_row(
        self,
        event: StreamEvent,
        rendered: RenderableType | None,
        *,
        blank_before: bool | None,
        stored: bool = False,
    ) -> None:
        """Print one rendered event row: ``render.event_row`` picks notice or echo."""

        if render.event_row(event, stored=stored) is render.EventRow.NOTICE:
            self._print_notice(rendered, blank_before=blank_before)
        elif blank_before is None:
            self._print(rendered)
        else:
            self._print_unit(rendered, blank_before=blank_before)

    def _print(self, renderable: RenderableType | None) -> None:
        if renderable is not None:
            if self._full_screen_active():
                self._append_transcript(renderable)
            else:
                self.console.print(
                    Padding(renderable, (0, CONTENT_MARGIN, 0, CONTENT_MARGIN))
                )

    def _print_unit(
        self, renderable: RenderableType | None, *, blank_before: bool = False
    ) -> None:
        if blank_before:
            self._presenter.print_unit(renderable, blank_before=True)
        else:
            self._presenter.print_unit(renderable)

    def _agent_label(self, handle: str) -> str:
        return self._presenter.agent_label(handle)

    def open_project_instructions_editor(self, path: Path) -> str | Awaitable[str]:
        if not self._full_screen_active(): return f"project instructions: {path}"
        command = shlex.join(project_instructions_editor_command(path))
        async def run() -> str:
            try: status = await run_in_terminal(
                    lambda: subprocess.call(
                        command, shell=True, stderr=subprocess.STDOUT, env=subprocess_env()
                    ),
                    in_executor=True,
                )
            except (OSError, RuntimeError) as exc: return f"project instructions editor error: {exc} ({path})"
            return (f"project instructions editor error: exited with status {status} ({path})" if status else f"project instructions: {path} (applies to new and resumed sessions)")
        return run()
    def _print_system(self, output: str) -> None:
        self._print_notice(render.system_row(output))

    def _print_hook_notice(self, output: str) -> None:
        self._print_notice(Text(f"hook · {output}", style=theme.DIM))



from .bootstrap import create_app, format_picker_row

__all__ = ["TUIApp", "build_backend", "create_app", "format_picker_row", "main"]


def __getattr__(name: str) -> object:
    if name == "main":
        from ..cli.main import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
