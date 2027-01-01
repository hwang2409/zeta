"""Shared terminal layout measurements."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from prompt_toolkit.application.current import get_app
from prompt_toolkit.enums import DEFAULT_BUFFER
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout import Dimension
from prompt_toolkit.layout.containers import (
    AnyContainer,
    ConditionalContainer,
    Container,
    Float,
    FloatContainer,
    HSplit,
    VSplit,
    Window,
    to_container,
)
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.menus import CompletionsMenu, MultiColumnCompletionsMenu
from prompt_toolkit.layout.mouse_handlers import MouseHandler, MouseHandlers
from prompt_toolkit.layout.screen import Char, Screen, WritePosition
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.widgets import Box
from rich.cells import cell_len

import zeta

from ..core.session_tree_budget import BudgetWindowSnapshot, ceiling_percent, format_count
from ..runtime.update_notice import process_update_monitor
from ..watch.ledger import WATCH_STATUS_HINTS
from ..core.session import _preview_text
from ..storage_format import CHILD_CANCEL_REASONS
from ..core.slash import context_window
from ..models.catalog import OpenAIModelMetadata, provider_for_model
from . import theme
from .agent_card import AgentNavigation
from .agent_view_state import child_model_label
from .cards.picker_card import PickerCardControl
from .composer import status_formatted_text, vim_state_label
from .render import format_status
from .todo import TODO_PAD_BOTTOM, VISIBLE_ROWS, TodoWidget
from .hyperlinks import without_link
from .user import USER_BAND_CLASS


CONTENT_MARGIN = 2
COMPOSER_CONTENT_PADDING = 1
COMPOSER_PAD_Y = 1
COMMAND_MENU_ROWS = 12
MAX_CHROME_ROWS = 18
STATUS_CARD_MAX_WIDTH = 72
STATUS_CARD_MARGIN = 2
QUEUED_VISIBLE_ROWS = 3


def detach_completion_menus(container: Container) -> None:
    """Strip prompt-toolkit's default completion floats from a layout subtree.

    PromptSession pins its menus inside the input's own FloatContainer, so in
    the full-screen layout they can only draw within the composer box, where
    a handful of rows squeeze the command list. :func:`command_menu_float`
    re-homes the menu on a container that spans the screen.
    """

    if isinstance(container, FloatContainer):
        container.floats[:] = [
            float_
            for float_ in container.floats
            if not isinstance(
                float_.content, (CompletionsMenu, MultiColumnCompletionsMenu)
            )
        ]
    for child in container.get_children():
        detach_completion_menus(child)


class CommandMenuFloat(Float):
    """Completion menu pinned to the rows directly above the composer.

    prompt-toolkit's cursor-anchored float opens below the cursor whenever
    the rows fit, which here means over the composer and footer. Anchoring
    the float's bottom edge to the composer's live position keeps the menu
    touching the composer while it covers any rows above it.
    """

    def __init__(self, composer_top: Callable[[], int], **kwargs: object) -> None:
        self._composer_top = composer_top
        super().__init__(**kwargs)  # type: ignore[arg-type]

    @property
    def top(self) -> int:
        return max(0, self._composer_top() - (self.get_height() or 0))

    @top.setter
    def top(self, value: int | None) -> None:
        # Float.__init__ stores its argument here; the live position wins.
        del value


class ComposerPadding(Container):
    """Add collapsible filled rows around the prompt window."""

    def __init__(
        self, content: AnyContainer, *, reserved_rows: Callable[[], int]
    ) -> None:
        self.content = to_container(content)
        self._reserved_rows = reserved_rows
        self._pad = Window(char=" ", style="class:text-area")
        self._ypos = 0

    def menu_top(self) -> int:
        """Return the composer's top row for its completion menu."""

        return self._ypos

    def reset(self) -> None:
        self.content.reset()
        self._pad.reset()

    def preferred_width(self, max_available_width: int) -> Dimension:
        return self.content.preferred_width(max_available_width)

    def preferred_height(self, width: int, max_available_height: int) -> Dimension:
        content_height = self.content.preferred_height(width, max_available_height)
        preferred = content_height.preferred + 2 * COMPOSER_PAD_Y
        return Dimension(
            min=max(content_height.min, min(preferred, self._reserved_rows())),
            preferred=preferred,
            max=content_height.max + 2 * COMPOSER_PAD_Y,
        )

    def write_to_screen(
        self,
        screen: Screen,
        mouse_handlers: MouseHandlers,
        write_position: WritePosition,
        parent_style: str,
        erase_bg: bool,
        z_index: int | None,
    ) -> None:
        self._ypos = write_position.ypos
        content_height = self.content.preferred_height(
            write_position.width, write_position.height
        ).preferred
        # preserve one blank row on each side while the input viewport scrolls
        pad_y = COMPOSER_PAD_Y if write_position.height >= 1 + 2 * COMPOSER_PAD_Y else 0
        if pad_y:
            self._write_pad(
                screen,
                mouse_handlers,
                write_position,
                parent_style,
                erase_bg,
                z_index,
                write_position.ypos,
            )
        content_height = max(1, write_position.height - 2 * pad_y)
        self.content.write_to_screen(
            screen,
            mouse_handlers,
            WritePosition(
                write_position.xpos,
                write_position.ypos + pad_y,
                write_position.width,
                content_height,
            ),
            parent_style,
            erase_bg,
            z_index,
        )
        if pad_y:
            self._write_pad(
                screen,
                mouse_handlers,
                write_position,
                parent_style,
                erase_bg,
                z_index,
                write_position.ypos + pad_y + content_height,
            )

    def _write_pad(
        self,
        screen: Screen,
        mouse_handlers: MouseHandlers,
        write_position: WritePosition,
        parent_style: str,
        erase_bg: bool,
        z_index: int | None,
        ypos: int,
    ) -> None:
        self._pad.write_to_screen(
            screen,
            mouse_handlers,
            WritePosition(
                write_position.xpos, ypos, write_position.width, COMPOSER_PAD_Y
            ),
            parent_style,
            erase_bg,
            z_index,
        )

    def get_children(self) -> list[Container]:
        return [self.content]


class _InsetSplit(VSplit):
    """Two fixed rails around a pane that normally takes the remaining width."""

    def _divide_widths(self, width: int) -> list[int] | None:
        dimensions = [child.preferred_width(width) for child in self._all_children]
        sizes = [dimension.min for dimension in dimensions]
        elastic = [i for i, dimension in enumerate(dimensions) if dimension.min < dimension.max]
        if len(elastic) == 1:
            i = elastic[0]
            extra = width - sum(sizes)
            if extra >= 0 and dimensions[i].weight > 0:
                sizes[i] = min(sizes[i] + extra, dimensions[i].max)
                return sizes
        # Fall back for too-small windows or layouts without one growing child.
        return super()._divide_widths(width)


class TranscriptMargins(_InsetSplit):
    """Transcript between side margins; sent-message bands bleed into them.

    A sent message is a full-width band like the composer. Rich only sees the
    content width, so after painting, rows the transcript tagged with
    ``USER_BAND_CLASS`` are extended across the margins in their edge style.
    Untagged rows, tool cards included, keep their inset whatever their colour.

    While ``dimmed()`` holds (a panel overlays the transcript), every painted
    cell gets the theme's dim foreground appended, so the text stays in place
    but reads as background. Only the cell styles change; the transcript
    content is not rendered again.
    """

    def __init__(
        self, children: Sequence[AnyContainer], *, dimmed: Callable[[], bool] = lambda: False
    ) -> None:
        super().__init__(children)
        self._dimmed = dimmed

    def write_to_screen(
        self,
        screen: Screen,
        mouse_handlers: MouseHandlers,
        write_position: WritePosition,
        parent_style: str,
        erase_bg: bool,
        z_index: int | None,
    ) -> None:
        super().write_to_screen(
            screen, mouse_handlers, write_position, parent_style, erase_bg, z_index
        )
        if self._dimmed():
            screen.fill_area(write_position, f"fg:{theme.DIM}", after=True)
        start = write_position.xpos
        end = start + write_position.width
        left, right = start + CONTENT_MARGIN, end - CONTENT_MARGIN - 1
        if right < left:
            return
        for y in range(write_position.ypos, write_position.ypos + write_position.height):
            row = screen.data_buffer[y]
            if USER_BAND_CLASS in row[left].style and USER_BAND_CLASS in row[right].style:
                # A margin copies the edge colour, never its link.
                left_margin = Char(" ", without_link(row[left].style))
                right_margin = Char(" ", without_link(row[right].style))
                for x in range(start, left):
                    row[x] = left_margin
                for x in range(right + 1, end):
                    row[x] = right_margin


class QueuedPanel(NamedTuple):
    """Queued messages of the viewed session, plus the main queue size in a child view."""

    label: str
    messages: Sequence[str]
    main_waiting: int = 0


def queued_panel(
    navigation: AgentNavigation | None, main: Sequence[str]
) -> QueuedPanel:
    """The viewed session's queue; a child view also counts the main queue."""

    child = navigation.child_queued_messages() if navigation is not None else None
    if child is None:
        return QueuedPanel("main", main)
    label, messages = child
    return QueuedPanel(label, messages, len(main))


def queued_lines(panel: QueuedPanel, terminal_width: int) -> StyleAndTextTuples:
    """Describe messages that are submitted but not yet sent, one row each."""

    indent = " " * CONTENT_MARGIN
    messages = panel.messages
    fragments: StyleAndTextTuples = []
    if messages:
        # Only the main queue can be promoted into the running turn.
        hint = " · /steer or shift+enter to steer" if panel.label == "main" else ""
        fragments.append(
            (
                f"fg:{theme.CHROME}",
                f"{indent}queued · {panel.label} · {len(messages)}{hint}",
            )
        )
    width = max(1, content_width(terminal_width) - 2)
    for message in messages[:QUEUED_VISIBLE_ROWS]:
        fragments += [
            ("", "\n"),
            (f"fg:{theme.CHROME}", f"{indent}› "),
            (f"fg:{theme.DIM}", _preview_text(message, limit=width)),
        ]
    hidden = len(messages) - QUEUED_VISIBLE_ROWS
    if hidden > 0:
        fragments += [("", "\n"), (f"fg:{theme.CHROME}", f"{indent}  +{hidden} more")]
    if panel.main_waiting:
        if fragments:
            fragments.append(("", "\n"))
        fragments.append(
            (f"fg:{theme.CHROME}", f"{indent}main · {panel.main_waiting} queued")
        )
    return fragments


def command_menu_float(composer_top: Callable[[], int]) -> Float:
    """The completion menu, constrained to the rows above the composer.

    A fixed-height float is allowed to extend past the top edge when its
    preferred height is larger than the available space. Limit the menu height
    to the space that its live composer anchor leaves;
    one row is still useful for keyboard completion in a short terminal.
    """

    menu = CompletionsMenu(
        max_height=COMMAND_MENU_ROWS,
        scroll_offset=1,
        extra_filter=has_focus(DEFAULT_BUFFER),
    )

    def menu_height() -> int:
        output = get_app().output
        size = output.get_size()
        natural_height = menu.preferred_height(size.columns, size.rows).preferred
        available_height = composer_top()
        return max(1, min(natural_height, COMMAND_MENU_ROWS, available_height))

    return CommandMenuFloat(
        composer_top,
        xcursor=True,
        height=menu_height,
        transparent=True,
        content=menu,
    )


def content_width(terminal_width: int) -> int:
    """Return the width between the app's two-column side margins."""

    return max(1, terminal_width - CONTENT_MARGIN * 2)


def composer_content_width(terminal_width: int) -> int:
    """Return the width between the composer's one-cell content insets."""

    return max(1, terminal_width - COMPOSER_CONTENT_PADDING * 2)


def resume_picker_line(value: str, width: int) -> str:
    return " " * CONTENT_MARGIN + _preview_text(value, limit=width)


class WheelRouter(Container):
    """Send wheel ticks over a child region to the transcript instead.

    prompt_toolkit hands a mouse event to whichever window sits under the
    pointer, so a wheel tick over the composer would scroll the input box
    rather than the conversation above it. Wrapping the bottom chrome keeps
    the wheel pointed at the transcript wherever the pointer rests.
    """

    def __init__(
        self,
        content: AnyContainer,
        *,
        on_scroll_up: Callable[[], None],
        on_scroll_down: Callable[[], None],
    ) -> None:
        self.content = to_container(content)
        self._on_scroll_up = on_scroll_up
        self._on_scroll_down = on_scroll_down
        # Rows the chrome took on the last paint; the command menu floats
        # directly above it.
        self.height = 0

    def reset(self) -> None:
        self.content.reset()

    def preferred_width(self, max_available_width: int) -> Dimension:
        return self.content.preferred_width(max_available_width)

    def preferred_height(self, width: int, max_available_height: int) -> Dimension:
        content_height = self.content.preferred_height(width, max_available_height)
        height = max(content_height.min, min(content_height.preferred, MAX_CHROME_ROWS))
        return Dimension(min=content_height.min, preferred=height, max=height)

    def write_to_screen(
        self,
        screen: Screen,
        mouse_handlers: MouseHandlers,
        write_position: WritePosition,
        parent_style: str,
        erase_bg: bool,
        z_index: int | None,
    ) -> None:
        self.height = write_position.height
        self.content.write_to_screen(
            screen, mouse_handlers, write_position, parent_style, erase_bg, z_index
        )
        self._claim_wheel(mouse_handlers, write_position)

    def _claim_wheel(
        self, mouse_handlers: MouseHandlers, write_position: WritePosition
    ) -> None:
        """Wrap the handlers the child just registered over its own region."""

        # One wrapper per distinct child handler rather than one per cell. The
        # cache holds each wrapper, which closes over its handler, so the ids
        # it is keyed by cannot be reused underneath it.
        wrapped: dict[int, MouseHandler] = {}
        rows = mouse_handlers.mouse_handlers
        y_range = range(write_position.ypos, write_position.ypos + write_position.height)
        x_range = range(write_position.xpos, write_position.xpos + write_position.width)
        for y in y_range:
            row = rows[y]
            for x in x_range:
                inner = row[x]
                handler = wrapped.get(id(inner))
                if handler is None:
                    handler = wrapped[id(inner)] = self._wheel_handler(inner)
                row[x] = handler

    def _wheel_handler(self, inner: MouseHandler) -> MouseHandler:
        def handle(mouse_event: MouseEvent):
            if mouse_event.event_type is MouseEventType.SCROLL_UP:
                self._on_scroll_up()
                return None
            if mouse_event.event_type is MouseEventType.SCROLL_DOWN:
                self._on_scroll_down()
                return None
            return inner(mouse_event)

        return handle

    def get_children(self) -> list[Container]:
        return [self.content]


def status_card_frame_limit(terminal_width: int) -> int:
    """Maximum status-style card width, including its frame but not its gutter."""

    return max(1, min(STATUS_CARD_MAX_WIDTH, terminal_width - STATUS_CARD_MARGIN * 2))


def status_card_float(
    status_window: AnyContainer, status_active: Callable[[], bool]
) -> Float:
    """Create a centered, content-sized status overlay.

    The explicit callables are important here: without them a float with only
    edge offsets receives the entire space between those edges.  The card is
    allowed to grow with its content, but never beyond a comfortable width or
    the terminal's usable height.  Its window then owns the remaining scroll.
    A one-cell blank gutter around the frame keeps transcript text from
    running up to the card border.
    """

    gutter = 1
    content = ConditionalContainer(
        Box(status_window, padding=gutter, char=" "), Condition(status_active)
    )

    def card_width() -> int:
        terminal_width = get_app().output.get_size().columns
        if isinstance(status_window, Window):
            natural_width = status_window.content.preferred_width(terminal_width) or 1
        else:
            natural_width = status_window.preferred_width(terminal_width).preferred
        return max(1, min(natural_width, status_card_frame_limit(terminal_width)))

    def card_height() -> int:
        size = get_app().output.get_size()
        width = card_width()
        natural_height = status_window.preferred_height(width, size.rows).preferred
        return max(1, min(natural_height, max(1, size.rows - STATUS_CARD_MARGIN * 2)))

    if isinstance(status_window, Window):
        status_window.width = card_width
    return Float(
        content,
        width=lambda: card_width() + 2 * gutter,
        height=lambda: card_height() + 2 * gutter,
        z_index=10,
    )


def finder_float(
    finder_window: AnyContainer, finder_active: Callable[[], bool]
) -> Float:
    """Create a top-anchored, content-sized overlay for the message finder.

    The finder sits near the top of the screen (the way fzf sits above its
    source) so the ranked list and preview grow downward without covering the
    composer. Width and height track the control's own content, bounded by the
    terminal so a tall result list never overflows the screen.
    """

    content = ConditionalContainer(finder_window, Condition(finder_active))

    def finder_width() -> int:
        terminal_width = get_app().output.get_size().columns
        natural_width = finder_window.preferred_width(terminal_width).preferred
        return max(
            1, min(natural_width, max(1, terminal_width - STATUS_CARD_MARGIN * 2))
        )

    def finder_height() -> int:
        size = get_app().output.get_size()
        natural_height = finder_window.preferred_height(
            finder_width(), size.rows
        ).preferred
        return max(1, min(natural_height, max(1, size.rows - STATUS_CARD_MARGIN * 2)))

    return Float(
        content,
        top=STATUS_CARD_MARGIN,
        width=finder_width,
        height=finder_height,
        z_index=20,
    )


def _child_state_label(lifecycle: Any) -> str:
    """The viewed child's state; a parked child shows its step, a canceled child its recorded reason."""
    state = str(lifecycle.get("state") or "running")
    if state == "parked":
        return str(lifecycle["current_step"])
    reason = lifecycle.get("cancel_reason")
    if state == "canceled" and type(reason) is str and reason in CHILD_CANCEL_REASONS:
        return f"canceled: {reason.replace('_', ' ')}"
    return state


def _child_worktree_label(lifecycle: Any) -> str:
    """Project one bounded worktree badge from the viewed child's own lifecycle only."""
    from ..core.child_runs import project_child_worktree
    from .cards.base import strip_terminal_controls

    wt = project_child_worktree(lifecycle)
    if wt is None:
        return ""
    branch = strip_terminal_controls(wt["branch"])
    base = strip_terminal_controls(wt["base"]) if wt.get("base") else ""
    base_sha = strip_terminal_controls(wt["base_sha"][:12]) if wt.get("base_sha") else ""
    if base and base_sha:
        label = f"wt {branch} {base}@{base_sha}"
    elif base:
        label = f"wt {branch} {base}"
    elif base_sha:
        label = f"wt {branch}@{base_sha}"
    else:
        label = f"wt {branch}"
    if type(head := wt.get("head")) is str:
        # A canceled child's kept tree: where its work is matters more than its base.
        dirty = {True: " dirty", False: " clean"}.get(wt.get("dirty"), "")
        label = f"wt {branch} @{strip_terminal_controls(head[:12])}{dirty}"
    if state := wt.get("state"):
        label = f"{label} ({strip_terminal_controls(str(state))})"
    return label[:64] + "..." if len(label) > 64 else label


def viewed_session_status(app: Any) -> dict[str, Any]:
    """Pick the status bar fields that belong to the session on screen.

    In a child view the bar shows the child's own lifecycle record. Root-only
    state (plan mode, root tasks, undo) is left out, and the root loop state
    is labeled as the parent's.
    """
    from ..runtime.status import viewed_delivery_policy

    child = app._agent_navigation.child_metadata()
    # The endpoint catalog snapshot belongs to the root session's OpenAI model.
    metadata = (app.loop.openai_metadata or OpenAIModelMetadata()) if app.provider == "openai" else None
    context_warning = metadata.warning if metadata else None
    budget = getattr(app.loop, "session_tree_budget_snapshot", None)
    budget_label = ""
    if budget is not None:
        prefix = "root budget" if child is not None else "budget"
        if isinstance(budget, BudgetWindowSnapshot):
            prefix += " today"
        percent = ceiling_percent(budget)
        budget_label = (
            f"{prefix} exhausted" if budget.state == "exhausted"
            else f"{prefix} no ceiling" if percent is None
            else f"{prefix} {percent}%"
        )
        if child is None and isinstance(budget, BudgetWindowSnapshot) and budget.assignments is not None:
            assignments = budget.assignments
            budget_label += f" · assignments {format_count(assignments.used, assignments.limit)}"
    if child is None:
        usage = dict(app._usage)
        assembler = app.loop.context_assembler
        usage.setdefault(
            "cache_read_input_tokens", assembler.cache_read_input_tokens_this_session
        )
        usage.setdefault(
            "cache_creation_input_tokens",
            assembler.cache_creation_input_tokens_this_session,
        )
        return {
            "budget_label": budget_label,
            "worktree_label": "",
            "delivery_tool_policy": viewed_delivery_policy(app.loop),
            "provider": app.provider,
            "model": app.model,
            "loop_state": app._root_loop_state(),
            "usage": usage,
            "session_id": app.loop.store.session_id[:8],
            "token_count": assembler.display_context_tokens,
            "retained_tail": assembler.retained_tail,
            "streaming": app._streaming,
            "spinner_active": app._spinner_active,
            "model_window": metadata.window if metadata else context_window(app.provider, app.model),
            "context_warning": context_warning,
            "plan_state": "PLAN" if app.loop.plan_mode else None,
            "background_count": app.loop.tool_registry.background_tasks.running_count,
            "undo_available": (
                app._undo_candidate is not None
                and app.active
                and app._loop_state in {"streaming", "compacting", "tool-running"}
            ),
            "cwd": app.loop.store.cwd,
        }
    model = child_model_label(child)
    try:
        provider = provider_for_model(model)
    except ValueError:
        provider = ""
    handle = child.get("handle")
    root, colon, child_id = (
        handle if type(handle) is str and handle
        else f"{app.loop.store.session_id}:{app._agent_navigation.current_path.name}"
    ).partition(":")
    cwd = child.get("cwd")
    own_approvals = len(app.viewed_child_approvals)
    # When the root waits only on this child's requests, they are this view's approval.
    parent_state = (
        app._loop_state if own_approvals == len(app.pending_approvals) else app._root_loop_state()
    )
    return {
        "provider": provider,
        "model": model,
        "loop_state": "approval" if own_approvals else _child_state_label(child),
        "session_id": f"{root[:8]}{colon}{child_id}",
        "spinner_active": False,
        "budget_label": budget_label,
        "worktree_label": _child_worktree_label(child),
        "parent_state": parent_state,
        "delivery_tool_policy": viewed_delivery_policy(app.loop, handle if isinstance(handle, str) else ""),
        "cwd": cwd if type(cwd) is str and cwd else None,
        "context_warning": f"main: {context_warning}" if context_warning else None,
    }


def status_toolbar(app: Any, terminal_width: int | None = None) -> list[tuple[str, str]]:
    """Build the status footer and pad it to the composer's content width."""
    terminal_width = terminal_width or get_app().output.get_size().columns
    width = composer_content_width(terminal_width)
    if app._remote_view is not None:
        state = app._remote_view
        text = f"remote · {state.host} · {state.session_id[:8]}"
        if state.disconnected:
            text += " · disconnected"
        return [("class:status-bar", text.ljust(width)[:width])]
    if notice := app.status_notice:
        # A short reply to the user's own command; it may cover the notices below briefly.
        return [("class:status-bar", notice.ljust(width)[:width])]
    if process_update_monitor(zeta.__file__ or "").current is not None:
        text = "zeta updated · /restart"
        if app.restart_pending:
            text = "restart pending · " + text
        return [("class:status-bar", text.ljust(width)[:width])]
    if process := app._proxy_status_text():
        return [("class:status-bar", process.ljust(width)[:width])]
    if voice := app.voice_status():
        return [("class:status-bar", voice.ljust(width)[:width])]
    transcript = app._viewed_transcript()
    status = format_status(
        **viewed_session_status(app),
        width=width,
        spinner_frame=app._spinner_frame,
        vim_state=vim_state_label(app.vim_mode),
        decisions_count=app.decisions_count,
        decisions_elsewhere=app.decisions_elsewhere_count,
        decisions_fyi=app.decisions_fyi_count,
        decisions_error=app.decisions_error,
        decisions_staged=app.decisions_staged_count,
        main_active=app.main_activity_pending,
        transcript_search=(
            transcript.search_query if transcript.search_active else None
        ),
        transcript_match=transcript.search_status(),
        transcript_position=transcript.position_indicator(),
        approval_mode=(
            app._approval_policy.default.value if app._approval_policy is not None else None
        ),
    )
    fragments = status_formatted_text(status)
    if app.restart_pending:
        fragments.insert(0, ("class:status-bar", "restart pending · "))
    status_width = cell_len(status.plain) + (18 if app.restart_pending else 0)
    if status_width < width:
        fragments.append(("class:status-bar", " " * (width - status_width)))
    return fragments


def format_watch_card(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format the viewed owner's durable per-watch status without leaking results."""
    blocked = [
        (row.get("watch_id"), row.get("state"), WATCH_STATUS_HINTS[row["state"]])
        for row in rows
        if isinstance(row.get("state"), str) and row["state"] in WATCH_STATUS_HINTS
    ]
    if not blocked:
        return ""
    watch_id, state, hint = blocked[0]
    label = f"watch {watch_id[:8]}" if isinstance(watch_id, str) and watch_id else "watch"
    extra = f" (+{len(blocked) - 1} more)" if len(blocked) > 1 else ""
    return f"  {label} · {state} · {hint}{extra}"


def full_screen_content(
    transcript: AnyContainer,
    composer_rows: Sequence[AnyContainer],
    footer: AnyContainer,
    todo_widget: TodoWidget,
    *,
    agent_navigation: AgentNavigation | None = None,
    on_scroll_up: Callable[[], None],
    on_scroll_down: Callable[[], None],
    status_window: AnyContainer | None = None,
    status_active: Callable[[], bool] | None = None,
    tasks_window: AnyContainer | None = None,
    tasks_active: Callable[[], bool] | None = None,
    decisions_window: AnyContainer | None = None,
    decisions_active: Callable[[], bool] | None = None,
    telemetry_window: AnyContainer | None = None,
    telemetry_active: Callable[[], bool] | None = None,
    finder_window: AnyContainer | None = None,
    finder_active: Callable[[], bool] | None = None,
    queued_messages: Callable[[], Sequence[str]] = tuple,
    watch_card_rows: Callable[[], Sequence[Mapping[str, Any]]] = tuple,
    decisions_answer_window: AnyContainer | None = None,
    overlay_field_windows: Sequence[AnyContainer] = (),
    picker_card: PickerCardControl | None = None,
    modal: AnyContainer | None = None,
    resume_rows: AnyContainer | None = None,
) -> FloatContainer:
    """Transcript over composer chrome, with the command menu floating above it."""

    todo_panel = ConditionalContainer(
        Window(
            content=todo_widget,
            height=Dimension(min=0, max=VISIBLE_ROWS + TODO_PAD_BOTTOM + 1),
        ),
        Condition(lambda: todo_widget.visible),
    )

    def agent_list_fits() -> bool:
        if agent_navigation is None or not agent_navigation.list_visible:
            return False
        output_size = get_app().output.get_size()
        required_rows = agent_navigation.list_height + 4
        if picker_card is not None:
            # An open picker owns the keys: the list gives way to its rows.
            required_rows += picker_card.min_rows()
        if todo_widget.visible:
            todo_height = todo_panel.preferred_height(
                output_size.columns, output_size.rows
            ).preferred
            # Leave one extra row so HSplit does not squeeze the visible todo.
            required_rows += todo_height + 1
        if output_size.rows < required_rows:
            if agent_navigation.list_focused():
                agent_navigation.focus_composer()
            return False
        return True

    list_panel = (
        ConditionalContainer(
            agent_navigation.list_window,
            Condition(agent_list_fits),
        )
        if agent_navigation is not None
        else None
    )
    spacer = Window(height=1, char=" ")
    footer = to_container(footer)
    if isinstance(footer, Window):
        footer.width = Dimension(weight=1)
    footer = _InsetSplit(
        [
            Window(width=COMPOSER_CONTENT_PADDING, char=" "),
            footer,
            Window(width=COMPOSER_CONTENT_PADDING, char=" "),
        ]
    )

    def composer_budget() -> int:
        if picker_card is None or not picker_card.min_rows():
            return 0
        # Reserve the padded input before the picker claims its minimum.
        return rows_left_for_picker_and_composer()

    composer = ComposerPadding(HSplit(list(composer_rows)), reserved_rows=composer_budget)
    padded_composer_rows = [composer] if composer_rows else []

    def viewed_queue() -> QueuedPanel:
        return queued_panel(agent_navigation, queued_messages())

    queued_rows = ConditionalContainer(
        Window(
            FormattedTextControl(
                lambda: queued_lines(
                    viewed_queue(), get_app().output.get_size().columns
                )
            ),
            dont_extend_height=True,
        ),
        Condition(lambda: bool(viewed_queue().messages or viewed_queue().main_waiting)),
    )
    def viewed_watch_card() -> str:
        return format_watch_card(watch_card_rows())

    watch_card = ConditionalContainer(
        Window(FormattedTextControl(viewed_watch_card), height=1, style="class:status-bar"),
        Condition(lambda: bool(viewed_watch_card())),
    )
    bottom_rows = [spacer, todo_panel, queued_rows, watch_card]
    if resume_rows is not None:
        # Directly above the composer: the first screen offers recent sessions.
        bottom_rows.append(resume_rows)
    picker_row: AnyContainer | None = None

    def rows_left_for_picker_and_composer() -> int:
        size = get_app().output.get_size()
        others = sum(
            row.preferred_height(size.columns, size.rows).min
            for row in [*content_rows, *bottom_rows]
            if row is not bottom and row is not picker_row and row is not composer
        )
        return size.rows - others

    if picker_card is not None:

        def picker_height(card: PickerCardControl = picker_card) -> Dimension:
            # Keep the split's total minimum within the terminal height.
            requested = card.min_rows()
            if not requested:
                return Dimension(min=0)
            size = get_app().output.get_size()
            available = rows_left_for_picker_and_composer()
            if composer_rows:
                available -= composer.preferred_height(size.columns, size.rows).min
            return Dimension(min=max(0, min(requested, available)))

        # Above the composer, where the picker's keys act.
        picker_row = _InsetSplit(
            [
                Window(width=CONTENT_MARGIN, char=" "),
                Window(picker_card, height=picker_height, dont_extend_height=True),
                Window(width=CONTENT_MARGIN, char=" "),
            ]
        )
        bottom_rows.append(picker_row)
    bottom_rows.extend(padded_composer_rows)
    if list_panel is not None:
        bottom_rows.append(list_panel)
    bottom_rows.append(footer)
    bottom = WheelRouter(
        HSplit(bottom_rows),
        on_scroll_up=on_scroll_up,
        on_scroll_down=on_scroll_down,
    )
    transcript_content = TranscriptMargins(
        [
            Window(width=CONTENT_MARGIN, char=" "),
            transcript,
            Window(width=CONTENT_MARGIN, char=" "),
        ],
        dimmed=lambda: any(
            active is not None and active()
            for active in (status_active, tasks_active, decisions_active, telemetry_active, finder_active)
        ),
    )
    content_rows = [transcript_content, bottom]
    if decisions_answer_window is not None:
        # A zero-height home in the layout so the hidden answer buffer is
        # focusable; the panel itself renders the visible answer line.
        content_rows.append(decisions_answer_window)
    content = HSplit(content_rows)
    if agent_navigation is not None:
        agent_navigation.bind_transcript_layout(content, transcript)
    floats = [command_menu_float(composer.menu_top)]
    if status_window is not None and status_active is not None:
        floats.append(status_card_float(status_window, status_active))
    if tasks_window is not None and tasks_active is not None:
        floats.append(status_card_float(tasks_window, tasks_active))
    if decisions_window is not None and decisions_active is not None:
        floats.append(status_card_float(decisions_window, decisions_active))
    if telemetry_window is not None and telemetry_active is not None:
        floats.append(status_card_float(telemetry_window, telemetry_active))
    if finder_window is not None and finder_active is not None:
        if overlay_field_windows:
            finder_window = HSplit([to_container(finder_window), *overlay_field_windows])
        floats.append(finder_float(finder_window, finder_active))
    if modal is not None:
        floats.append(Float(content=modal, z_index=10))
    return FloatContainer(content, floats=floats)
