"""Keep blank screen rows from looking like content cell (0, 0)."""

from collections.abc import Callable
from contextvars import ContextVar

from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import UIControl
from prompt_toolkit.layout.dimension import AnyDimension
from prompt_toolkit.layout.mouse_handlers import MouseHandler, MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType

# prompt_toolkit constructs a new MouseEvent during translation. Carry the
# mapped-release check across that synchronous dispatch, not on the event.
_mapped_release = ContextVar("mapped_transcript_release", default=False)


class _TranscriptMouseHandlers(MouseHandlers):
    def __init__(self, handlers: MouseHandlers, window: Window) -> None:
        self.mouse_handlers = handlers.mouse_handlers
        self._window = window

    def set_mouse_handler_for_range(
        self, x_min: int, x_max: int, y_min: int, y_max: int, handler: MouseHandler
    ) -> None:
        frame = self._window.render_info
        assert frame is not None

        def dispatch(event: MouseEvent):
            if event.event_type is MouseEventType.MOUSE_UP:
                x, y = event.position
                row = frame.visible_line_to_row_col.get(y - y_min)
                first = frame._rowcol_to_yx.get(row) if row is not None else None
                # Transcript rows don't wrap or scroll horizontally. If the row
                # has no cell at or before x, Window would invent a content
                # position (or clamp y to a different row). Ignore that release.
                if first is None or first[1] > x:
                    return NotImplemented
                token = _mapped_release.set(True)
                try:
                    return handler(event)
                finally:
                    _mapped_release.reset(token)
            return handler(event)

        super().set_mouse_handler_for_range(x_min, x_max, y_min, y_max, dispatch)


class TranscriptWindow(Window):
    """Build every transcript surface with the same paint and input mapping."""

    def __init__(
        self,
        control: UIControl,
        *,
        get_vertical_scroll: Callable[[Window], int],
        height: AnyDimension | None = None,
    ) -> None:
        super().__init__(
            control, height=height, wrap_lines=False, get_vertical_scroll=get_vertical_scroll
        )

    @staticmethod
    def is_mapped_release() -> bool:
        return _mapped_release.get()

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
            screen, _TranscriptMouseHandlers(mouse_handlers, self), write_position,
            parent_style, erase_bg, z_index,
        )
