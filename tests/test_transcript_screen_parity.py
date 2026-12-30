"""Paint both transcript projections with prompt_toolkit and send real input."""

from contextlib import ExitStack
from io import StringIO
from random import Random
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import Application
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.input import DummyInput
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from tests.support.base_transcript import BaseTranscript
from tests.support.full_transcript import FullTranscript
from zeta.core.store import ConversationStore
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult
from zeta.tui import agent_card, theme, transcript
from zeta.tui.cards import agent
from zeta.tui.cards.base import Fold
from zeta.tui.key_bindings import build_key_bindings
from zeta.tui.slash_handlers import remote
from zeta.tui.transcript.streaming_text import StreamingText
from zeta.tui.transcript.transcript import TranscriptWidget
from zeta.tui.transcript.transcript_presenter import TranscriptPresenter


class Terminal(DummyOutput):
    def __init__(self, width, height):
        self.size = Size(rows=height, columns=width)

    def get_size(self):
        return self.size


class View:
    def __init__(self, widget, container, size):
        self.widget = widget
        bindings = build_key_bindings(
            on_interrupt=lambda: None, on_exit=lambda: None,
            on_history_previous=lambda _: None, on_history_next=lambda _: None,
            on_toggle_agent=widget.toggle_fold_in_view,
            on_page_up=widget.page_up, on_page_down=widget.page_down,
        )
        self.app = Application(
            layout=Layout(container), full_screen=True, input=DummyInput(),
            output=Terminal(*size), key_bindings=bindings,
        )
        self.app.timeoutlen = None
        self.presenter = TranscriptPresenter(widget, Console(file=StringIO()), lambda: True, widget.append)

    def paint(self):
        with set_app(self.app):
            self.app.render_counter += 1
            self.app.renderer.render(self.app, self.app.layout)
            self.app.layout.update_parents_relations()
        screen = self.app.renderer.last_rendered_screen
        size = self.app.output.get_size()
        assert screen is not None
        return tuple(
            tuple((row[x].char, row[x].style, escapes.get(x, '')) for x in range(size.columns))
            for y in range(size.rows)
            for row, escapes in [(screen.data_buffer[y], screen.zero_width_escapes[y])]
        )

    def mouse(self, x, y, action):
        handler = self.app.renderer.mouse_handlers.mouse_handlers[y][x]
        with set_app(self.app):
            return handler(MouseEvent(Point(x, y), action, MouseButton.UNKNOWN, frozenset()))

    def key(self, *keys):
        with set_app(self.app):
            for key in keys:
                self.app.key_processor.feed(KeyPress(key))
            self.app.key_processor.process_keys()


def _pair(views, phase):
    actual, full = (view.paint() for view in views)
    for y, (actual_row, full_row) in enumerate(zip(actual, full, strict=True)):
        assert actual_row == full_row, f'{phase}: row {y} differs (glyphs, styles or escapes)'
    return [''.join(char or '\0' for char, _, _ in row) for row in full]


def _fold(label, opened=False):
    return Fold(label, Text(label), Text(f'{label}\nopen {label}'), opened)


def _fixture(view, seed, children, history):
    rng = Random(seed)
    w, p = view.widget, view.presenter
    for i in range(history):
        w.append(Text(f'history {i}: ' + '界🙂 café e\u0301 ' * rng.randint(1, 65)))
        if rng.choice((False, True)):
            w.append_blank()
    for i in range(children):
        call = ToolCall(f'agent-{i}', 'agent', {'description': f'worker {i:02d}'})
        p.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False)
        if rng.choice((False, True)):
            w.toggle_fold(w._units[-1])
    cell = ToolCall('cell', 'code', {'script': 'print("cell source")'})
    nested = ToolCall('cell:code:1', 'bash', {'command': 'echo nested receipt'})
    for call, result in (
        (cell, ToolResult('cell', 'done', structured_content={'code_mode': {
            'version': 1, 'state': 'completed', 'output_bytes': 4,
            'calls': [{'id': nested.id, 'name': 'bash', 'summary': 'nested', 'state': 'completed'}],
        }})),
        (nested, ToolResult(nested.id, 'nested output', structured_content={'exit_code': 0})),
    ):
        p.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False)
        p.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result), aborted=False)


def _point(rows, text):
    y = next(y for y, row in enumerate(rows) if text in row)
    return rows[y].index(text), y


@pytest.mark.parametrize('size', [(80, 24), (120, 40), (200, 50)])
@pytest.mark.parametrize('surface', ['root', 'remote', 'child'])
@pytest.mark.parametrize('seed,children,history,virtual', [
    pytest.param(2604, 0, 42, False, id='full-0-children'),
    pytest.param(1807, 11, 42, False, id='full-11-children'),
    pytest.param(43, 30, 29, False, id='full-30-children'),
    pytest.param(43, 30, 42, True, id='shared-virtual-30-children'),
])
def test_random_transcript_screen_parity(size, seed, children, history, virtual, surface, tmp_path, monkeypatch):
    monkeypatch.setattr(agent, 'time', SimpleNamespace(monotonic=lambda: 20.0))
    with ExitStack() as cleanup:
        views = []
        for cls in (TranscriptWidget, FullTranscript):
            if surface == 'child':
                store = ConversationStore(tmp_path / cls.__name__)
                cleanup.callback(store.close)
                monkeypatch.setattr(transcript, 'TranscriptWidget', cls)
                nav = agent_card.AgentNavigation(store)
                widget, container = nav.transcript_control.transcript, nav.view_container
            elif surface == 'remote':
                monkeypatch.setattr(remote, 'TranscriptWidget', cls)
                state = remote.RemoteViewState.create(SimpleNamespace(console=Console(file=StringIO())), 'host', 'id', 'name')
                widget, container = state.transcript, state.container
            else:
                widget = cls()
                container = widget.window()
            view = View(widget, container, size)
            _fixture(view, seed, children, history)
            views.append(view)
            # test-contract: seam ensure both sides take the advertised projection
            assert widget._uses_virtual_history() is virtual

        # The nested receipt is the lowest visible fold. The real chord must
        # toggle its parent, not the receipt or an offscreen agent card.
        before = _pair(views, 'code receipt at bottom')
        for view in views:
            view.key(Keys.ControlX, Keys.ControlO)
        after = _pair(views, 'keyboard code-cell fold')
        assert before != after
        assert any('print("cell source")' in row for row in after)

        for view in views:
            view.widget.append(_fold('click this card'))
            view.widget.append_blank()
            view.widget.append(Text('plain row'))
            view.presenter.append_assistant('stream start: 界 and café')
            # test-contract: seam live additions must not bypass the full oracle
            assert view.widget._uses_virtual_history() is virtual
        rows = _pair(views, 'live tail at bottom')
        point = _point(rows, 'click this card')
        plain = _point(rows, 'plain row')
        for view in views:
            assert view.mouse(0, plain[1] - 1, MouseEventType.MOUSE_UP) is NotImplemented
            assert view.mouse(*plain, MouseEventType.MOUSE_UP) is NotImplemented
            # Move live rows beneath the painted header without repainting.
            view.presenter.append_assistant('\nstream grew\nwide: 界🙂')
            assert view.mouse(*point, MouseEventType.MOUSE_UP) is None
        assert any('open click this card' in row for row in _pair(views, 'mouse fold after stream growth'))

        for view in views:
            view.key(Keys.PageUp)
        mid = _pair(views, 'keyboard page up')
        for view in views:
            assert not view.widget.follow_tail
            view.mouse(0, size[1] // 2, MouseEventType.SCROLL_UP)
        assert _pair(views, 'mouse wheel up') != mid
        for view in views:
            view.widget.scroll_to_top()
        assert any('history 0:' in row for row in _pair(views, 'top'))
        for view in views:
            view.mouse(0, size[1] // 2, MouseEventType.SCROLL_DOWN)
            view.key(Keys.PageDown)
        _pair(views, 'mouse wheel down and keyboard page down')
        for view in views:
            view.widget.scroll_to_bottom()
        _pair(views, 'return to bottom')


_STREAM_PARAGRAPH = (
    '## notes: café, 界🙂 and e\u0301\n'
    'The queue drains once the reader is ready. See https://example.test/guide?mode=fast '
    'for **details**, or try `status` first. A second reader can verify the result.\n\n'
)
_CJK = '这是一个普通的中文段落，可以继续补充例子。'
_LIVE_STREAMS = [
    # (id, presenter method, text for a viewport of height h)
    ('newline-led-blank-at-top', 'append_assistant', lambda h: (
        '\n' + ''.join(f'short line {i}\n' for i in range(300)) + '\n' + 'y\n' * (h - 2) + 'end'
    )),
    ('blank-separators', 'append_assistant', lambda h: ''.join(
        f'paragraph {i} opens\nparagraph {i} closes\n\n' for i in range(120)
    )),
    ('trailing-newlines', 'append_assistant', lambda h: (
        ''.join(f'row {i}\n' for i in range(80)) + '\n' * (h + 1) + 'after the blank run\n'
    )),
    ('cjk-unspaced', 'append_assistant', lambda h: _CJK * 150 + ' zetaWrap' + _CJK * 20),
    ('ideographic-space', 'append_assistant', lambda h: '短文\u3000' * 1500),
    ('unbroken-token-20k', 'append_assistant', lambda h: ('j6a+CO0/Fb=7' * 1700)[:20_000]),
    ('punctuated-prose', 'append_assistant', lambda h: (
        _STREAM_PARAGRAPH * 20 + _STREAM_PARAGRAPH.replace('\n', ' ') * 20
    )),
    ('punctuated-thinking', 'append_thinking', lambda h: _STREAM_PARAGRAPH * 30),
    ('rich-fold-probe', 'append_assistant', lambda h: (
        'head\n' + ' ' * 160 + 'abc' + ' ' * 240 + 'end' + 'abcd' * 600
        + 'https://example.test/a 界 e\u0301 ❤\ufe0f\u200d🙂\nlast row'
    )),
    ('tabs', 'append_assistant', lambda h: (
        '\n' + 'wide 界🙂 e\u0301\tcolumns: ' * 120 + '\n\tlate tab after a wrapped cut\nend'
    )),
    ('urls', 'append_assistant', lambda h: (
        'check https://example.test/path/' + 'a' * 300 + ' then https://example.test/a?x=1.\n'
    ) * 12),
]


@pytest.mark.parametrize('size', [(80, 24), (200, 50)])
@pytest.mark.parametrize('name,method,text', _LIVE_STREAMS, ids=[s[0] for s in _LIVE_STREAMS])
def test_live_stream_paints_base_bounded_clip(name, method, text, size, monkeypatch):
    """Each delta paints base's bounded clip: same screen, no full projection."""

    monkeypatch.setattr(agent, 'time', SimpleNamespace(monotonic=lambda: 20.0))
    widget = TranscriptWidget()
    views = [View(w, w.window(), size) for w in (widget, BaseTranscript())]
    call = ToolCall('agent-live', 'agent', {'description': 'active worker'})
    for view in views:
        view.widget.append(Text('older transcript row'))
        # An active card above the stream must not move it off base's route.
        view.presenter.handle_tool_event(
            StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False
        )
    _pair(views, f'{name}: before the stream')
    full_frames = []
    assemble = widget._assembled_projection

    def track_full_frame(width):
        full_frames.append(width)
        return assemble(width)

    wrapped_rows = 0
    wrap = Text.wrap

    def count_wrapped_rows(self, *args, **kwargs):
        nonlocal wrapped_rows
        rows = wrap(self, *args, **kwargs)
        wrapped_rows += len(rows)
        return rows

    # test-contract: seam observe full-projection formatting on the live widget
    monkeypatch.setattr(widget, '_assembled_projection', track_full_frame)
    # test-contract: seam count real Rich wrapping work per painted delta
    monkeypatch.setattr(Text, 'wrap', count_wrapped_rows)
    reference = StreamingText(theme.BODY, palette_role='body')
    console = Console(file=StringIO(), width=size[0])
    value = text(size[1])
    rng = Random(2604)
    offset = 0
    while offset < len(value):
        end = min(len(value), offset + rng.randint(1, max(2, len(value) // 100)))
        delta = value[offset:end]
        offset = end
        getattr(views[0].presenter, method)(delta)
        wrapped_rows = 0
        views[0].paint()
        painted = wrapped_rows
        reference.append(delta)
        wrapped_rows = 0
        _, visible = reference.tail_with_offset(console, size[0], widget._viewport_height)
        clip = wrapped_rows
        assert not full_frames, f'{name} {size} at {end}: live stream reached the full projection'
        assert painted == clip + len(visible), f'{name} {size} at {end}: painted {painted}, clip {clip}'
        getattr(views[1].presenter, method)(delta)
        _pair(views, f'{name} {size}: delta ending at {end}')
