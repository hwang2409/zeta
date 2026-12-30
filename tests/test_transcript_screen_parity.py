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


@pytest.mark.parametrize('size', [(80, 24), (120, 40), (200, 50)])
def test_streaming_tail_trim_keeps_older_rows(size):
    views = [View(widget, widget.window(), size) for widget in (TranscriptWidget(), FullTranscript())]
    for view in views:
        view.widget.append(Text('older transcript row'))
        view.presenter.append_assistant('\n'.join(f'stream line {n}' for n in range(size[1] + 5)))
    _pair(views, 'long streaming tail')
    for view in views:
        view.presenter.append_assistant('\n' * (size[1] + 1))
    _pair(views, 'blank stream suffix')
    for view in views:
        view.presenter.append_assistant('check https://example.test/path/' + 'a' * 300)
    _pair(views, 'wrapped hyperlink')
    for view in views:
        view.presenter.append_assistant('\n' + 'wide 界🙂 e\u0301\tcolumns: ' * 120 + '\nend')
    _pair(views, 'wide tabs across wrap boundaries')


def test_ambiguous_leading_blank_uses_full_frame(monkeypatch):
    size = (80, 24)
    widget = TranscriptWidget()
    views = [View(w, w.window(), size) for w in (widget, FullTranscript())]
    for view in views:
        view.widget.append_blank()
        view.presenter.append_assistant('stream line\n' * 22 + 'last line')
    calls = []
    project = widget._parsed_projection

    def track_full_frame(width):
        calls.append(width)
        return project(width)

    # test-contract: seam observe the fallback on the ambiguous frame
    monkeypatch.setattr(widget, '_parsed_projection', track_full_frame)
    rows = _pair(views, 'blank exactly at the top of a full viewport')
    # test-contract: seam verify an unproven tail uses the full projection
    assert calls == [80]
    assert not rows[0].strip() and rows[-1].strip() == 'last line'


def test_incremental_ascii_prose_matches_full_wrap():
    rng = Random(2604)
    size = (80, 24)
    views = [View(widget, widget.window(), size) for widget in (TranscriptWidget(), FullTranscript())]
    for i in range(25):
        delta = ''.join(rng.choice(' abcd') for _ in range(330))
        for view in views:
            view.presenter.append_assistant(delta)
        _pair(views, f'incremental ASCII wrap {i}')


_STREAM_PARAGRAPH = (
    '## notes: café, 界🙂 and e\u0301\n'
    'The queue drains once the reader is ready. See https://example.test/guide?mode=fast '
    'for **details**, or try `status` first. A second reader can verify the result.\n\n'
)


_CJK = '这是一个普通的中文段落，可以继续补充例子。'
_UNBROKEN_STREAMS = [
    pytest.param(_CJK, 80, id='cjk'),
    pytest.param(_CJK + ' zetaWrap' + _CJK + ' ready ', 80, id='mixed-cjk-ascii'),
    pytest.param('短文\u3000', 80, id='ideographic-space'),
    pytest.param('j6a+CO0/Fb=7', 80, id='unbroken-token'),
    pytest.param('界語🙂界語', 61, id='wide-odd-width'),
    pytest.param('界語🙂界語', 79, id='wide-near-80'),
]


@pytest.mark.parametrize('pattern,width', [
    pytest.param(_STREAM_PARAGRAPH, 80, id='paragraphs'),
    pytest.param(_STREAM_PARAGRAPH.replace('\n', ' '), 80, id='one-paragraph'),
    *_UNBROKEN_STREAMS,
])
def test_streaming_delta_wrap_work_matches_stream_clip(pattern, width, monkeypatch):
    widget = TranscriptWidget()
    view = View(widget, widget.window(), (width, 24))
    reference = StreamingText(theme.BODY, palette_role='body')
    console = Console(file=StringIO(), width=width)
    value = (pattern * (20_000 // len(pattern) + 1))[:20_000]
    wrapped_rows = 0
    wrap = Text.wrap

    def count_wrapped_rows(self, *args, **kwargs):
        nonlocal wrapped_rows
        rows = wrap(self, *args, **kwargs)
        wrapped_rows += len(rows)
        return rows

    # test-contract: seam count real Rich wrapping work, including the eager path
    monkeypatch.setattr(Text, 'wrap', count_wrapped_rows)
    for offset in range(0, 20_000, 20):
        view.presenter.append_assistant(value[offset:offset + 20])
        wrapped_rows = 0
        view.paint()
        painted = wrapped_rows
        reference.append(value[offset:offset + 20])
        wrapped_rows = 0
        _, visible = reference.tail_with_offset(console, width, widget._viewport_height)
        clip = wrapped_rows
        # A paint wraps what the bounded stream clip wraps, then prints its
        # visible rows once: no eager fallback and no other per-delta work.
        assert painted == clip + len(visible), f'{offset + 20} chars: painted {painted}, clip {clip}'
        assert painted <= 4 * (widget._viewport_height + 2), f'{offset + 20} chars: painted {painted} rows'


def test_whitespace_fold_then_append_matches_full_projection():
    views = [View(widget, widget.window(), (80, 24)) for widget in (TranscriptWidget(), FullTranscript())]
    for delta in ('head\n' + ' ' * 160 + 'abc' + ' ' * 240, 'end'):
        for view in views:
            view.presenter.append_assistant(delta)
        _pair(views, f'whitespace fold then {delta[-3:]!r}')


@pytest.mark.parametrize('stream', ['append_assistant', 'append_thinking'])
def test_long_stream_matches_full_projection(stream):
    size = (80, 24)
    views = [View(widget, widget.window(), size) for widget in (TranscriptWidget(), FullTranscript())]
    append = [getattr(view.presenter, stream) for view in views]
    rng = Random(2604)
    text = _STREAM_PARAGRAPH * 40 + _STREAM_PARAGRAPH.replace('\n', ' ') * 50
    text += '\tlate tab after a wrapped cut\n\nCheck https://example.test/a?x=1.'
    offset = 0
    while offset < len(text):
        end = offset + rng.randint(1, 420)
        for send in append:
            send(text[offset:end])
        _pair(views, f'{stream}: delta ending at {end}')
        offset = end

    for width, height in [(61, 28), (120, 40), size]:
        for view in views:
            view.app.output.size = Size(rows=height, columns=width)
        _pair(views, f'{stream}: resize to {width}x{height}')

    for delta in ('more', '\x1b[31m control text', '\nlast row 界🙂'):
        for send in append:
            send(delta)
        _pair(views, f'{stream}: fallback after control text')



def test_long_ascii_fold_gains_unicode_and_link():
    size = (61, 24)
    views = [View(widget, widget.window(), size) for widget in (TranscriptWidget(), FullTranscript())]
    for i, delta in enumerate(('abcd' * 600, 'http', 's://example.test/a', '界 e\u0301', '\nlast row')):
        for view in views:
            view.presenter.append_assistant(delta)
        _pair(views, f'folded ASCII gains context: delta {i}')


@pytest.mark.parametrize('pattern,width', _UNBROKEN_STREAMS)
def test_folded_stream_matches_full_projection(pattern, width):
    size = (width, 24)
    views = [View(widget, widget.window(), size) for widget in (TranscriptWidget(), FullTranscript())]
    text = (pattern * (20_000 // len(pattern) + 1))[:20_000]
    rng = Random(2604)
    offset = 0
    while offset < len(text):
        end = offset + rng.randint(1, 420)
        for view in views:
            view.presenter.append_assistant(text[offset:end])
        _pair(views, f'folded stream ending at {end}')
        offset = end

    for delta in ('❤', '\ufe0f', '\u200d', '🙂', ' e\u0301', '\nshort final line'):
        for view in views:
            view.presenter.append_assistant(delta)
        _pair(views, f'folded stream gains {delta!r}')
