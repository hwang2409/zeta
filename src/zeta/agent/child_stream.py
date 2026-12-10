"""Process-local child output and durable transcript notifications."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..protocol.types import StreamEvent, StreamEventType, TextContent

# Keep only the tail while an assistant message is in flight. The complete
# message is read from history after the turn commits.
_MAX_TEXT = 16_384
_text: dict[Path, str] = {}
# Call ids that began to run in the child's current turn; a call without one still waits.
_started: dict[Path, frozenset[str]] = {}
_sinks: list[Callable[[str, StreamEvent, str], None]] = []
_commit_sinks: list[Callable[[str, Path], None]] = []


def live_child_text(path: Path) -> str:
    return _text.get(path, "")


def started_child_calls(path: Path) -> frozenset[str]:
    return _started.get(path, frozenset())


def subscribe_child_stream(sink: Callable[[str, StreamEvent, str], None]) -> Callable[[], None]:
    _sinks.append(sink)

    def unsubscribe() -> None:
        if sink in _sinks:
            _sinks.remove(sink)

    return unsubscribe


def subscribe_child_transcript_commits(
    sink: Callable[[str, Path], None],
) -> Callable[[], None]:
    """Notify readers when a child turn's input or reply has reached durable history."""
    _commit_sinks.append(sink)

    def unsubscribe() -> None:
        if sink in _commit_sinks:
            _commit_sinks.remove(sink)

    return unsubscribe


class ChildStream:
    def __init__(self, path: str, run_id: str | None) -> None:
        self._path = Path(path).absolute()
        self._run_id = run_id

    def observe(self, event: StreamEvent) -> None:
        run_id = self._run_id
        if run_id is None:
            return
        kind = event.type
        delta = ""
        if kind is StreamEventType.MESSAGE_UPDATE:
            if isinstance(event.content, TextContent):
                delta = event.content.text
            elif event.content is None:
                delta = event.delta or ""
            if not delta:
                return
            _text[self._path] = (live_child_text(self._path) + delta)[-_MAX_TEXT:]
        elif kind in {StreamEventType.MESSAGE_END, StreamEventType.ASSISTANT_RESET}:
            if _text.pop(self._path, None) is None:
                return
        elif kind is StreamEventType.TOOL_EXECUTION_START:
            if event.tool_call is None:
                return
            _started[self._path] = started_child_calls(self._path) | {event.tool_call.id}
        elif kind in {StreamEventType.TURN_START, StreamEventType.TURN_END}:
            _started.pop(self._path, None)
            # A turn starts after its prompt is durable, so the tail can show it before the reply.
            for committed in tuple(_commit_sinks):
                committed(run_id, self._path)
            return
        else:
            return
        for sink in tuple(_sinks):
            sink(run_id, event, delta)

    def close(self) -> None:
        _started.pop(self._path, None)
        if self._path in _text:
            self.observe(StreamEvent(StreamEventType.ASSISTANT_RESET))
