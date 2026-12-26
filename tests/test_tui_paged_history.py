from pathlib import Path

from prompt_toolkit.document import Document
from rich.panel import Panel
from rich.text import Text

from zeta.tui.session_prompt_history import SessionPromptHistory
from zeta.tui.transcript.paged_history import PagedTranscriptHistory
from zeta.tui.transcript.streaming_text import StreamingText


def test_prompt_owner_keeps_only_two_pages_and_exact_draft() -> None:
    owner = SessionPromptHistory()
    path = Path("session")
    owner.bind(path)
    owner.append(path, "a")
    assert owner.older(path, Document("draft", cursor_position=2)) == Document(
        "a", cursor_position=1
    )
    for _index in range(300):
        owner.append(path, "x")
    assert len(owner.pages) <= 2
    owner.clear()
    assert owner.pages == ()


def test_a_one_mib_live_card_closes_its_segment_by_bytes() -> None:
    streamed = StreamingText("", palette_role="body")
    streamed.append("x" * (1 << 20))
    for big in (Panel(Text("x" * (1 << 20))), streamed):
        pager = PagedTranscriptHistory(None)
        for entry_id, value in (("live:1", Text("a")), ("live:2", big), ("live:3", Text("b"))):
            pager.append_live(entry_id, value, position=0)
        # Counted by its repr (about 40 bytes), the card would share its segment.
        assert [len(d.page.units) for d in pager.descriptors] == [1, 1, 1], (
            f"{type(big).__name__}: segment rows {[len(d.page.units) for d in pager.descriptors]}"
        )
