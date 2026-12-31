"""Transcript cards keep model-only text and idle counters out of the TUI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from io import StringIO

import pytest
from rich.console import Console
from rich.text import Text

from zeta.core.agent_progress import remove_live_agent_lifecycle
from zeta.core.store import ConversationStore
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult
from zeta.tui.cards.agent import AgentCard
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event

HINT = "hint: this blocked your turn for 91s; start it with run_background and end your turn; its exit wakes you"
HANDLE = "86e3d775a40b42ceaa76ca571e27ff1b:2"


def _plain(renderable: object) -> str:
    output = StringIO()
    Console(file=output, width=100, force_terminal=False).print(renderable)
    return output.getvalue()


def _opened(renderable: object) -> object:
    """The full card a click on a folded line shows."""
    return renderable.full if isinstance(renderable, Fold) else renderable


def _bash(command: str, stdout: str, stderr: str, exit_code: int, *, hint: str = "") -> StreamEvent:
    # The bash tool's result shape: labeled streams, then the model hint line.
    call = ToolCall("bash-1", "bash", {"command": command})
    content = f"stdout:\n{stdout}\nstderr:\n{stderr}" + (f"\n{hint}" if hint else "")
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            content,
            is_error=exit_code != 0,
            structured_content={"stdout": stdout, "stderr": stderr, "exit_code": exit_code},
        ),
    )


def test_bash_card_keeps_exit_on_header_and_hides_the_model_hint() -> None:
    event = _bash("sleep 90", "done\n", "", 0, hint=HINT)
    assert _plain(render_event(event)).strip() == "⏺ bash sleep 90 · exit 0"
    plain = _plain(_opened(render_event(event)))
    assert "bash sleep 90 · exit 0" in plain
    assert "done" in plain
    assert "hint:" not in plain
    assert "stderr:" not in plain
    # The model still reads the hint.
    assert event.tool_result is not None and event.tool_result.content.endswith(HINT)


def test_bash_card_keeps_failures_and_real_stderr_hints_visible() -> None:
    plain = _plain(render_event(_bash("git init", "", "boom\nhint: use git switch\n", 1, hint=HINT)))
    assert "bash git init · exit 1" in plain
    assert "stderr:" in plain
    assert "boom" in plain
    assert "hint: use git switch" in plain
    assert "run_background" not in plain
    # A stderr that ends in a hint line without a newline is real output, not the model hint.
    plain = _plain(_opened(render_event(_bash("git init", "", "hint: use git switch", 0))))
    assert "stderr:" in plain and "hint: use git switch" in plain


def test_running_agent_header_shows_only_meaningful_counters() -> None:
    call = ToolCall("agent-1", "agent", {"prompt": "inspect", "description": "inspect repo"})
    fresh = _plain(AgentCard.render_progress(call, "", elapsed_seconds=3.0, turns_used=0, depth=1))
    assert "inspect repo · 3.0s · running" in fresh
    nested = _plain(AgentCard.render_progress(call, "", elapsed_seconds=3.0, turns_used=2, depth=2))
    assert "inspect repo · 2 turns · 3.0s · depth 2 · running" in nested


@pytest.mark.parametrize(("age", "shown"), [(timedelta(seconds=1), False), (timedelta(minutes=5), True)])
def test_agent_card_shows_progress_age_only_when_stale(tmp_path, age: timedelta, shown: bool) -> None:
    progress_at = (datetime.now(UTC) - age).isoformat()
    with ConversationStore(tmp_path) as parent:
        child = ConversationStore(parent.session_dir / "agents", session_id="1")
        card = AgentCard(ToolCall("agent-1", "agent", {"prompt": "inspect", "description": "inspect"}))
        try:
            child.start_agent_lifecycle(
                handle=f"{parent.session_id}:1", started_at=progress_at,
                depth=1, agent_type="worker", description="inspect", model="offline",
            )
            card.set_child_session_path(str(child.session_dir))
            plain = _plain(card.current())
            source = card.transcript_source
            assert source is not None
            # Without a changing age line, a live card must still repaint so its elapsed time ticks.
            assert card.apply_transcript_snapshot(source.refresh(recursive=True))
            assert card.apply_transcript_snapshot(source.refresh(recursive=True))
        finally:
            card.release_transcript_source()
            remove_live_agent_lifecycle(child.agent_lifecycle_path)
            child.close()
    assert ("last progress" in plain) is shown


def test_child_question_card_hides_the_reply_prefix_instruction() -> None:
    plain = _plain(render_event(StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "child_question",
            "child_instance_id": HANDLE,
            "question_id": "q-7f2a",
            "question": "Wait for the writer?",
            "options": ["wait", "return"],
        },
    )))
    assert "Wait for the writer?" in plain
    assert "1. wait" in plain and "2. return" in plain
    assert "agent_send" not in plain
    assert "Re q-7f2a" not in plain


def test_cancel_card_is_one_line_unless_it_failed() -> None:
    def cancel(content: str, structured: dict[str, object], is_error: bool, **arguments: str) -> str:
        call = ToolCall("cancel-1", "agent_cancel", {"handle": HANDLE, **arguments})
        result = ToolResult(call.id, content, is_error=is_error, structured_content=structured)
        return _plain(render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result)))

    done = cancel("agent cancellation confirmed", {"handle": HANDLE, "status": "cancellation_confirmed"}, False)
    assert done.strip().startswith("⏺ cancel → ")
    assert done.strip().endswith("· canceled")
    assert len(done.strip().splitlines()) == 1
    reasoned = cancel(
        "agent cancellation confirmed", {"handle": HANDLE, "status": "cancellation_confirmed"}, False,
        reason="no_longer_needed",
    )
    assert reasoned.strip().endswith("· canceled · no longer needed"), "the card shows the reason the parent gave"
    failed = cancel("agent error: unknown child handle", {}, True)
    assert "cancel → " in failed and "error" in failed
    assert "unknown child handle" in failed


def test_agent_card_update_counts_turns_incrementally_without_rescanning_prior_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = ToolCall("agent-turns", "agent", {"prompt": "inspect", "description": "inspect"})

    varied_updates = [
        "starting",
        "worker: turn 1: reading files",
        "no turn number here",
        "worker: turn 2: running checks",
        "return 99",
        "turn 99x",
        "worker: TURN 5: multi\nturn 3: lower",
        "worker: turn",
        "   ",
        "",
        "  8: split across updates",
        "prefix turn   ",
        "10 turn",
        "12: chained split",
        "still running",
    ]
    varied_card = AgentCard(call)
    seen: list[str] = []
    for chunk in varied_updates:
        seen.append(chunk)
        panel = varied_card.update(Text(chunk))
        expected = AgentCard._turns_from_content("\n".join(seen))
        assert varied_card._turns == expected
        assert panel is not None
    # Collapsed progress still reflects the latest step in _output.
    assert "still running" in _plain(varied_card._progress())

    scanned_bytes = 0
    original_turns_from_content = AgentCard._turns_from_content.__func__

    def counting_turns(cls: type[AgentCard], content: str) -> int:
        nonlocal scanned_bytes
        scanned_bytes += len(content)
        return original_turns_from_content(cls, content)

    # test-contract: complexity the turn scan must be linear in output; no public counter of scanned bytes exists
    monkeypatch.setattr(AgentCard, "_turns_from_content", classmethod(counting_turns))

    card = AgentCard(call)
    updates = [
        f"worker: turn {1 + index // 10}: tool: bash step-{index}"
        for index in range(200)
    ]
    for line in updates:
        card.update(Text(line))

    expected_turns = original_turns_from_content(AgentCard, "\n".join(updates))
    total_input_bytes = sum(len(line) for line in updates)
    assert card._turns == expected_turns
    assert scanned_bytes <= total_input_bytes
