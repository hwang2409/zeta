from __future__ import annotations

from contextlib import ExitStack
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.fake_backend import FakeBackend
from zeta.core.checkpoints import ConversationEntry
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import tool_end
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.skills import SkillCatalog
from zeta.tui import theme
from zeta.tui.checkpoints import render_replayed_message
from zeta.tui.render import NotificationDisposition, render_event
from zeta.tui.transcript import TranscriptPresenter, TranscriptWidget
from zeta.tui.transcript.paged_history import TUIHistoryUnit
from zeta.tui.transcript.transcript import _ToolUnit

HANDLE = "86e3d775a40b42ceaa76ca571e27ff1b:159"
DESCRIPTION = "durable-write planner"
QUESTION_ID = "q-7f2a"


def _render(
    event: StreamEvent,
    width: int,
    *,
    markers: dict[str, dict[str, object]] | None = None,
) -> str:
    return _render_sequence([event], width, markers=markers)


def _render_sequence(
    events: list[StreamEvent],
    width: int,
    *,
    markers: dict[str, dict[str, object]] | None = None,
) -> str:
    transcript = TranscriptWidget()
    output = StringIO()
    console = Console(
        file=output,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        theme=theme.RICH_THEME,
    )
    presenter = TranscriptPresenter(
        transcript,
        console,
        lambda: True,
        transcript.append,
        lambda: markers or {},
    )
    for event in events:
        if event.tool_call is not None and event.tool_result is not None:
            presenter.replay_tool_result(event)
        else:
            presenter.print_unit(presenter.render_event(event))
    return Text.from_ansi(transcript.render(width)).plain


def _tool_result_event(
    name: str,
    arguments: dict[str, object],
    content: str,
    structured_content: dict[str, object],
    *,
    is_error: bool = False,
) -> StreamEvent:
    call = ToolCall(f"{name}-1", name, arguments)
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            content,
            is_error=is_error,
            structured_content=structured_content,
        ),
    )


def _agent_send(message: str, *, handle: str = HANDLE) -> StreamEvent:
    call = ToolCall(
        "send-1",
        "agent_send",
        {"child_instance_id": handle, "message": message},
    )
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            f"queued a follow-up for {handle}; a running child receives it after "
            "its current tool call, before its next model call",
            structured_content={"child_instance_id": handle},
        ),
    )


def _markers() -> dict[str, dict[str, object]]:
    return {
        HANDLE: {
            "description": DESCRIPTION,
            "tool_call": {"arguments": {"model": "gpt-5.6-luna"}},
            "agent_type": "planner",
        }
    }


@pytest.mark.parametrize("width", [80, 160])
def test_agent_send_card_names_target_and_wraps_message(width: int) -> None:
    message = " ".join(f"message-word-{index}" for index in range(18))

    output = _render(_agent_send(message), width, markers=_markers())

    assert DESCRIPTION in output
    assert ":159" in output
    assert all(word in output for word in message.split())
    assert "queued" in output
    assert HANDLE not in output
    assert "a running child receives it" not in output


@pytest.mark.parametrize("width", [80, 160])
def test_agent_send_to_unknown_handle_falls_back_to_short_handle(width: int) -> None:
    unknown = "86e3d775a40b42ceaa76ca571e27ff1b:160:1"

    output = _render(_agent_send("check the shutdown path", handle=unknown), width)

    assert "child :160:1" in output
    assert unknown not in output


@pytest.mark.parametrize("width", [80, 160])
def test_ask_parent_round_trip_is_readable_in_parent_and_child_views(
    width: int,
) -> None:
    question = (
        "Should cancellation wait for the writer or return after ownership transfer?"
    )
    options = ["wait for writer", "return after transfer"]
    ask_call = ToolCall(
        "ask-1", "ask_parent", {"question": question, "options": options}
    )
    child_call = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ask_call,
        tool_result=ToolResult(
            ask_call.id,
            f"question sent (id {QUESTION_ID})",
            structured_content={"question_id": QUESTION_ID},
        ),
    )
    parent_question = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "child_question",
            "child_instance_id": HANDLE,
            "question_id": QUESTION_ID,
            "question": question,
            "options": options,
        },
    )
    answer = _agent_send(f"Re {QUESTION_ID}: wait for the writer")
    delivered = StreamEvent(
        StreamEventType.CHILD_MESSAGE_DELIVERED,
        data={"agent_instance_id": HANDLE, "preview": f"Re {QUESTION_ID}: wait for the writer"},
    )
    child_output = _render(child_call, width)
    parent_output = _render(parent_question, width, markers=_markers())
    answer_output = _render(answer, width, markers=_markers())
    delivered_output = _render(delivered, width)

    assert question in child_output
    assert all(option in child_output for option in options)
    assert QUESTION_ID in child_output
    assert "sent" in child_output
    assert DESCRIPTION in parent_output
    assert ":159" in parent_output
    assert question in parent_output
    assert all(option in parent_output for option in options)
    # The reply-prefix instruction is for the model, not the user.
    assert f'"Re {QUESTION_ID}: "' not in parent_output
    assert "answer to" in answer_output
    assert QUESTION_ID in answer_output
    assert "answer to" in delivered_output
    assert QUESTION_ID in delivered_output


@pytest.mark.parametrize("message", [
    f"re {QUESTION_ID}: approved", f"Re {QUESTION_ID}:approved",
    f"Re  {QUESTION_ID}: approved",
])
def test_agent_send_card_does_not_label_invalid_answer_prefix(message: str) -> None:
    assert "answer to" not in _render(_agent_send(message), 80)


@pytest.mark.parametrize("width", [80, 160])
def test_long_agent_message_is_bounded(width: int) -> None:
    message = "\n".join(f"line {index}" for index in range(200))

    output = _render(_agent_send(message), width, markers=_markers())

    assert "line 0" in output
    assert "line 14" in output
    assert "line 15" not in output
    assert "… +185 lines" in output


@pytest.mark.parametrize("width", [80, 160])
def test_agent_notifications_show_identity_verdict_and_summary(width: int) -> None:
    summary = "the shutdown path preserves writer ownership until close completes"
    idle_report = "waiting for the parent to choose the storage cutover window"
    failure_reason = "child transcript ended before the required review completed"
    completion = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "agent_completion",
            "child_instance_id": HANDLE,
            "description": DESCRIPTION,
            "status": "completed",
            "text": "done",
            "summary": summary,
            "verdict": "merge-ready",
            "stats": {"elapsed": 42.1, "turns_used": 3},
        },
    )
    failed = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "agent_completion",
            "child_instance_id": HANDLE,
            "description": DESCRIPTION,
            "status": "error",
            "text": failure_reason,
            "stats": {
                "elapsed": 4.2,
                "turns_used": 1,
                "error": True,
                "canceled": False,
            },
        },
    )
    idle = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "child_idle",
            "child_instance_id": HANDLE,
            "description": DESCRIPTION,
            "status": "child_idle",
            "text": idle_report,
        },
    )

    completion_output = _render(completion, width, markers=_markers())
    failed_output = _render(failed, width, markers=_markers())
    idle_output = _render(idle, width, markers=_markers())

    assert all(
        value in completion_output
        for value in (DESCRIPTION, ":159", "completed", "3 turns", summary)
    )
    assert "verdict: merge-ready" in completion_output
    assert all(
        value in failed_output
        for value in (DESCRIPTION, ":159", "failed", failure_reason)
    )
    assert "reason:" in failed_output
    assert all(
        value in idle_output
        for value in (DESCRIPTION, ":159", "idle", idle_report)
    )
    assert "{" not in completion_output + failed_output + idle_output


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "child_suspended", "display_only": True},
        {"kind": "child_suspended"},  # older live payload without the flag
        {"kind": "child_recovered", "display_only": True},
        {"kind": "child_question_withdrawn", "question_id": QUESTION_ID},
        {"kind": "agent_completion", "display_only": True, "model": "offline"},
        {"kind": "child_question", "display_only": True, "question_id": QUESTION_ID},
        {"kind": "child_hold", "display_only": True, "reason": "rate_limit", "until": "noon"},
        {"display_only": True},  # legacy completion with no kind
    ],
    ids=["suspended", "legacy-suspended", "recovered", "withdrawn", "completion", "question", "hold", "legacy-completion"],
)
def test_non_waking_child_notification_leaves_no_scrollback_unit(
    payload: dict[str, object],
) -> None:
    before = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={"kind": "harness_notice", "text": "before"})
    after = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={"kind": "harness_notice", "text": "after"})
    notice = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
        "child_instance_id": HANDLE, "description": DESCRIPTION,
        "text": "non-waking receipt", "status": "completed", **payload,
    })

    actual = _render_sequence([before, notice, after], 100)
    assert actual == _render_sequence([before, after], 100), "non-waking notice added to scrollback"
    entry = ConversationEntry(1, "receipt", None, "main", "notification", notice.data)
    row, = _history_entry_rows(entry, {}, fidelity=True)
    assert row["id"] == entry.id
    expected = dict(notice.data)
    if payload.get("kind", "agent_completion") == "agent_completion":
        expected.setdefault("model", None)
    assert row["notification"] == expected
    assert row["content"] == [{"type": "text", "text": "non-waking receipt"}]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"kind": "child_hold", "reason": "rate_limit", "until": "noon"}, "rate limit until noon"),
        ({"kind": "harness_notice"}, "notification text"),
        ({"kind": "project_inbox"}, "notification text"),
        ({"kind": "project_inbox_health", "state": "healthy"}, "project inbox healthy"),
        ({"kind": "project_registry_busy"}, "notification text"),
        ({"kind": "task_exited", "task_id": "t1", "exit_code": 0}, "task t1 exited (0)"),
        ({"kind": "task_exited", "task_id": "t1", "background_phase": "session_shutdown"}, "background tasks killed on session exit: t1"),
        ({"kind": "agent_completion", "background_owner": "background_macro"}, f"{DESCRIPTION} · completed"),
    ],
)
def test_waking_hold_and_non_subagent_notices_still_render(
    payload: dict[str, object], expected: str,
) -> None:
    notice = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
        "child_instance_id": HANDLE, "description": DESCRIPTION,
        "text": "notification text", "status": "completed", **payload,
    })

    assert expected in _render(notice, 100)


CHILD_PATH = Path("/sessions/root/agents/159")


def _agent_card(
    child_messages: list[dict[str, object]] | None, *, full_screen: bool = True
) -> tuple[TranscriptWidget, TranscriptPresenter, StringIO]:
    """A background agent card as the live TUI shows it.

    ``child_messages`` None is a card replayed from history, which has no tail.
    """
    transcript = TranscriptWidget()
    scrollback = StringIO()
    console = Console(
        file=scrollback, width=120, force_terminal=True, color_system="truecolor",
        theme=theme.RICH_THEME,
    )
    presenter = TranscriptPresenter(
        transcript, console, lambda: full_screen,
        transcript.append if full_screen else console.print, _markers,
    )
    call = ToolCall("spawn-1", "agent", {"prompt": "reply", "description": DESCRIPTION})
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    if child_messages is None:
        presenter.replay_tool_start(start)
    else:
        presenter.handle_tool_event(start, aborted=False)
        presenter.handle_tool_event(StreamEvent(
            StreamEventType.TOOL_EXECUTION_END, tool_call=call,
            tool_result=ToolResult(call.id, "running", structured_content={
                "status": "running", "child_session_path": str(CHILD_PATH),
            }),
        ), aborted=False)
        _show_child_tail(presenter, child_messages)
    return transcript, presenter, scrollback


def _card_unit(presenter: TranscriptPresenter) -> _ToolUnit:
    return presenter.transcript._tools.get((None, "spawn-1")) or presenter._tool_region_units[(None, "spawn-1")]


def _show_child_tail(presenter: TranscriptPresenter, child_messages: list[dict[str, object]]) -> None:
    from zeta.tui.cards.agent_sync import AgentTailSnapshot, AgentTranscriptTreeSnapshot

    unit = _card_unit(presenter)
    ids = tuple(f"m{index}" for index in range(len(child_messages)))
    unit.card.apply_transcript_snapshot(AgentTranscriptTreeSnapshot(
        CHILD_PATH, ((CHILD_PATH, AgentTailSnapshot(ids, tuple(zip(ids, child_messages)))),)
    ))
    unit.refresh()
    presenter.transcript._bump_revision()


def _print_completion(presenter: TranscriptPresenter, completion: dict[str, object]) -> None:
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "agent_completion", "child_instance_id": HANDLE, "description": DESCRIPTION,
            "child_session_path": str(CHILD_PATH), "stats": {"elapsed": 0.8, "turns_used": 1},
            **completion,
        },
    )
    projected = presenter.project_agent_notification(event)
    assert projected is not None and not isinstance(projected, NotificationDisposition)
    presenter.print_unit(projected, blank_before=True)


def _completion_below_card(
    completion: dict[str, object],
    child_messages: list[dict[str, object]] | None,
    width: int = 120,
) -> str:
    transcript, presenter, _ = _agent_card(child_messages)
    _print_completion(presenter, completion)
    return Text.from_ansi(transcript.render(width)).plain


def _said(role: str, text: str) -> dict[str, object]:
    return {"role": role, "content": [{"type": "text", "text": text}]}


def test_completion_is_one_line_when_its_agent_card_shows_the_reply() -> None:
    output = _completion_below_card(
        {"status": "completed", "text": "the sky is blue today."},
        [_said("user", "Reply with exactly: the sky is blue today."),
         _said("assistant", "the sky is blue today.")],
    )

    assert output.count("the sky is blue today.") == 2  # the prompt and the card's reply
    assert f"⏺ complete ← {DESCRIPTION} :159 · completed · 1 turn · 0.8s" in output


def test_completion_keeps_a_reply_the_agent_card_clips() -> None:
    reply = "the sky is blue today " * 8
    output = _completion_below_card(
        {"status": "completed", "text": reply.strip()},
        [_said("assistant", reply.strip())],
        width=80,
    )

    assert "│ complete ←" in output
    assert all(word in output.split("complete ←")[1] for word in reply.split())


def test_explicit_finish_completion_shows_its_summary() -> None:
    summary = "checks passed on head abc123; " + "no blocking findings " * 10
    finish = ToolCall("finish-1", "finish", {"status": "done", "summary": summary, "verdict": "pass"})
    output = _completion_below_card(
        {"status": "completed", "text": "done", "report_status": "done",
         "summary": summary, "verdict": "pass"},
        [_said("assistant", "done"),
         {"role": "assistant", "content": [{"type": "tool_use", "tool_call": finish.to_dict()}]}],
    )

    completion = output.split("complete ←")[1]
    assert "verdict: pass" in completion
    assert all(word in completion for word in summary.split())


def test_completion_after_a_resume_while_running_shows_the_reply() -> None:
    output = _completion_below_card(
        {"status": "completed", "text": "the sky is blue today."}, None
    )

    assert "the sky is blue today." in output.split("complete ←")[1]


REPLY = "the sky is blue today."
ONE_LINE = f"⏺ complete ← {DESCRIPTION} :159 · completed · 1 turn · 0.8s"


def test_completion_shows_the_reply_again_when_a_follow_up_pushes_it_off_the_card() -> None:
    transcript, presenter, _ = _agent_card([_said("user", "go"), _said("assistant", REPLY)])
    _print_completion(presenter, {"status": "completed", "text": REPLY})
    assert ONE_LINE in Text.from_ansi(transcript.render(120)).plain

    # an agent_send follow-up: the card's tail now ends with the second reply
    _show_child_tail(presenter, [
        _said("user", "go"), _said("assistant", REPLY), _said("user", "list 25 items"),
        _said("assistant", "\n".join(f"item {index}" for index in range(25))),
    ])
    output = Text.from_ansi(transcript.render(120)).plain

    assert REPLY in output.split("complete ←")[1]


def test_completion_shows_the_reply_again_when_a_narrower_card_clips_it() -> None:
    reply = "RESULT " + "x" * 90 + " END"
    transcript, presenter, _ = _agent_card([_said("assistant", reply)])
    transcript.create_content(120, 40)  # the screen is 120 cells wide when the completion arrives
    _print_completion(presenter, {"status": "completed", "text": reply})
    assert "│ complete ←" not in Text.from_ansi(transcript.render(120)).plain

    output = Text.from_ansi(transcript.render(80)).plain

    assert "END" in output.split("complete ←")[1]


def test_completion_follows_the_fold_of_its_agent_card() -> None:
    transcript, presenter, _ = _agent_card([_said("assistant", REPLY)])
    _print_completion(presenter, {"status": "completed", "text": REPLY})
    unit = _card_unit(presenter)

    assert unit.toggle()
    transcript._bump_revision()
    folded = Text.from_ansi(transcript.render(120)).plain
    assert unit.toggle()
    transcript._bump_revision()
    unfolded = Text.from_ansi(transcript.render(120)).plain

    assert REPLY in folded.split("complete ←")[1]
    assert ONE_LINE in unfolded and unfolded.count(REPLY) == 1


def test_scrollback_completion_keeps_its_box() -> None:
    _, presenter, scrollback = _agent_card([_said("assistant", REPLY)], full_screen=False)
    _print_completion(presenter, {"status": "completed", "text": REPLY})

    output = Text.from_ansi(scrollback.getvalue()).plain

    assert REPLY in output.split("complete ←")[1]


def test_scrollback_completion_keeps_its_box_while_the_transcript_holds_the_card() -> None:
    # A full-screen prompt that ended leaves its cards in the transcript; scrollback prints once.
    transcript, presenter, scrollback = _agent_card([_said("assistant", REPLY)])
    presenter._full_screen_active = lambda: False
    presenter._print_callback = presenter.console.print
    assert transcript.card_units_for(str(CHILD_PATH))

    _print_completion(presenter, {"status": "completed", "text": REPLY})

    assert REPLY in Text.from_ansi(scrollback.getvalue()).plain.split("complete ←")[1]


def test_completion_shows_the_reply_again_when_its_history_card_is_dropped() -> None:
    transcript, presenter, _ = _agent_card(None)
    transcript.set_tool_child_session_path((None, "spawn-1"), str(CHILD_PATH))
    _show_child_tail(presenter, [_said("assistant", REPLY)])
    transcript.finish_tool((None, "spawn-1"), Text("done"))  # a history card is finished, so it can drop
    for index in range(3):
        transcript.append(Text(f"parent work {index}"))
    _print_completion(presenter, {"status": "completed", "text": REPLY})
    assert ONE_LINE in Text.from_ansi(transcript.render(120)).plain

    transcript.drop_older_than([TUIHistoryUnit("parent-work-2", transcript._units[-3].value)])

    assert REPLY in Text.from_ansi(transcript.render(120)).plain.split("complete ←")[1]
    assert not transcript.card_units_for(str(CHILD_PATH))


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        pytest.param(
            {"status": "error", "text": "the sky is blue today.",
             "stats": {"elapsed": 0.8, "turns_used": 1, "error": True, "canceled": False}},
            ["reason: the sky is blue today."], id="failed",
        ),
        pytest.param(
            {"status": "turn_limit", "text": "the sky is blue today.", "verdict": "inconclusive",
             "handoff_path": "/tmp/turn-limit-handoff.md"},
            ["verdict: inconclusive", "the sky is blue today.", "handoff: /tmp/turn-limit-handoff.md"],
            id="turn-limit",
        ),
    ],
)
def test_unfinished_completions_keep_their_box(
    completion: dict[str, object], expected: list[str]
) -> None:
    output = _completion_below_card(completion, [_said("assistant", "the sky is blue today.")])

    box = output.split("complete ←")[1]
    assert all(value in box for value in expected)


@pytest.mark.parametrize("width", [80, 160])
def test_completion_summary_is_bounded(width: int) -> None:
    summary = "\n".join(f"summary line {index}" for index in range(200))
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "agent_completion",
            "child_instance_id": HANDLE,
            "description": DESCRIPTION,
            "status": "completed",
            "text": "done",
            "summary": summary,
            "verdict": "pass",
        },
    )

    output = _render(event, width, markers=_markers())

    assert "summary: summary line 0" in output
    assert "summary line 13" in output
    assert "summary line 14" not in output
    assert "… +186 lines" in output


@pytest.mark.parametrize(
    ("elapsed", "expected_elapsed"),
    [(1.0, "1.0s"), (60.0, "1m00s"), (3600.0, "1h00m")],
)
def test_completion_stats_match_scrollback_and_agent_card(elapsed: float, expected_elapsed: str) -> None:
    payload = {
        "description": "worker",
        "status": "completed",
        "text": "done",
        "stats": {"elapsed": elapsed, "turns_used": 1},
    }
    scrollback = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={**payload, "background_owner": "background_macro"},
        )
    )
    card = _render(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={**payload, "kind": "agent_completion", "child_instance_id": HANDLE},
        ),
        120,
        markers=_markers(),
    )

    assert scrollback is not None
    expected_text = f"1 turn · {expected_elapsed}"
    assert scrollback.plain.count(expected_text) == 1
    assert card.count(expected_text) == 1
    assert "1 turns" not in scrollback.plain + card


@pytest.mark.parametrize("status", [1, None])
def test_completion_with_malformed_status_is_unavailable_in_both_paths(status: object) -> None:
    payload = {
        "description": "worker",
        "status": status,
        "text": "done",
        "stats": {"elapsed": 1.0, "turns_used": 1},
    }
    scrollback = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={**payload, "background_owner": "background_macro"},
        )
    )
    card = _render(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={**payload, "kind": "agent_completion", "child_instance_id": HANDLE},
        ),
        120,
        markers=_markers(),
    )

    assert scrollback is not None
    assert scrollback.plain == "background agent notification unavailable"
    assert "background agent notification unavailable" in card


def test_completion_status_stat_conflict_fails_closed_in_both_paths() -> None:
    payload = {
        "description": "worker",
        "status": "completed",
        "text": "done",
        "stats": {"elapsed": 1.0, "turns_used": 1, "error": True, "canceled": False},
    }
    scrollback = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={**payload, "background_owner": "background_macro"},
        )
    )
    card = _render(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={**payload, "kind": "agent_completion", "child_instance_id": HANDLE},
        ),
        120,
        markers=_markers(),
    )

    assert scrollback is not None
    assert "failed" in scrollback.plain
    assert "conflicting completion" in scrollback.plain
    assert "failed" in card
    assert "conflicting completion state" in card


@pytest.mark.parametrize("width", [80, 160])
def test_completion_without_handle_uses_description(width: int) -> None:
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "agent_completion",
            "description": "legacy worker",
            "status": "completed",
            "text": "done",
        },
    )

    output = _render(event, width)

    assert "complete ← legacy worker · completed" in output
    assert "done" in output
    assert "unavailable" not in output


@pytest.mark.parametrize("width", [80, 160])
def test_agent_control_cards_render_named_structured_rows(width: int) -> None:
    nested_handle = f"{HANDLE}:1"
    spawn_start = StreamEvent(
        StreamEventType.TOOL_EXECUTION_START,
        tool_call=ToolCall(
            "agent-start",
            "agent",
            {
                "description": "storage worker",
                "agent_type": "general",
                "model": "gpt-5.6-luna",
            },
        ),
    )
    spawn = _tool_result_event(
        "agent",
        {
            "description": "storage worker",
            "agent_type": "general",
            "model": "gpt-5.6-luna",
        },
        "agent completed",
        {
            "child_instance_id": HANDLE,
            "description": "storage worker",
            "agent_type": "general",
            "status": "completed",
            "turns_used": 2,
            "depth": 1,
        },
    )
    status = _tool_result_event(
        "agent_status",
        {},
        "raw child status serialization",
        {
            "children": [
                {
                    "handle": HANDLE,
                    "description": DESCRIPTION,
                    "agent_type": "planner",
                    "state": "running",
                    "started_at": "2026-11-06T10:00:00+00:00",
                    "finished_at": None,
                    "elapsed": 2.5,
                    "turns_used": 1,
                    "tool_calls": 1,
                    "current_step": "thinking",
                    "depth": 1,
                    "cwd": "/repo",
                },
                {
                    "handle": "root:160",
                    "description": "shutdown reviewer",
                    "agent_type": "reviewer",
                    "model": "claude-sonnet-5",
                    "state": "idle",
                },
                {
                    "handle": nested_handle,
                    "description": "nested verifier",
                    "agent_type": "worker",
                    "model": "gpt-5.6-luna",
                    "state": "failed",
                    "reason": "lost: owner process exited",
                },
            ],
            "total": 42,
            "truncated": True,
            "next_offset": 10,
            "finished_omitted": 4,
        },
    )
    output = _tool_result_event(
        "agent_output",
        {"handle": nested_handle, "offset": 0},
        "assistant: nested verification passed",
        {
            "handle": nested_handle,
            "offset": 0,
            "total": 37,
            "truncated": False,
        },
    )
    cancel = _tool_result_event(
        "agent_cancel",
        {"handle": nested_handle},
        f"agent cancellation confirmed: {nested_handle}",
        {"handle": nested_handle, "status": "cancellation_confirmed"},
    )
    non_owner_cancel = _tool_result_event(
        "agent_cancel",
        {"handle": nested_handle},
        "agent error: unknown child handle",
        {},
        is_error=True,
    )

    spawn_start_output = _render(spawn_start, width)
    spawn_output = _render(spawn, width)
    controls_output = _render_sequence(
        [spawn, status, output, cancel, non_owner_cancel], width
    )

    assert all(
        value in spawn_start_output
        for value in ("storage worker", "general", "gpt-5.6-luna", "running")
    )
    assert all(
        value in spawn_output
        for value in (
            "storage worker",
            "general",
            "gpt-5.6-luna",
            ":159",
            "completed",
        )
    )
    assert all(
        value in controls_output
        for value in (
            f"{DESCRIPTION} :159 · planner · gpt-5.6-luna · running",
            "showing 3 of 42 · next offset 10 · 4 finished omitted",
            "shutdown reviewer :160 · reviewer · claude-sonnet-5 · idle",
            "nested verifier :159:1 · worker · gpt-5.6-luna · failed",
            "lost: owner",
            "process exited",
            "output ← nested verifier :159:1",
            "page 1-37 of 37",
            "assistant: nested verification passed",
            "cancel → nested verifier :159:1",
            "canceled",
            "unknown child handle",
        )
    )
    assert "raw child status serialization" not in controls_output
    assert "{'children'" not in controls_output


@pytest.mark.parametrize("width", [80, 160])
@pytest.mark.parametrize("retry_state", ["retrying", "stopped"])
def test_recursive_agent_card_renders_nested_send_and_question_readably(
    width: int, retry_state: str,
) -> None:
    from zeta.tui.cards.agent_sync import (
        AgentTailSnapshot,
        AgentTranscriptTreeSnapshot,
    )

    root = Path("/sessions/root/agents/159")
    worker_path = root / "agents" / "1"
    worker_handle = f"{HANDLE}:1"
    worker_name = "nested verifier"
    first_line = "First line: inspect the writer ownership handoff."
    second_line = (
        "Second line: preserve the full decision rationale and report the exact "
        "failing assertion."
    )
    read = ToolCall("read-file", "read", {"path": "README.md"})
    spawn = ToolCall(
        "spawn-worker",
        "agent",
        {
            "prompt": "verify the ownership handoff",
            "description": worker_name,
            "agent_type": "worker",
        },
    )
    send = ToolCall(
        "send-worker",
        "agent_send",
        {
            "child_instance_id": worker_handle,
            "message": f"{first_line}\n{second_line}",
        },
    )
    next_retry = "2026-11-27T06:00:05+00:00"
    snapshot = AgentTranscriptTreeSnapshot(
        root,
        (
            (
                root,
                AgentTailSnapshot(
                    (
                        "read",
                        "read-result",
                        "spawn",
                        "spawn-result",
                        "send",
                        "send-result",
                    ),
                    (
                        (
                            "read",
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "tool_use", "tool_call": read.to_dict()}
                                ],
                            },
                        ),
                        (
                            "read-result",
                            {
                                "role": "tool_result",
                                "content": [{"type": "text", "text": "contents"}],
                                "tool_result": {
                                    "tool_call_id": read.id,
                                    "content": "contents",
                                },
                            },
                        ),
                        (
                            "spawn",
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "tool_use", "tool_call": spawn.to_dict()}
                                ],
                            },
                        ),
                        (
                            "spawn-result",
                            {
                                "role": "tool_result",
                                "content": [{"type": "text", "text": "started"}],
                                "tool_result": {
                                    "tool_call_id": spawn.id,
                                    "content": "started",
                                    "structured_content": {
                                        "child_instance_id": worker_handle,
                                        "child_session_path": str(worker_path),
                                        "description": worker_name,
                                        "agent_type": "worker",
                                    },
                                },
                            },
                        ),
                        (
                            "send",
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "tool_use", "tool_call": send.to_dict()}
                                ],
                            },
                        ),
                        (
                            "send-result",
                            {
                                "role": "tool_result",
                                "content": [{"type": "text", "text": "queued"}],
                                "tool_result": {
                                    "tool_call_id": send.id,
                                    "content": "queued a follow-up",
                                    "structured_content": {
                                        "child_instance_id": worker_handle
                                    },
                                },
                            },
                        ),
                    ),
                ),
            ),
            (
                worker_path,
                AgentTailSnapshot((), ()),
            ),
        ),
        (
            {"handle": HANDLE, "state": "running"},
            {
                "handle": worker_handle, "state": "suspended",
                "suspension_reason": "provider_unavailable", "retry_state": retry_state,
                **({"next_retry_at": next_retry} if retry_state == "retrying" else {}),
            },
        ),
    )
    transcript = TranscriptWidget()
    console = Console(
        file=StringIO(),
        width=width,
        force_terminal=True,
        color_system="truecolor",
        theme=theme.RICH_THEME,
    )
    presenter = TranscriptPresenter(
        transcript,
        console,
        lambda: True,
        transcript.append,
    )
    lead = ToolCall(
        "lead",
        "agent",
        {"prompt": "run the lane", "description": "storage lead"},
    )
    presenter.replay_tool_start(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=lead)
    )
    transcript.set_tool_child_session_path(lead.id, str(root))
    lead_unit = transcript._tools[(None, lead.id)]
    question = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "child_question",
            "child_instance_id": worker_handle,
            "description": "child question",
            "agent_description": worker_name,
            "question_id": "q-nested-1234567890",
            "question": (
                "May I change the durable record format, or must I preserve backward "
                "readability?"
            ),
            "options": ["preserve format", "bump format epoch"],
        },
    )
    # Live delivery can publish the durable question before the recursive card refresh.
    presenter.print_unit(presenter.render_event(question))
    assert lead_unit.card.apply_transcript_snapshot(snapshot) is True
    lead_unit.refresh()

    output = Text.from_ansi(transcript.render(width)).plain

    assert "tool: read path=README.md" in output
    if retry_state == "retrying":
        assert "suspended: provider unavailable, retrying" in output
        assert next_retry in output
    else:
        assert "suspended: provider unavailable, retry stopped" in output
        assert next_retry not in output
    assert "read: done" in output
    assert f"send → {worker_name} :159:1 · queued" in output
    assert first_line in output
    assert all(word in output for word in second_line.split())
    assert HANDLE not in output
    assert f"ask ← {worker_name} :159:1 · pending" in output
    assert "May I change the durable record format" in output
    assert "preserve backward" in output
    assert "readability?" in output
    assert presenter._agent_identities._identities[worker_handle].description == "child"


@pytest.mark.parametrize("width", [80, 160])
def test_replayed_question_uses_description_from_stored_payload(
    tmp_path: Path, width: int
) -> None:
    store = ConversationStore(tmp_path, session_id="stored-question")
    store._append_row(
        "notification",
        {
            "origin": "notification",
            "kind": "child_question",
            "child_instance_id": f"{HANDLE}:1",
            "question_id": QUESTION_ID,
            "question": "Does the replay keep my name?",
            "description": "child question",
            "agent_description": "nested verifier",
            "status": "pending",
            "text": "stored child question",
        },
    )
    store.close()
    reopened = ConversationStore(tmp_path, session_id="stored-question")
    entry = reopened.agent_notifications()[0]

    output = _render(
        StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=entry.data), width
    )

    assert "ask ← nested verifier :159:1 · pending" in output
    assert "Does the replay keep my name?" in output
    reopened.close()


@pytest.mark.parametrize("width", [80, 160])
@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            " ".join(f"long-word-{index}" for index in range(500)),
            id="long-single-line",
        ),
        pytest.param(
            "\n".join(f"message line {index}" for index in range(80)),
            id="multiline",
        ),
    ],
)
def test_recursive_agent_send_is_bounded_after_wrapping(
    width: int, message: str
) -> None:
    from zeta.tui.cards.agent import MAX_TAIL_LINES, AgentCard
    from zeta.tui.cards.agent_sync import (
        AgentTailSnapshot,
        AgentTranscriptTreeSnapshot,
    )

    root = Path("/sessions/root/agents/159")
    send = ToolCall(
        "send-worker",
        "agent_send",
        {"child_instance_id": f"{HANDLE}:1", "message": message},
    )
    latest_message = "LATEST MESSAGE MUST STAY VISIBLE"
    latest = ToolCall(
        "send-worker-latest",
        "agent_send",
        {"child_instance_id": f"{HANDLE}:1", "message": latest_message},
    )
    snapshot = AgentTranscriptTreeSnapshot(
        root,
        (
            (
                root,
                AgentTailSnapshot(
                    ("send", "send-result", "latest", "latest-result"),
                    (
                        (
                            "send",
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "tool_use", "tool_call": send.to_dict()}
                                ],
                            },
                        ),
                        (
                            "send-result",
                            {
                                "role": "tool_result",
                                "content": [{"type": "text", "text": "queued"}],
                                "tool_result": {
                                    "tool_call_id": send.id,
                                    "content": "queued a follow-up",
                                    "structured_content": {
                                        "child_instance_id": f"{HANDLE}:1"
                                    },
                                },
                            },
                        ),
                        (
                            "latest",
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "tool_use", "tool_call": latest.to_dict()}
                                ],
                            },
                        ),
                        (
                            "latest-result",
                            {
                                "role": "tool_result",
                                "content": [{"type": "text", "text": "queued"}],
                                "tool_result": {
                                    "tool_call_id": latest.id,
                                    "content": "queued a follow-up",
                                    "structured_content": {
                                        "child_instance_id": f"{HANDLE}:1"
                                    },
                                },
                            },
                        ),
                    ),
                ),
            ),
        ),
    )
    panel = AgentCard._expanded_panel(
        Text("storage lead"),
        AgentCard._tail_lines(snapshot, root, MAX_TAIL_LINES),
    )
    output = StringIO()
    Console(
        file=output,
        width=width,
        force_terminal=False,
        color_system=None,
    ).print(panel)
    rendered_lines = output.getvalue().splitlines()

    # Two panel borders and one card header sit outside the tail budget.
    assert len(rendered_lines) <= MAX_TAIL_LINES + 3
    assert latest_message in output.getvalue()
    assert "… +" in rendered_lines[2]


def test_unknown_identity_snapshot_is_cached_until_observed() -> None:
    from zeta.tui.cards.agent_message import AgentIdentityIndex

    snapshots = 0

    def marker_snapshot() -> dict[str, dict[str, object]]:
        nonlocal snapshots
        snapshots += 1
        return {}

    index = AgentIdentityIndex(marker_snapshot)

    assert index.resolve("root:404").label == "child :404"
    assert index.resolve("root:404").label == "child :404"
    assert snapshots == 1

    observed = _tool_result_event(
        "agent_status",
        {},
        "status",
        {
            "children": [
                {
                    "handle": "root:404",
                    "description": "late child",
                    "state": "running",
                }
            ]
        },
    )
    index.observe(observed)

    assert index.resolve("root:404").label == "late child :404"
    assert snapshots == 1


@pytest.mark.asyncio
async def test_subtree_status_and_output_render_through_transcript_presenter(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    child_call = ToolCall("child", "agent", {"prompt": "child"})
    nested_call = ToolCall("nested", "agent", {"prompt": "nested"})
    for store, call, handle, target, depth in (
        (root, child_call, "root:1", child, 1),
        (child, nested_call, "root:1:1", grandchild, 2),
    ):
        target.start_agent_lifecycle(
            model="offline", handle=handle,
            started_at=f"2026-11-08T00:00:0{depth}+00:00",
            depth=depth,
            agent_type="general",
            description="nested verifier",
        )
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("running")],
                tool_result=ToolResult(
                    call.id,
                    "running",
                    structured_content={
                        "child_instance_id": handle,
                        "child_session_path": str(target.session_dir),
                    },
                ),
            )
        )
    grandchild.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("nested output")])
    )
    loop = AgentLoop(
        FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    try:
        status = await loop.tool_registry.execute(
            ToolCall("status", "agent_status", {"handle": "root:1:1"})
        )
        output = await loop.tool_registry.execute(
            ToolCall("output", "agent_output", {"handle": "root:1:1"})
        )

        rendered = _render_sequence(
            [
                _tool_result_event(
                    "agent_status",
                    {"handle": "root:1:1"},
                    status["content"][0]["text"],
                    status["structuredContent"],
                ),
                _tool_result_event(
                    "agent_output",
                    {"handle": "root:1:1"},
                    output["content"][0]["text"],
                    output["structuredContent"],
                ),
            ],
            100,
        )

        assert "nested verifier" in rendered
        assert ":1:1" in rendered
        assert "nested output" in rendered
    finally:
        try:
            await loop.close()
        finally:
            with ExitStack() as closes:
                for store in (grandchild, child, root):
                    closes.callback(store.close)


@pytest.mark.asyncio
async def test_recent_terminal_children_reach_tui_and_serve(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    call = ToolCall("child", "agent", {"prompt": "child"})
    child.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-11-08T00:00:00+00:00",
        depth=1,
        agent_type="general",
        description="finished verifier",
    )
    child.finish_agent_lifecycle(
        "completed", final_result="done", finished_at="2026-11-08T00:01:00+00:00"
    )
    root.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    root.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("done")],
            tool_result=ToolResult(
                call.id,
                "done",
                structured_content={
                    "child_instance_id": "root:1",
                    "child_session_path": str(child.session_dir),
                },
            ),
        )
    )
    loop = AgentLoop(
        FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    try:
        status = await loop.tool_registry.execute(ToolCall("status", "agent_status", {}))
        event = _tool_result_event(
            "agent_status", {}, status["content"][0]["text"], status["structuredContent"]
        )

        rendered = _render_sequence([event], 120)
        assert "recent finished (newest first):" in rendered
        assert (
            "root:1 · completed · 2026-11-08T00:01:00+00:00 · finished verifier"
            in rendered
        )
        assert tool_end(event, fidelity=True)["tool_result"]["structured_content"][
            "recent_terminal"
        ] == [
            {
                "handle": "root:1",
                "state": "completed",
                "finished_at": "2026-11-08T00:01:00+00:00",
                "description": "finished verifier",
            }
        ]
    finally:
        try:
            await loop.close()
        finally:
            with ExitStack() as closes:
                for store in (child, root):
                    closes.callback(store.close)


@pytest.mark.parametrize("kind", ["note", "decision", "blocker"])
def test_ask_parent_no_reply_card(kind: str) -> None:
    call = ToolCall("note-1", "ask_parent", {"question": "review the PR", "kind": kind})
    note = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, f"{kind} sent; no reply is required; continue your work"),
    )

    output = _render(note, 80)

    assert f"{kind} → parent · sent" in output
    assert f"{kind} sent" in output
    assert "question" not in output


def test_agent_type_label_reads_preset_then_structured_type() -> None:
    from zeta.tui.cards.agent import AgentCard

    start = StreamEvent(
        StreamEventType.TOOL_EXECUTION_START,
        tool_call=ToolCall("agent-1", "agent", {"description": "plan x", "preset": "planner"}),
    )
    receipt = _tool_result_event(
        "agent",
        {"description": "plan x"},
        "done",
        {"child_instance_id": HANDLE, "agent_type": "planner", "status": "completed"},
    )

    assert "planner · plan x" in _render(start, 120)
    rendered = AgentCard.render_receipt(receipt)
    assert rendered is not None
    assert "planner · plan x" in rendered.plain


def test_agent_status_handle_query_shows_result_and_error_card() -> None:
    final = "verdict: pass\nsecond line stays out of the row"
    status = _tool_result_event(
        "agent_status",
        {"handle": HANDLE},
        "raw",
        {"children": [{
            "handle": HANDLE, "agent_type": "planner", "state": "completed",
            "final_result": final, "latest_update": "waiting on checks",
        }]},
    )
    long_status = _tool_result_event(
        "agent_status",
        {"handle": HANDLE},
        "raw",
        {"children": [{"handle": HANDLE, "state": "completed", "final_result": "x" * 500}]},
    )
    error = _tool_result_event(
        "agent_status", {"handle": HANDLE}, "agent error: unknown child handle", {}, is_error=True
    )

    output = _render(status, 120, markers=_markers())
    assert "result: verdict: pass" in output
    assert "latest update: waiting on checks" in output
    assert "second line" not in output
    assert "x" * 200 not in _render(long_status, 300)
    error_output = _render(error, 120, markers=_markers())
    assert f"agent_status · {DESCRIPTION} :159 · error" in error_output
    assert "handle=" not in error_output


def test_follow_up_receipts_render_in_send_and_status_cards() -> None:
    send = _tool_result_event(
        "agent_send",
        {"child_instance_id": HANDLE, "message": "check the writer"},
        f"queued follow-up p-41 for {HANDLE}",
        {"child_instance_id": HANDLE, "prompt_id": "p-41"},
    )
    status = _tool_result_event(
        "agent_status",
        {"handle": HANDLE},
        "raw",
        {"children": [{
            "handle": HANDLE, "state": "running",
            "follow_ups": {
                "counts": {"settled": 2, "queued": 1},
                "recent": [{"prompt_id": "p-41", "state": "queued"}],
            },
        }]},
    )

    send_output = _render(send, 120, markers=_markers())
    assert "send → " in send_output and "queued" in send_output
    assert "prompt p-41" in send_output
    assert "follow-ups: 2 settled · 1 queued" in _render(status, 120, markers=_markers())


def test_agent_output_page_end_uses_next_offset() -> None:
    page = _tool_result_event(
        "agent_output",
        {"handle": HANDLE, "offset": 0},
        "a" * 100 + "\n[truncated: 100 of 500 chars; next_offset=100]",
        {"handle": HANDLE, "offset": 0, "total": 500, "truncated": True, "next_offset": 100},
    )

    assert "page 1-100 of 500" in _render(page, 160)


def test_delivered_answer_names_child_from_parent_view() -> None:
    delivered = StreamEvent(
        StreamEventType.CHILD_MESSAGE_DELIVERED,
        data={
            "agent_instance_id": HANDLE,
            "child_label": HANDLE,
            "preview": f"Re {QUESTION_ID}: wait for the writer",
        },
    )

    output = _render(delivered, 120, markers=_markers())

    assert f"send → {DESCRIPTION} :159 · answer to {QUESTION_ID} · delivered" in output
    assert "receive ← parent" not in output


def test_grandchild_tail_keeps_full_budget_under_a_long_child_tail() -> None:
    from zeta.tui.cards.agent import MAX_TAIL_LINES, AgentCard
    from zeta.tui.cards.agent_sync import (
        AgentTailSnapshot,
        AgentTranscriptTreeSnapshot,
    )

    root = Path("/sessions/root/agents/159")
    worker_path = root / "agents" / "1"
    spawn = ToolCall("spawn", "agent", {"prompt": "verify", "description": "nested verifier"})
    chatter = "\n".join(f"child line {index}" for index in range(MAX_TAIL_LINES + 5))
    nested = "\n".join(f"grandchild line {index}" for index in range(3))

    def text(role: str, body: str) -> dict[str, object]:
        return {"role": role, "content": [{"type": "text", "text": body}]}

    snapshot = AgentTranscriptTreeSnapshot(
        root,
        (
            (root, AgentTailSnapshot(("chatter", "spawn", "spawn-result"), (
                ("chatter", text("assistant", chatter)),
                ("spawn", {"role": "assistant", "content": [
                    {"type": "tool_use", "tool_call": spawn.to_dict()}
                ]}),
                ("spawn-result", {
                    "role": "tool_result",
                    "content": [{"type": "text", "text": "started"}],
                    "tool_result": {
                        "tool_call_id": spawn.id,
                        "content": "started",
                        "structured_content": {
                            "child_instance_id": f"{HANDLE}:1",
                            "child_session_path": str(worker_path),
                            "description": "nested verifier",
                        },
                    },
                }),
            ))),
            (worker_path, AgentTailSnapshot(("nested",), (("nested", text("assistant", nested)),))),
        ),
    )

    lines = AgentCard._tail_lines(snapshot, root, MAX_TAIL_LINES)

    assert len(lines) <= MAX_TAIL_LINES
    assert all(f"grandchild line {index}" in "\n".join(lines) for index in range(3))


def test_root_replay_names_agent_send_target_from_earlier_agent_result() -> None:
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript, Console(file=StringIO()), lambda: True, transcript.append
    )
    spawn = ToolCall("spawn", "agent", {"prompt": "fix", "description": "retry worker"})
    send = ToolCall(
        "send",
        "agent_send",
        {"child_instance_id": "root:3", "message": "check the retry"},
    )
    started = ToolResult(
        spawn.id,
        "started",
        structured_content={"child_instance_id": "root:3", "description": "retry worker"},
    )
    tool_calls: dict[str, ToolCall] = {}
    for message in (
        Message(MessageRole.ASSISTANT, [ToolUseContent(spawn)]),
        Message(MessageRole.TOOL_RESULT, [], tool_result=started),
        Message(MessageRole.ASSISTANT, [ToolUseContent(send)]),
        Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult(send.id, "queued")),
    ):
        render_replayed_message(
            message,
            presenter=presenter,
            print_unit=presenter.print_unit,
            tool_calls=tool_calls,
            entry_id=None,
        )

    output = Text.from_ansi(transcript.render(120)).plain

    assert "send → retry worker :3 · queued" in output


def _finish_agent_card(presenter: TranscriptPresenter, *, failed: bool) -> None:
    call = ToolCall("spawn-1", "agent", {"prompt": "reply", "description": DESCRIPTION})
    presenter.handle_tool_event(StreamEvent(
        StreamEventType.TOOL_EXECUTION_END, tool_call=call,
        tool_result=ToolResult(call.id, "child failed" if failed else REPLY, is_error=failed, structured_content={
            "status": "error" if failed else "completed", "child_session_path": str(CHILD_PATH), "turns_used": 1,
        }),
        data={"notification_id": "note-1"},  # a background agent's terminal event
    ), aborted=False)


def test_finished_agent_card_folds_and_its_completion_keeps_the_reply_once() -> None:
    transcript, presenter, _ = _agent_card([_said("assistant", REPLY)])
    _finish_agent_card(presenter, failed=False)
    _print_completion(presenter, {"status": "completed", "text": REPLY})
    folded = Text.from_ansi(transcript.render(120)).plain

    card_line, completion = folded.split("\n", 1)
    assert DESCRIPTION in card_line and " · completed" in card_line, "the card folds to its header line"
    assert REPLY not in card_line
    assert folded.count(REPLY) == 1 and REPLY in completion.split("complete ←")[1], "the completion box keeps it"

    assert transcript.toggle_all_folds()
    opened = Text.from_ansi(transcript.render(120)).plain
    assert ONE_LINE in opened and opened.count(REPLY) == 1, "the open card shows it; the completion is one line"


@pytest.mark.parametrize("full_screen", [True, False], ids=["full-screen", "scrollback"])
def test_untracked_finished_agent_card_leaves_the_reply_to_its_completion(full_screen: bool) -> None:
    """ZETA-480: a terminal event for a spawn card the view no longer tracks adds no row."""
    transcript = TranscriptWidget()
    scrollback = StringIO()
    console = Console(file=scrollback, width=120, force_terminal=True, theme=theme.RICH_THEME)
    presenter = TranscriptPresenter(
        transcript, console, lambda: full_screen,
        transcript.append if full_screen else console.print, _markers,
    )
    _finish_agent_card(presenter, failed=False)
    shown = Text.from_ansi(transcript.render(120)).plain + Text.from_ansi(scrollback.getvalue()).plain

    assert REPLY not in shown and DESCRIPTION not in shown, shown


@pytest.mark.parametrize("full_screen", [True, False], ids=["full-screen", "scrollback"])
def test_tracked_finished_agent_card_finishes_in_place(full_screen: bool) -> None:
    transcript, presenter, scrollback = _agent_card([_said("assistant", REPLY)], full_screen=full_screen)
    _finish_agent_card(presenter, failed=False)
    shown = Text.from_ansi(transcript.render(120) if full_screen else scrollback.getvalue()).plain

    assert f"{DESCRIPTION} · completed" in shown.splitlines()[-1], shown


def test_finished_agent_row_and_its_completion_show_one_duration() -> None:
    transcript, presenter, _ = _agent_card([_said("assistant", REPLY)])
    call = ToolCall("spawn-1", "agent", {"prompt": "reply", "description": DESCRIPTION})
    # The receipt carries the stats the completion notification gets; the lifecycle is
    # written later at finalize, so its elapsed runs a little longer.
    receipt = f"{REPLY} · 1 turns · 0.6s · 0 tool calls · error=false · canceled=false"
    presenter.handle_tool_event(StreamEvent(
        StreamEventType.TOOL_EXECUTION_END, tool_call=call,
        tool_result=ToolResult(call.id, receipt, structured_content={
            "status": "completed", "child_session_path": str(CHILD_PATH), "turns_used": 1,
        }, lifecycle_projection={"state": "completed", "elapsed": 0.74, "tool_calls": 0}),
        data={"notification_id": "note-1"},
    ), aborted=False)
    _print_completion(presenter, {"status": "completed", "text": REPLY, "stats": {"elapsed": 0.6, "turns_used": 1}})
    card_line, completion = Text.from_ansi(transcript.render(120)).plain.split("\n", 1)

    assert " · 0.6s" in completion.split("complete ←")[1]
    assert " · 0.6s" in card_line and "0.7s" not in card_line, card_line


def test_failed_agent_card_stays_open_and_its_completion_keeps_the_reason() -> None:
    transcript, presenter, _ = _agent_card([_said("assistant", "partial work")])
    _finish_agent_card(presenter, failed=True)
    _print_completion(presenter, {
        "status": "error", "text": "child failed",
        "stats": {"elapsed": 0.8, "turns_used": 1, "error": True, "canceled": False},
    })
    output = Text.from_ansi(transcript.render(120)).plain

    assert "assistant: partial work" in output, "a failed agent card stays open"
    assert "reason: child failed" in output.split("complete ←")[1]
    assert not transcript.toggle_all_folds(), "a failed agent card does not fold"
