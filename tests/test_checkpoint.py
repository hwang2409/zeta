import asyncio
import json
from io import StringIO
from pathlib import Path
from typing import get_type_hints

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.branch_reads import branch_entries, branch_messages, resident_entries
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail, close_owned_app
from zeta.core.checkpoints import CheckpointForkMixin
from zeta.core.context import ContextAssembler
from zeta.core.session import SessionManager
from zeta.core.store import ConversationIntegrityError, ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tui.app import TUIApp
from zeta.tui.checkpoints import render_replayed_message, session_replay_provider
from zeta.tui.render import render_event, render_markdown
from zeta.tui.theme import RICH_THEME


def message(role: MessageRole, text: str) -> Message:
    return Message(role, [TextContent(text)])


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("claude", "**stored thought**"), ("codex", "stored thought")],
)
def test_replay_renders_stored_thoughts_by_session_provider(
    provider: str, expected: str
) -> None:
    rendered: list[object] = []

    render_replayed_message(
        Message(MessageRole.ASSISTANT, [ThinkingContent("**stored thought**")]),
        presenter=object(),
        print_unit=rendered.append,
        tool_calls={},
        include_thoughts=True,
        provider=provider,
        entry_id="a1",
    )

    assert len(rendered) == 1
    output = StringIO()
    Console(
        file=output,
        force_terminal=True,
        color_system="truecolor",
        theme=RICH_THEME,
    ).print(rendered[0].full)
    assert Text.from_ansi(output.getvalue()).plain.removesuffix("\n") == (
        f"✱ thought\n{expected}"
    )


def test_replay_uses_codex_message_metadata_after_provider_switch(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(
        provider="claude",
        model="claude-sonnet-4-6",
        cwd=tmp_path,
    )
    opened.store.append_message(
        Message(MessageRole.ASSISTANT, [ThinkingContent("**claude thought**")])
    )
    manager.record_override(
        opened.metadata,
        provider="codex",
        model="gpt-5.4",
    )
    opened.store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("**codex thought**")],
            metadata={"codex_output_items": []},
        )
    )

    rendered: list[object] = []
    for message in branch_messages(opened.store):
        render_replayed_message(
            message,
            presenter=object(),
            print_unit=rendered.append,
            tool_calls={},
            include_thoughts=True,
            provider=session_replay_provider(opened.store.session_dir),
            entry_id="a1",
        )

    output = StringIO()
    console = Console(
        file=output,
        force_terminal=True,
        color_system="truecolor",
        theme=RICH_THEME,
    )
    for unit in rendered:
        console.print(unit.full)
    plain = Text.from_ansi(output.getvalue()).plain
    assert "**claude thought**" in plain
    assert "**codex thought**" not in plain
    assert "codex thought" in plain


def test_single_provider_codex_replay_uses_session_metadata(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="gpt-5.4", cwd=tmp_path)
    message = Message(
        MessageRole.ASSISTANT,
        [ThinkingContent("**stored thought**")],
    )
    opened.store.append_message(message)
    rendered: list[object] = []

    render_replayed_message(
        message,
        presenter=object(),
        print_unit=rendered.append,
        tool_calls={},
        include_thoughts=True,
        provider=session_replay_provider(opened.store.session_dir),
        entry_id="a1",
    )

    output = StringIO()
    Console(
        file=output,
        force_terminal=True,
        color_system="truecolor",
        theme=RICH_THEME,
    ).print(rendered[0].full)
    assert Text.from_ansi(output.getvalue()).plain.removesuffix("\n") == (
        "✱ thought\nstored thought"
    )


def test_checkpoint_method_type_hints_resolve_conversation_entry() -> None:
    methods = (
        CheckpointForkMixin._validate_checkpoint_or_fork_payload,
        CheckpointForkMixin._validate_fork_entry,
        CheckpointForkMixin.append_checkpoint,
        CheckpointForkMixin.append_fork,
        CheckpointForkMixin.append_message_fork,
        CheckpointForkMixin.switch_to_branch,
        CheckpointForkMixin.list_user_message_forkpoints,
        CheckpointForkMixin.list_branches,
        CheckpointForkMixin.has_outstanding_tool_calls,
        CheckpointForkMixin.list_checkpoints,
        CheckpointForkMixin._default_checkpoint_label,
        CheckpointForkMixin._message_fork_label,
        CheckpointForkMixin._branch_switch_label,
        CheckpointForkMixin._resolve_checkpoint,
    )

    for method in methods:
        assert get_type_hints(method)


def test_fork_points_exclude_passive_harness_messages(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    visible = store.append_message(with_message_origin(message(MessageRole.USER, "visible prompt"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "thinking only"))
    store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("hidden inbox status")],
                metadata={"zeta_event": "project_inbox_sent_status"},
            ),
            MessageOrigin.HARNESS_NUDGE,
        )
    )
    store.append_message(message(MessageRole.ASSISTANT, "visible answer"))

    fork_points = store.list_user_message_forkpoints()

    assert [(index, entry.id, preview) for index, entry, preview in fork_points] == [
        (1, visible.id, "visible prompt")
    ]


def test_tui_replay_hides_passive_harness_message(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(message(MessageRole.USER, "visible prompt"), MessageOrigin.USER))
    store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("hidden inbox status")],
                metadata={"zeta_event": "project_inbox_sent_status"},
            ),
            MessageOrigin.HARNESS_NUDGE,
        )
    )
    store.append_message(message(MessageRole.ASSISTANT, "visible answer"))
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    app._active_session = app._make_session()

    app._rebuild_transcript()

    replay = app._transcript.render(120)
    assert "visible prompt" in replay
    assert "visible answer" in replay
    assert "hidden inbox status" not in replay


def test_fork_picker_and_persisted_message_check_use_compact_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "compact-fork-facts"
    first_message = with_message_origin(
        message(MessageRole.USER, "first prompt"), MessageOrigin.USER
    )
    with ConversationStore(tmp_path, session_id=session_id) as store:
        store.append_message(first_message)
        store.append_message(message(MessageRole.ASSISTANT, "first reply"))
        store.append_checkpoint("first checkpoint")
        for index in range(70):
            store.append_message(
                with_message_origin(
                    message(MessageRole.USER, f"prompt {index}"), MessageOrigin.USER
                )
            )
            store.append_message(message(MessageRole.ASSISTANT, f"reply {index}"))

    with ConversationStore(tmp_path, session_id=session_id, _must_exist=True) as reopened:
        def reject_payload_read(*args, **kwargs):
            raise AssertionError("loop-side query read a transcript payload")

        monkeypatch.setattr("zeta.core.store._rows.os.pread", reject_payload_read)
        forkpoints = reopened.list_user_message_forkpoints()
        checkpoints = reopened.list_checkpoints()
        branches = reopened.list_branches()
        assert forkpoints[0][2] == "first prompt"
        assert checkpoints[0][1] == "prompt 0"
        assert branches[0].message_count == 71
        assert reopened.active_branch_contains_message(first_message)
        assert not reopened.active_branch_contains_message(
            with_message_origin(message(MessageRole.USER, "missing"), MessageOrigin.USER)
        )


def test_checkpoint_and_fork_switch_the_active_branch(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="fork")
    first = store.append_message(with_message_origin(message(MessageRole.USER, "first"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "reply"))
    checkpoint = store.append_checkpoint("saved")
    abandoned = store.append_message(with_message_origin(message(MessageRole.USER, "abandoned"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "later"))

    listed = store.list_checkpoints()
    assert [(entry.seq, preview) for entry, preview in listed] == [
        (checkpoint.seq, "abandoned")
    ]

    fork = store.append_fork("saved")
    assert fork.parent_id == checkpoint.id
    assert [entry.type for entry in branch_entries(store)] == [
        "message",
        "message",
        "checkpoint",
        "fork",
    ]
    assert branch_entries(store)[0].id == first.id
    assert all(entry.id != abandoned.id for entry in branch_entries(store))
    assert len(resident_entries(store)) == 6

    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    assert branch_entries(reopened)[-1].id == fork.id


def test_numeric_checkpoint_labels_are_reserved_for_sequence_selectors(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(message(MessageRole.USER, "first"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "reply"))
    store.append_checkpoint("safe")
    store.append_message(with_message_origin(message(MessageRole.USER, "second"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "reply"))
    target = store.append_checkpoint("target")

    with pytest.raises(ValueError, match="numeric.*sequence selectors"):
        store.append_checkpoint("6")

    fork = store.append_fork(str(target.seq))
    assert fork.parent_id == target.id


def test_checkpoint_and_fork_refuse_an_open_tool_call(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    try:
        store.append_message(with_message_origin(message(MessageRole.USER, "read it"), MessageOrigin.USER))
        store.append_checkpoint("prompt")
        call = ToolCall("open-1", "read", {"path": "README.md"})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))

        with pytest.raises(ConversationIntegrityError, match="tool call is pending"):
            store.append_checkpoint("blocked")
        with pytest.raises(ConversationIntegrityError, match="tool call is pending"):
            store.append_fork("prompt")
    finally:
        store.close()


@pytest.mark.asyncio
async def test_fork_drops_a_compaction_marker_and_restores_originals(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(message(MessageRole.USER, "original user"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "original answer"))
    checkpoint = store.append_checkpoint("before compaction")
    store.append_message(with_message_origin(message(MessageRole.USER, "new user"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "new answer"))
    store.append_compaction_marker("stale summary", 1, 2)
    store.append_fork(str(checkpoint.seq))

    context = ContextAssembler(store)
    messages = await context.assemble()
    text = [
        block.text
        for item in messages
        for block in item.content
        if isinstance(block, TextContent)
    ]
    assert "original user" in text
    assert "original answer" in text
    assert "stale summary" not in text


def test_fork_drops_pending_approval_from_the_abandoned_branch(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(message(MessageRole.USER, "start"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "ready"))
    checkpoint = store.append_checkpoint("safe")
    call = ToolCall("pending", "danger", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    store.append_message(
        Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult(call.id, "done"))
    )

    assert asyncio.run(store.pending_approval_page()).items == (
        (call.id, call.to_dict()),
    )
    store.append_fork(str(checkpoint.seq))
    assert asyncio.run(store.pending_approval_page()).items == ()


def test_naive_checkpoint_timestamp_is_normalized_at_jsonl_boundary(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(message(MessageRole.USER, "first"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "reply"))
    store.append_checkpoint("saved")

    rows = [json.loads(row) for row in store.path.read_text().splitlines()]
    checkpoint = next(row for row in rows if row.get("type") == "checkpoint")
    checkpoint["data"]["created_at"] = "2026-08-26T12:00:00"
    store.path.write_text(
        "\n".join(
            json.dumps(row, separators=(",", ":"), sort_keys=True) for row in rows
        )
        + "\n"
    )

    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    listed = reopened.list_checkpoints()
    assert listed[0][0].data["created_at"] == "2026-08-26T12:00:00+00:00"

    app = TUIApp(
        AgentLoop(FakeBackend([]), reopened, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    picker = app.slash_fork("")
    assert "prior user messages" in picker
    assert "ago" in picker


async def test_fork_rebuild_renders_replayed_tool_call(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall("read-1", "read", {"path": "README.md"})
    store.append_message(with_message_origin(message(MessageRole.USER, "inspect the readme"), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(call.id, "file contents"),
        )
    )
    store.append_checkpoint("saved")
    store.append_message(with_message_origin(message(MessageRole.USER, "abandoned"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "later"))

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    app._active_session = app._make_session()

    await app.slash_fork("saved")

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "read" in rendered
    assert "README.md" in rendered
    await close_owned_app(app)


async def test_parallel_group_replays_in_the_order_it_rendered_live(
    tmp_path: Path,
) -> None:
    """Each parallel result is shown and stored when its call ends.

    Beta ends first, so live and replay both show Beta's card, then Alpha's.
    """

    calls = [ToolCall("call-1", "alpha_tool", {}), ToolCall("call-2", "beta_tool", {})]
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    beta_shown = asyncio.Event()

    async def alpha(arguments: dict[str, object]) -> str:
        await await_or_fail(beta_shown.wait(), what="Beta's live card")
        return "alpha result"

    async def beta(arguments: dict[str, object]) -> str:
        return "beta result"

    registry.register("alpha_tool", alpha, parallel_safe=True)
    registry.register("beta_tool", beta, parallel_safe=True)

    def app_for(loop: AgentLoop, output: StringIO) -> TUIApp:
        console = Console(
            file=output, force_terminal=True, color_system="truecolor", width=100
        )
        return TUIApp(loop, provider="codex", model="offline", console=console)

    live_output = StringIO()
    live = app_for(
        AgentLoop(
            FakeBackend([ScriptedTurn([], calls), ScriptedTurn([TextContent("done")])]),
            store,
            registry=registry,
            skill_catalog=SkillCatalog.empty(),
        ),
        live_output,
    )
    handle_tool_event = live._handle_tool_event

    def handle(event: StreamEvent) -> bool:
        stop = handle_tool_event(event)
        if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call.id == "call-2":
            beta_shown.set()
        return stop

    live._handle_tool_event = handle
    replay = app_for(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()), StringIO()
    )
    try:
        await await_or_fail(live._consume_turn("start"), what="parallel turn")
        replay._active_session = replay._make_session()
        await await_or_fail(replay._rebuild_transcript_async(), what="replay")

        def order(text: str) -> list[str]:
            # Each finished card folds to its one line, which names its tool.
            return sorted(
                ("alpha result", "beta result"),
                key=lambda result: text.index(f"⏺ {result.split()[0]}_tool"),
            )

        live_text = Text.from_ansi(live_output.getvalue()).plain
        replay_text = Text.from_ansi(replay._transcript.render(100)).plain
        stored = [
            message.tool_result.content
            for message in branch_messages(store)
            if message.tool_result is not None
        ]
        assert order(live_text) == order(replay_text) == stored
        assert stored == ["beta result", "alpha result"]
    finally:
        await close_owned_app(live)
        await close_owned_app(replay)
        await registry.close()


@pytest.mark.parametrize(
    "notification",
    [
        {
            "description": "inspect \x1b[31mrepository\x1b[0m",
            "status": "error",
            "text": "reason \x9b31m details",
            "stats": {
                "elapsed": 59.96,
                "turns_used": 12,
                "tool_calls": 0,
                "error": True,
                "canceled": False,
            },
        },
        {
            "description": "inspect repository",
            "status": "completed",
            "text": "full child result",
            "stats": {
                "elapsed": 59.94,
                "turns_used": 12,
                "tool_calls": 0,
                "error": False,
                "canceled": False,
            },
        },
        {
            "description": "inspect repository",
            "status": "completed",
            "text": "full child result",
            "stats": {
                "elapsed": 3599.0,
                "turns_used": 12,
                "tool_calls": 0,
                "error": False,
                "canceled": False,
            },
        },
        {
            "description": "inspect repository",
            "status": "completed",
            "text": "full child result",
            "stats": {
                "elapsed": 3600.0,
                "turns_used": 12,
                "tool_calls": 0,
                "error": False,
                "canceled": False,
            },
        },
        {
            "description": "界" * 100,
            "status": "completed",
            "text": "full child result",
            "stats": {
                "elapsed": 3661.0,
                "turns_used": 12,
                "tool_calls": 0,
                "error": False,
                "canceled": False,
            },
        },
        {
            "description": "inspect repository",
            "status": "completed",
            "text": "conflicting child result",
            "stats": {
                "elapsed": 1.0,
                "turns_used": 12,
                "tool_calls": 0,
                "error": True,
                "canceled": False,
            },
        },
    ],
)
def test_live_and_replay_agent_notification_bytes_match(
    tmp_path: Path, notification: dict[str, object]
) -> None:
    store = ConversationStore(tmp_path)
    entry = seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-session",
        description=notification["description"],
        status=notification["status"],
        text=notification["text"],
        stats=notification["stats"],
    )
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={"notification_id": entry.id, **entry.data},
    )
    live_output = StringIO()
    Console(
        file=live_output,
        force_terminal=True,
        color_system="truecolor",
        theme=RICH_THEME,
        width=120,
    ).print(render_event(event))
    live_bytes = live_output.getvalue().rstrip("\n").encode()

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    app._active_session = app._make_session()

    app._rebuild_transcript()

    replay_bytes = app._transcript.render(120).encode()

    assert replay_bytes == live_bytes
    asyncio.run(app.close())


def test_tui_replay_neutralizes_legacy_inbox_wake_text(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store._append_row("notification", {
        "origin": "notification", "kind": "project_inbox", "project_id": "p",
        "message_ids": ["m"], "description": "project inbox", "status": "new",
        "text": "Requests are work to do: claim, do, and mark done.",
        "messages": [{"id": "m", "author": "user", "authority": "trusted_assignment"}],
    })
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    try:
        app._active_session = app._make_session()
        presented: list[dict] = []
        project_notification = app._presenter.project_agent_notification

        def capture(event):
            presented.append(dict(event.data))
            return project_notification(event)

        app._presenter.project_agent_notification = capture
        app._rebuild_transcript()
        rendered = app._transcript.render(120)
        assert "Requests are work to do" not in rendered
        assert "Project inbox wake" in rendered
        inbox = [data for data in presented if data.get("kind") == "project_inbox"]
        assert [data["messages"] for data in inbox] == [[{"id": "m"}]]
    finally:
        asyncio.run(app.close())


@pytest.mark.parametrize("delivery", ["replay", "live"])
async def test_display_only_notice_settles_without_scrollback_across_restart(
    tmp_path: Path, delivery: str,
) -> None:
    def make_app(store):
        app = TUIApp(
            AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
            provider="codex",
            model="offline",
            console=Console(file=StringIO(), force_terminal=False),
        )
        app._active_session = app._make_session()
        return app

    def tui_pending_ids(store):
        return [
            row.id for row in store.agent_notifications(pending_only=False)
            if store.is_agent_notification_active(row.id)
            and not store.is_agent_notification_presented_to_tui(row.id)
        ]

    def settlement_rows(store):
        return [
            (row.type, row.data["notification_id"])
            for row in branch_entries(store)
            if row.type in {"notification_tui_presented", "notification_ack"}
        ]

    with ConversationStore(tmp_path, session_id="root") as store:
        app = make_app(store)
        try:
            entries = [
                seed_completion(
                    store, handle, child_session_path=f"/tmp/{handle}", description=description,
                    status="completed", text=description, display_only=display_only,
                )
                for handle, description, display_only in (
                    ("root:1", "first waking child", False),
                    ("root:1:1", "hidden grandchild work", True),
                    ("root:2", "last waking child", False),
                )
            ]
            first, hidden, last = entries
            ids = [row.id for row in entries]
            assert tui_pending_ids(store) == ids
            assert settlement_rows(store) == []
            assert [row.id for row in store.agent_notifications()] == [first.id, last.id]

            if delivery == "live":
                for row in entries:
                    app._handle_background_event_now(StreamEvent(
                        StreamEventType.AGENT_NOTIFICATION,
                        data={"notification_id": row.id, **row.data},
                    ))
                await await_or_fail(app._close_history_markers(), what="settle live notices")
            else:
                assert await app._rebuild_transcript_async()

            rendered = app._transcript.render(120)
            assert "hidden grandchild work" not in rendered, "display-only notice added a scrollback card"
            assert rendered.index("first waking child") < rendered.index("last waking child")
            assert tui_pending_ids(store) == [], "handled notices must leave the TUI-pending set"
            assert settlement_rows(store) == [("notification_tui_presented", row_id) for row_id in ids]
            assert [row.id for row in store.agent_notifications()] == [first.id, last.id]
            assert store.is_agent_notification_presented_to_tui(hidden.id)
        finally:
            await close_owned_app(app)

    with ConversationStore(tmp_path, session_id="root") as store:
        app = make_app(store)
        try:
            assert tui_pending_ids(store) == []
            assert await app._rebuild_transcript_async()
            # Each waking card shows once at its presentation marker, as it did
            # before the restart; the display-only card never reaches scrollback.
            restarted = app._transcript.render(120)
            presented = {
                row.data["notification_id"]: row.id
                for row in branch_entries(store) if row.type == "notification_tui_presented"
            }
            card_entry_ids = [
                unit.history_identity[0] for unit in app._transcript._units
                if unit is not None and unit.history_identity is not None
            ]
            assert card_entry_ids == [presented[first.id], presented[last.id]], restarted
            assert "hidden grandchild work" not in restarted
            pages = app._agent_navigation.transcript_control.history_pager.pages
            assert not {
                unit.value.id for page in pages for unit in page.units
                if getattr(unit.value, "type", None) == "notification"
            }.intersection(ids), "settled receipts must not be queued for replay again"
            assert tui_pending_ids(store) == []
            assert settlement_rows(store) == [("notification_tui_presented", row_id) for row_id in ids]
            assert [row.id for row in store.agent_notifications(pending_only=False)] == ids
            assert [row.id for row in store.agent_notifications()] == [first.id, last.id]
        finally:
            await close_owned_app(app)


def test_padded_agent_notification_keeps_live_and_replay_bytes_equal(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(message(MessageRole.ASSISTANT, "pr link"))
    entry = seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-session",
        description="inspect repository",
        status="completed",
        text="full child result",
        stats={
            "elapsed": 1.0,
            "turns_used": 1,
            "tool_calls": 0,
            "error": False,
            "canceled": False,
        },
    )
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={"notification_id": entry.id, **entry.data},
    )

    live_app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    live_app._active_session = live_app._make_session()
    live_app._print_unit(render_markdown("pr link"))
    live_app._print_unit(render_event(event), blank_before=True)
    live_bytes = live_app._transcript.render(120).encode()

    replay_app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    replay_app._active_session = replay_app._make_session()
    replay_app._rebuild_transcript()
    replay_bytes = replay_app._transcript.render(120).encode()

    assert replay_bytes == live_bytes
    asyncio.run(replay_app.close())
    asyncio.run(live_app.close())


async def test_fork_rejects_running_background_agents_then_allows_completion(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(message(MessageRole.USER, "start"), MessageOrigin.USER))
    store.append_message(message(MessageRole.ASSISTANT, "reply"))
    store.append_checkpoint("saved")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    app.loop._background_child_cancellers["agent-1"] = lambda: None

    assert app.slash_fork("saved") == (
        "fork unavailable while background agents are running"
    )

    app.loop._background_child_cancellers.clear()
    assert await app.slash_fork("saved") == "forked to checkpoint 'saved' at seq 3"
    await close_owned_app(app)


def _count_meta_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    import zeta.tui.checkpoints as tui_checkpoints

    reads: list[Path] = []
    load = tui_checkpoints.load_session_json

    def counting_load(value: object) -> object:
        if isinstance(value, Path) and value.name == "meta.json":
            reads.append(value)
        return load(value)

    monkeypatch.setattr(tui_checkpoints, "load_session_json", counting_load)
    return reads


def test_transcript_rebuild_reads_session_metadata_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="gpt-5.4", cwd=tmp_path)
    for index in range(20):
        call = ToolCall(f"call-{index}", "bash", {"command": "true"})
        opened.store.append_message(
            with_message_origin(
                message(MessageRole.USER, f"prompt {index}"), MessageOrigin.USER
            )
        )
        opened.store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [TextContent(f"answer {index}"), ToolUseContent(call)],
            )
        )
        opened.store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [],
                tool_result=ToolResult(call.id, f"output {index}"),
            )
        )
    app = TUIApp(
        AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )
    app._active_session = app._make_session()
    reads = _count_meta_reads(monkeypatch)

    app._rebuild_transcript()

    assert "answer 19" in app._transcript.render(120)
    assert len(reads) <= 1
