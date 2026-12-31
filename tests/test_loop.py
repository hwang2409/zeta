
import asyncio
import base64
import json
import threading
import time
import traceback
import warnings
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

import zeta.agent.runner as agent_runner_module
import zeta.providers.anthropic as anthropic_module
import zeta.providers.codex as codex_module
import zeta.providers.completion as completion_module
import zeta.tools.registry as registry_module
from tests.support.branch_reads import (
    branch_messages,
    ends_between_turns,
    resident_entries,
)
from tests.support.completion import completion_control
from tests.support.fake_backend import FakeBackend, OfflineBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail, hang_guard
from zeta.accounts import AccountCredentialLockTimeoutError
from zeta.agent.finish_gate import finish_gate_message
from zeta.codex import CodexCredentialDriver
from zeta.core.abort import AbortSignal
from zeta.core.approval import ApprovalPolicy
from zeta.core.context import AssembledContext, ContextAssembler
from zeta.core.store import ConversationStore
from zeta.core.tool_dispatch import ToolBatchOutcome, dispatch_tool_calls
from zeta.prompts import load_identity
from zeta.protocol.types import (
    HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER,
    CompletionBackend,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.providers.ollama import _messages as ollama_messages
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop.agent import _validated_tool_result
from zeta.runtime.loop.empty_turn import (
    build_nudge_message,
    build_tool_limit_recovery_message,
    empty_turn_error,
    empty_turn_tool_error,
)
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry, ToolStreamPublisher

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


def _update_prompt(assembler: ContextAssembler, prompt: Message) -> None:
    update = getattr(assembler, "update_system_prompt", None)
    if update is None:
        assembler.system_prompt = prompt
    else:
        update(prompt)


async def _retry_now(_delay: float) -> None:
    """Skip the provider retry backoff; the retry itself still runs."""


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["refusal", "content_filter", "end_turn"])
async def test_empty_completion_ends_with_classification(
    tmp_path: Path, stop_reason: str
) -> None:
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(stop_reason=stop_reason)]),
        store,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = await collect(
            loop.run_turn("hello", origin=MessageOrigin.USER)
        )
    finally:
        await loop.close()
        store.close()

    turn_end = next(event for event in events if event.type is StreamEventType.TURN_END)
    assert turn_end.data["completion"] == (
        stop_reason if stop_reason in {"refusal", "content_filter"} else "empty"
    )
    nudges = [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "empty_turn_nudge"
    ]
    if stop_reason == "end_turn":
        assert nudges
    else:
        assert not nudges


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turns",
    [
        [ScriptedTurn([TextContent("visible refusal")], stop_reason="refusal")],
        [
            ScriptedTurn(
                tool_calls=[ToolCall("call-1", "echo", {"text": "visible"})],
                stop_reason="refusal",
            ),
            ScriptedTurn([TextContent("visible result")]),
        ],
    ],
)
async def test_refusal_with_visible_output_is_not_classified_as_empty(
    tmp_path: Path, turns: list[ScriptedTurn]
) -> None:
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        FakeBackend(turns),
        store,
        tools={"echo": lambda arguments: str(arguments["text"])},
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        events = await collect(
            loop.run_turn("hello", origin=MessageOrigin.USER)
        )

        turn_end = next(event for event in events if event.type is StreamEventType.TURN_END)
        assert "completion" not in turn_end.data
    finally:
        await loop.close()
        store.close()


def test_empty_turn_tool_error_reports_success_state() -> None:
    error = empty_turn_tool_error(
        ToolCall("ping-call", "ping", {}), ToolResult("ping-call", "pong")
    )

    assert "(ping-call) ok" in error.message


def test_empty_turn_error_bounds_tool_details() -> None:
    error = empty_turn_error("n" * 12_000, "i" * 12_000, "error")

    assert len(error.message) <= 400
    assert "n" * 128 in error.message
    assert "n" * 129 not in error.message
    assert "i" * 128 in error.message
    assert "i" * 129 not in error.message


def anthropic_request_bytes(
    messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
) -> bytes:
    payload = anthropic_module.build_request_payload(
        messages,
        tool_schemas,
        model="claude-test",
        max_tokens=4096,
        thinking_budget=2048,
    )
    return anthropic_module.serialize_request_payload(payload)


def codex_request_bytes(
    messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
) -> bytes:
    payload = codex_module.build_responses_payload(
        messages,
        tool_schemas,
        model="codex-test",
    )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def ollama_request_bytes(
    messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
) -> bytes:
    del tool_schemas
    return json.dumps(
        {"messages": ollama_messages(messages)},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


@pytest.mark.parametrize(
    "notice",
    [
        pytest.param(
            finish_gate_message((("root:1", "worker"),), ()),
            id="finish-gate",
        ),
        pytest.param(build_nudge_message(), id="empty-turn"),
        pytest.param(
            build_tool_limit_recovery_message("edit"),
            id="output-limit",
        ),
    ],
)
def test_harness_guidance_has_non_user_authorship(notice: Message) -> None:
    assert notice.role is MessageRole.SYSTEM
    assert notice.content[0].text.startswith("[zeta] ")
    assert "user asked" not in notice.content[0].text.casefold()


def test_finish_gate_message_caps_details_and_reports_omissions() -> None:
    children = tuple((f"root:{i}", f"child-{i}") for i in range(25))
    tasks = tuple((f"task-{i}", f"task-{i}") for i in range(24))

    message = finish_gate_message(children, tasks)
    text = message.content[0].text

    assert "25 background sub-agents still running" in text
    assert "24 background tasks still running" in text
    assert "root:19: child-19" in text
    assert "root:20: child-20" not in text
    assert "task-19: task-19" in text
    assert "task-20: task-20" not in text
    assert "5 more sub-agents omitted; use agent_status" in text
    assert "4 more tasks omitted; use task_list" in text
    assert "cancel sub-agents with agent_cancel" in text
    assert "stop tasks with task_kill" in text
    assert "hand off with agent_handoff" in text

    assert text == finish_gate_message(children, tasks).content[0].text


@pytest.mark.parametrize(
    "detail", ["x" * 100_000, "漢字🙂" * 25_000], ids=["ascii", "multibyte"]
)
def test_finish_gate_message_bounds_long_details_by_utf8_bytes(detail: str) -> None:
    children = tuple((f"root:{i}", detail) for i in range(1_000))
    tasks = tuple((f"task-{i}", detail) for i in range(1_000))

    text = finish_gate_message(children, tasks).content[0].text

    expected = detail.encode()[:64].decode("utf-8", "ignore")
    assert len(text.encode()) < 5_000
    assert "root:19: " + expected in text
    assert "task-19: " + expected in text
    assert "root:20: " not in text
    assert "task-20: " not in text


def test_finish_gate_message_bounds_1_000_children() -> None:
    children = tuple((f"root:{i}", "x" * 46) for i in range(1_000))

    text = finish_gate_message(children, ()).content[0].text

    assert len(text.encode()) < 5_000
    assert "root:19: " + "x" * 46 in text
    assert "root:20: " not in text
    assert "980 more sub-agents omitted; use agent_status" in text


def test_finish_gate_message_bounds_deep_generated_handles() -> None:
    handle = "root:" + ":".join(
        f"child-{depth:08x}-0000-0000-0000-000000000000" for depth in range(100)
    )
    children = tuple((handle, "worker") for _ in range(20))

    text = finish_gate_message(children, ()).content[0].text

    assert len(text.encode()) < 5_000
    assert handle in text


@pytest.mark.parametrize(
    ("children", "tasks", "expected"),
    [
        pytest.param((("root:1", "worker"),), (), "root:1: worker", id="child-only"),
        pytest.param((), (("task-1", "headline"),), "task-1: headline", id="task-only"),
        pytest.param(
            (("root:1", "worker"),), (("task-1", "headline"),),
            "root:1: worker; 1 background tasks",
            id="combined",
        ),
        pytest.param(
            (("root:" + "child:" * 1_000, "worker"),),
            (), "1 more sub-agents omitted; use agent_status",
            id="entry-too-large",
        ),
        pytest.param(
            (("root:1", "漢字🙂" * 20),), (("task-1", "headline"),),
            "task-1: headline",
            id="multibyte-details",
        ),
    ],
)
def test_finish_gate_message_detail_budget_table(
    children: tuple[tuple[str, str], ...],
    tasks: tuple[tuple[str, str], ...],
    expected: str,
) -> None:
    text = finish_gate_message(children, tasks).content[0].text

    assert len(text.encode()) < 5_000
    assert expected in text
    assert text == finish_gate_message(children, tasks).content[0].text


def test_finish_gate_message_small_output_is_byte_identical() -> None:
    text = finish_gate_message(
        (("root:1", "worker"),), (("task-1", "headline"),)
    ).content[0].text

    assert text == (
        "[zeta] finish gate: You have 1 background sub-agents still running: "
        "root:1: worker; 1 background tasks still running: task-1: headline. "
        "You cannot finish yet. Choose one: (a) wait: reply WAIT and end this turn; "
        "completions and task exits will wake you, with no polling; (b) cancel "
        "sub-agents with agent_cancel and stop tasks with task_kill; (c) hand off "
        "with agent_handoff, providing the reason and where the outputs will appear. "
        "Sub-agents continue under the parent, but background tasks cannot be adopted "
        "and will be killed when this agent completes; task output remains in this "
        "child session's task archive. A finish-gate safety bound applies if a task "
        "never exits."
    )


def test_finish_gate_message_exact_entry_boundary() -> None:
    def message_for(handle: str) -> str:
        return finish_gate_message(((handle, "worker"),), ()).content[0].text

    fitting = "root:"
    while fitting in message_for(fitting):
        fitting += "x"
    too_large = fitting
    fitting = fitting[:-1]

    assert len(message_for(fitting).encode()) < 5_000
    assert fitting in message_for(fitting)
    assert len(message_for(too_large).encode()) < 5_000
    assert too_large not in message_for(too_large)
    assert "1 more sub-agents omitted; use agent_status" in message_for(too_large)


def _harness_notice_conversation() -> list[Message]:
    call = ToolCall("call-1", "read", {"path": "README.md"})
    return [
        Message(MessageRole.SYSTEM, [TextContent("stable system prompt")]),
        Message(MessageRole.USER, [TextContent("inspect the readme")]),
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult(call.id, "readme contents"),
        ),
        build_nudge_message(),
        Message(MessageRole.ASSISTANT, [TextContent("inspection complete")]),
    ]


def _assert_harness_notice_wire_text(text: str) -> None:
    assert text.startswith(f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n[zeta] ")


def test_anthropic_request_keeps_context_around_harness_notice() -> None:
    messages = _harness_notice_conversation()
    baseline = json.loads(anthropic_request_bytes(messages[:1], []))
    payload = json.loads(anthropic_request_bytes(messages, []))

    assert json.dumps(payload["system"], separators=(",", ":")).encode() == json.dumps(
        baseline["system"], separators=(",", ":")
    ).encode()
    assert [message["role"] for message in payload["messages"]] == [
        "user",
        "assistant",
        "user",
        "user",
        "assistant",
    ]
    assert payload["messages"][1]["content"][0]["type"] == "tool_use"
    assert payload["messages"][2]["content"][0] == {
        "content": "readme contents",
        "is_error": False,
        "tool_use_id": "call-1",
        "type": "tool_result",
    }
    _assert_harness_notice_wire_text(payload["messages"][3]["content"][0]["text"])
    assert payload["messages"][4]["content"][0]["text"] == "inspection complete"


def test_codex_request_keeps_context_around_harness_notice() -> None:
    messages = _harness_notice_conversation()
    baseline = json.loads(codex_request_bytes(messages[:1], []))
    payload = json.loads(codex_request_bytes(messages, []))

    assert payload["instructions"].encode() == baseline["instructions"].encode()
    assert [
        item["role"] if "role" in item else item["type"]
        for item in payload["input"]
    ] == [
        "user",
        "function_call",
        "function_call_output",
        "user",
        "assistant",
    ]
    assert payload["input"][1]["call_id"] == "call-1"
    assert payload["input"][2]["call_id"] == "call-1"
    _assert_harness_notice_wire_text(payload["input"][3]["content"][0]["text"])
    assert payload["input"][4]["content"][0]["text"] == "inspection complete"


def test_ollama_request_keeps_context_around_harness_notice() -> None:
    messages = _harness_notice_conversation()
    baseline = json.loads(ollama_request_bytes(messages[:1], []))
    payload = json.loads(ollama_request_bytes(messages, []))
    wire_messages = payload["messages"]

    assert json.dumps(wire_messages[0], separators=(",", ":")).encode() == json.dumps(
        baseline["messages"][0], separators=(",", ":")
    ).encode()
    assert [message["role"] for message in wire_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert wire_messages[2]["tool_calls"][0]["function"]["name"] == "read"
    assert wire_messages[3]["tool_name"] == "read"
    _assert_harness_notice_wire_text(wire_messages[4]["content"])
    assert wire_messages[5]["content"] == "inspection complete"


async def collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


class RetryableProviderFailure(RuntimeError):
    code = "http_error"

    def __init__(
        self,
        message: str = "request failed",
        *,
        status_code: int | None = None,
        retry_after: float | None = 0.0,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.retryable = retryable


class AttemptBackend(CompletionBackend):
    def __init__(self, attempts: Sequence[Sequence[StreamEvent] | BaseException]) -> None:
        self.attempts = list(attempts)
        self.calls = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        attempt = self.attempts[self.calls]
        self.calls += 1
        if isinstance(attempt, BaseException):
            raise attempt
        for event in attempt:
            if event.type is StreamEventType.ERROR:
                yield event
                return
            yield event
        if attempt and attempt[-1].type is StreamEventType.MESSAGE_END:
            return
        raise RetryableProviderFailure()


class ParallelChildFailureBackend(OfflineBackend):
    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        prompt = next(
            (
                block.text
                for block in reversed(messages[-1].content)
                if isinstance(block, TextContent)
            ),
            "",
        )
        if prompt == "die":
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("child partial"),
            )
            raise ConnectionError("child connection dropped")
        if prompt == "live":
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(
                    MessageRole.ASSISTANT,
                    [TextContent("sibling complete")],
                ),
            )
            return
        if any(message.tool_result is not None for message in messages):
            self.model_result_ids = [
                message.tool_result.tool_call_id
                for message in messages
                if message.tool_result is not None
            ]
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(
                    MessageRole.ASSISTANT,
                    [TextContent("parent survived")],
                ),
            )
            return
        calls = [
            ToolCall(
                "child-dies",
                "agent",
                {"prompt": "die", "description": "failing child"},
            ),
            ToolCall(
                "child-lives",
                "agent",
                {"prompt": "live", "description": "healthy sibling"},
            ),
        ]
        message = Message(
            MessageRole.ASSISTANT,
            [TextContent("delegating"), *(ToolUseContent(call) for call in calls)],
        )
        yield StreamEvent(StreamEventType.MESSAGE_END, message=message)


@pytest.mark.asyncio
async def test_runtime_prepares_context_once_without_sync_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("hello")])])
    store = ConversationStore(tmp_path)
    calls = 0
    real_prepare = ContextAssembler._prepare_assembly

    def observed_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return real_prepare(self, *args, **kwargs)

    # test-contract: seam instrumentation verifies one runtime preparation.
    monkeypatch.setattr(ContextAssembler, "_prepare_assembly", observed_prepare)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())

    await collect(loop.run_turn("hi", origin=MessageOrigin.USER))

    assert calls == 1
    assert loop.context_assembler.last_context is not None
    assert backend.calls[0][0] == loop.context_assembler.last_context.messages
    await loop.close()
    store.close()


@pytest.mark.asyncio
async def test_runtime_compaction_start_precedes_durable_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("hello")])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    order: list[str] = []
    starts = 0
    assembler = loop.context_assembler
    message = Message(MessageRole.USER, [TextContent("prepared")])

    async def prepare_context(**kwargs):  # type: ignore[no-untyped-def]
        order.append("prepare")
        return True

    async def assemble(**kwargs):  # type: ignore[no-untyped-def]
        order.append("durable-compaction")
        assembler.last_context = AssembledContext([message], 1, compacted=True)
        return [message]

    monkeypatch.setattr(assembler, "prepare_context", prepare_context)
    monkeypatch.setattr(assembler, "assemble", assemble)
    events = await collect(loop.run_turn("hi", origin=MessageOrigin.USER))
    starts = sum(event.type is StreamEventType.COMPACTION_START for event in events)

    assert starts == 1
    assert order == ["prepare", "durable-compaction"]
    await loop.close()
    store.close()


@pytest.mark.asyncio
async def test_runtime_cancellation_after_compaction_start_discards_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("hello")])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    assembler = loop.context_assembler
    sentinel = object()

    async def prepare_context(**kwargs):  # type: ignore[no-untyped-def]
        assembler._preparation_owner._prepared = sentinel  # type: ignore[assignment]
        return True

    async def assemble(**kwargs):  # type: ignore[no-untyped-def]
        pytest.fail("durable assembly must not run after cancellation")

    monkeypatch.setattr(assembler, "prepare_context", prepare_context)
    monkeypatch.setattr(assembler, "assemble", assemble)
    run = loop.run_turn("hi", origin=MessageOrigin.USER)
    while True:
        event = await asyncio.wait_for(anext(run), 10)
        if event.type is StreamEventType.COMPACTION_START:
            break

    try:
        assert assembler._preparation_owner._prepared is sentinel
        await asyncio.wait_for(run.aclose(), 10)
        assert assembler._preparation_owner._prepared is None
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_single_turn_without_tools(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("hello")])])
    store = ConversationStore(tmp_path)

    events = await collect(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("hi", origin=MessageOrigin.USER))

    assert events[-1].type is StreamEventType.AGENT_END
    assert [message.role for message in branch_messages(store)] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]
    assert branch_messages(store)[-1].metadata["response_state"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "request_serializer"),
    [
        pytest.param("anthropic", anthropic_request_bytes, id="anthropic"),
        pytest.param("codex", codex_request_bytes, id="codex"),
        pytest.param("ollama", ollama_request_bytes, id="ollama"),
    ],
)
async def test_new_session_inbox_notification_is_actionable_provider_input(
    tmp_path: Path,
    provider: str,
    request_serializer,
) -> None:
    backend = FakeBackend(
        [ScriptedTurn([TextContent("acknowledged")])],
        request_serializer=request_serializer,
    )
    store = ConversationStore(tmp_path)
    notification, appended = store.append_inbox_notification_if_absent(
        "project-1", ["inbox-message-1"]
    )
    assert appended
    assert notification is not None
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await collect(loop.run_notification_turn())

    payload = json.loads(backend.request_bytes[0])
    expected_prefix = (
        f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n"
        "[zeta] background update: Background updates only. "
        "One line per new child completion or failure: acknowledge or act before "
        "the user request unless no reply is needed. Other updates only if relevant.\n"
    )
    if provider == "anthropic":
        notification_text = next(
            block["text"]
            for message in payload["messages"]
            for block in message["content"]
            if block.get("text", "").startswith(
                HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER
            )
        )
        assert payload["messages"][-1]["role"] == "user"
        assert all(
            not block.get("text", "").startswith(
                HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER
            )
            for block in payload["system"]
        )
    elif provider == "codex":
        notification_text = next(
            part["text"]
            for item in payload["input"]
            for part in item.get("content", [])
            if part.get("text", "").startswith(
                HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER
            )
        )
        assert payload["input"][-1]["role"] == "user"
        assert HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER not in payload["instructions"]
    else:
        assert payload["messages"][-1]["role"] == "user"
        notification_text = payload["messages"][-1]["content"]
    assert notification_text.startswith(expected_prefix)
    assert "project_inbox" in notification_text
    assert "inbox-message-1" in notification_text
    await loop.close()


@pytest.mark.asyncio
async def test_user_request_includes_one_child_completion_batch_with_instruction(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("response")])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        completion = seed_completion(store,
            "child-1",
            child_session_path="/tmp/child-1",
            description="background work",
            status="completed",
            text="done",
        )
        await collect(loop.run_turn("next request", origin=MessageOrigin.USER))

        (messages, _), = backend.calls
        assert any(
            message.role == MessageRole.USER
            and TextContent("next request") in message.content
            for message in messages
        )
        (batch,) = [
            message
            for message in messages
            if message.metadata.get("zeta_event") == "agent_notifications"
        ]
        assert batch.role == MessageRole.SYSTEM
        assert batch.metadata["zeta.step_delivery"]["notification_ids"] == [completion.id]
        (content,) = batch.content
        assert isinstance(content, TextContent)
        assert (
            "One line per new child completion or failure: acknowledge or act before "
            "the user request unless no reply is needed."
        ) in content.text.split("\n", 1)[0]
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_fake_usage_reports_cache_reads_on_consecutive_turns(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first")], usage={"output_tokens": 5}),
            ScriptedTurn([TextContent("second")], usage={"output_tokens": 5}),
            ScriptedTurn([TextContent("third")], usage={"output_tokens": 5}),
        ],
        request_serializer=anthropic_request_bytes,
    )
    loop = AgentLoop(backend, ConversationStore(tmp_path), tool_schemas=[], skill_catalog=SkillCatalog.empty())

    await collect(loop.run_turn("first prompt", origin=MessageOrigin.USER))
    assert loop.context_assembler.cache_read_input_tokens_this_session == 0
    await collect(loop.run_turn("second prompt", origin=MessageOrigin.USER))
    second_read = loop.context_assembler.cache_read_input_tokens_this_session
    assert second_read > 0
    await collect(loop.run_turn("third prompt", origin=MessageOrigin.USER))

    assert loop.context_assembler.cache_read_input_tokens_this_session > second_read
    assert loop.context_assembler.cache_creation_input_tokens_this_session > 0
    first_payload = json.loads(backend.request_bytes[0])
    assert first_payload["system"][0]["text"] == (
        "You are Claude Code, Anthropic's official CLI for Claude."
    )

    baseline_backend = FakeBackend(
        [
            ScriptedTurn([TextContent("same")], usage={"output_tokens": 1}),
            ScriptedTurn([TextContent("same")], usage={"output_tokens": 1}),
        ],
        request_serializer=anthropic_request_bytes,
    )
    same_request = [Message(MessageRole.USER, [TextContent("same")])]
    await collect(baseline_backend.complete(same_request, [], control=completion_control()))
    baseline_events = await collect(baseline_backend.complete(same_request, [], control=completion_control()))
    baseline_read = baseline_events[-1].data["usage"]["cache_read_input_tokens"]

    mutated_backend = FakeBackend(
        [
            ScriptedTurn([TextContent("same")], usage={"output_tokens": 1}),
            ScriptedTurn([TextContent("same")], usage={"output_tokens": 1}),
        ],
    )

    def mutate_first_request(
        messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> bytes:
        payload = anthropic_module.build_request_payload(
            messages,
            tool_schemas,
            model="claude-test",
            max_tokens=4096,
            thinking_budget=2048,
        )
        if not mutated_backend.request_bytes:
            payload["system"][0]["text"] += "x"
        return anthropic_module.serialize_request_payload(payload)

    mutated_backend.request_serializer = mutate_first_request
    await collect(mutated_backend.complete(same_request, [], control=completion_control()))
    changed_events = await collect(mutated_backend.complete(same_request, [], control=completion_control()))

    assert (
        changed_events[-1].data["usage"]["cache_read_input_tokens"]
        < baseline_read
    )


@pytest.mark.asyncio
async def test_unsigned_thinking_is_not_persisted_with_assistant_message(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [ScriptedTurn([ThinkingContent("partial"), TextContent("answer")])]
    )
    store = ConversationStore(tmp_path)

    await collect(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("hi", origin=MessageOrigin.USER))

    assert branch_messages(store)[-1].content == [TextContent("answer")]


@pytest.mark.asyncio
async def test_header_only_thinking_is_persisted_with_assistant_message(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [ScriptedTurn([ThinkingContent("")]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    await collect(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("hi", origin=MessageOrigin.USER))

    # Header-only thinking stays durable even though the empty turn is nudged.
    assert any(
        message.content == [ThinkingContent("")] for message in branch_messages(store)
    )


@pytest.mark.asyncio
async def test_tool_lifecycle_events_separate_approval_from_execution(
    tmp_path: Path,
) -> None:
    call = ToolCall("approval-live", "echo", {"value": "ok"})
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(store=store)
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    loop = AgentLoop(
        backend,
        store,
        tools={"echo": lambda arguments: arguments["value"]},
        approval_policy=policy,
        max_turns=1,
skill_catalog=SkillCatalog.empty(),
    )

    events: list[StreamEvent] = []
    async for event in loop.run_turn("start", origin=MessageOrigin.USER):
        events.append(event)
        if event.type is StreamEventType.TOOL_APPROVAL_START:
            assert policy.approve(call.id)

    lifecycle = [
        event.type
        for event in events
        if event.tool_call is not None and event.tool_call.id == call.id
    ]
    assert lifecycle == [
        StreamEventType.TOOL_APPROVAL_START,
        StreamEventType.TOOL_APPROVAL_END,
        StreamEventType.TOOL_EXECUTION_START,
        StreamEventType.TOOL_EXECUTION_END,
    ]


@pytest.mark.asyncio
async def test_default_system_prompt_is_zeta_identity(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("hello")])])
    store = ConversationStore(tmp_path)

    await collect(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("hi", origin=MessageOrigin.USER))

    assert backend.calls[0][0][0].content[0].text == load_identity(catalog=SkillCatalog.empty())


@pytest.mark.asyncio
async def test_empty_system_prompt_is_not_sent_to_backend(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("hello")])])
    store = ConversationStore(tmp_path)

    await collect(AgentLoop(backend, store, system_prompt="", skill_catalog=SkillCatalog.empty()).run_turn("hi", origin=MessageOrigin.USER))

    assert all(
        message.role is not MessageRole.SYSTEM for message in backend.calls[0][0]
    )


def test_validated_tool_result_joins_multiple_text_blocks() -> None:
    result = _validated_tool_result(
        {
            "content": [
                {"type": "text", "text": "one", "truncated": False, "full_size": 3},
                {"type": "text", "text": "two", "truncated": False, "full_size": 3},
            ],
            "isError": False,
            "structuredContent": None,
        },
        "call-1",
    )

    assert result.content == "one\ntwo"


def test_validated_tool_result_uses_utf8_bytes_in_truncation_marker() -> None:
    result = _validated_tool_result(
        {
            "content": [
                {"type": "text", "text": "é", "truncated": True, "full_size": 10}
            ],
            "isError": False,
            "structuredContent": None,
        },
        "call-1",
    )

    assert result.content == "é\n[truncated: 2 of 10 bytes]"


def test_validated_tool_result_has_no_marker_when_not_truncated() -> None:
    result = _validated_tool_result(
        {
            "content": [
                {"type": "text", "text": "é", "truncated": False, "full_size": 2}
            ],
            "isError": False,
            "structuredContent": None,
        },
        "call-1",
    )

    assert result.content == "é"


@pytest.mark.asyncio
async def test_agent_loop_preserves_mixed_tool_blocks(tmp_path: Path) -> None:
    call = ToolCall("mixed-1", "mixed", {})
    blocks = [
        {"type": "text", "text": "answer", "truncated": False, "full_size": 6},
        {
            "type": "image",
            "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg==",
            "mimeType": "image/png",
        },
        {
            "type": "resource",
            "resource": {"uri": "file:///tmp/note.txt", "text": "note"},
        },
    ]

    async def mixed(arguments: dict[str, object]) -> dict[str, object]:
        return {
            "content": blocks,
            "isError": False,
            "structuredContent": None,
        }

    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("mixed", mixed)

    await collect(AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result.content == (
        "answer\n[image block] media_type=image/png dimensions=1x1 bytes=70\n"
        "[resource: file:///tmp/note.txt]"
    )
    assert result.content_blocks == blocks
    replayed_result = backend.calls[1][0][-1].tool_result
    assert replayed_result is not None
    assert replayed_result.content_blocks == blocks


@pytest.mark.asyncio
async def test_agent_loop_rejects_invalid_block_metadata_before_persistence(
    tmp_path: Path,
) -> None:
    call = ToolCall("invalid-metadata-1", "invalid", {})

    async def invalid(arguments: dict[str, object]) -> dict[str, object]:
        return {
            "content": [
                {
                    "type": "image",
                    "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg==",
                    "mimeType": "image/png",
                    "annotations": {"extra": object()},
                }
            ],
            "isError": False,
            "structuredContent": None,
        }

    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("invalid", invalid)

    await collect(AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result.is_error is True
    assert "unsupported fields" in result.content
    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    assert branch_messages(reopened)[2].tool_result is not None


@pytest.mark.asyncio
async def test_catalog_search_completes_when_each_event_is_read_in_a_new_task(
    tmp_path: Path,
) -> None:
    call = ToolCall("discover", "mcp_discover", {"query": ""})
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[call]),
        ScriptedTurn([TextContent("done")]),
    ])
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    schemas = [schema for schema in registry.schemas if schema["name"] == call.name]
    assert "read" in {schema["name"] for schema in registry.schemas}
    loop = AgentLoop(
        backend, store, registry=registry, tool_schemas=schemas,
        skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True,
    )
    stream = loop.run_turn("search tools", origin=MessageOrigin.USER)
    events = []
    stream_error = None
    try:
        while True:
            # wait_for can await inline; schedule each read as a distinct task.
            event = await asyncio.wait_for(
                asyncio.ensure_future(anext(stream, None)), hang_guard(10)
            )
            if event is None:
                break
            events.append(event)
    except ValueError as exc:
        stream_error = exc
    finally:
        await stream.aclose()
        await loop.close()
        store.close()

    result = next(
        event.tool_result for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END
    )
    assert result is not None and not result.is_error
    assert [line.partition(":")[0] for line in result.content.splitlines()] == [call.name]
    assert events[-1].type == StreamEventType.AGENT_END, stream_error
    assert [event.data["turn"] for event in events if event.type is StreamEventType.TURN_END] == [1, 2]


@pytest.mark.asyncio
async def test_tool_call_then_next_completion(tmp_path: Path) -> None:
    first_call = ToolCall("call-1", "echo", {"value": "one"})
    second_call = ToolCall("call-2", "echo", {"value": "two"})
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("using tools")], [first_call, second_call]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path)

    async def echo(arguments: dict[str, str]) -> str:
        return arguments["value"]

    events = await collect(AgentLoop(backend, store, tools={"echo": echo}, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    assert [event.type for event in events] == [
        StreamEventType.AGENT_START,
        StreamEventType.TURN_START,
        StreamEventType.MESSAGE_START,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_END,
        StreamEventType.TOOL_EXECUTION_START,
        StreamEventType.TOOL_EXECUTION_END,
        StreamEventType.TOOL_EXECUTION_START,
        StreamEventType.TOOL_EXECUTION_END,
        StreamEventType.TURN_END,
        StreamEventType.TURN_START,
        StreamEventType.MESSAGE_START,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_END,
        StreamEventType.TURN_END,
        StreamEventType.AGENT_END,
    ]

    assert [message.role for message in branch_messages(store)] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.TOOL_RESULT,
        MessageRole.TOOL_RESULT,
        MessageRole.ASSISTANT,
    ]
    assert branch_messages(store)[1].metadata["response_state"] == "completed"
    assert branch_messages(store)[-1].metadata["response_state"] == "completed"
    assert [message.tool_result.content for message in backend.calls[1][0][-2:] if message.tool_result] == [
        "one",
        "two",
    ]


@pytest.mark.asyncio
async def test_bash_streams_in_order_and_persists_one_result(tmp_path: Path) -> None:
    call = ToolCall(
        "stream-1",
        "bash",
        {
            "cmd": (
                "printf 'one\\n'; sleep 0.05; "
                "printf 'two\\n'; sleep 0.05; printf 'three\\n'"
            )
        },
    )
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path)

    events = await collect(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    tool_events = [
        event
        for event in events
        if event.tool_call is not None and event.tool_call.id == call.id
    ]
    assert [event.type for event in tool_events] == [
        StreamEventType.TOOL_EXECUTION_START,
        StreamEventType.TOOL_EXECUTION_UPDATE,
        StreamEventType.TOOL_EXECUTION_UPDATE,
        StreamEventType.TOOL_EXECUTION_UPDATE,
        StreamEventType.TOOL_EXECUTION_END,
    ]
    assert [event.delta for event in tool_events[1:-1]] == [
        "one\n",
        "two\n",
        "three\n",
    ]

    results = [
        message.tool_result
        for message in branch_messages(store)
        if message.tool_result is not None
    ]
    assert len(results) == 1
    assert results[0].content == tool_events[-1].tool_result.content
    persisted_context = backend.calls[1][0]
    assert sum(message.tool_result is not None for message in persisted_context) == 1
    assert "tool_execution_update" not in json.dumps(
        [entry.to_dict() for entry in resident_entries(store)]
    )
    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    replayed_context = await ContextAssembler(reopened).assemble()
    assert sum(message.tool_result is not None for message in replayed_context) == 1


@pytest.mark.asyncio
async def test_stream_publisher_closes_before_delayed_output(tmp_path: Path) -> None:
    calls = [
        ToolCall("late-1", "stream", {}),
        ToolCall("late-2", "stream", {}),
    ]
    late_tasks: list[asyncio.Task[None]] = []
    backend = FakeBackend([ScriptedTurn(tool_calls=calls)])

    async def stream(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: ToolStreamPublisher,
    ) -> str:
        del arguments, abort_signal
        publisher.publish("now", "stdout")

        async def publish_late() -> None:
            await asyncio.sleep(0)
            publisher.publish("late", "stdout")

        late_tasks.append(asyncio.create_task(publish_late()))
        return "final"

    loop = AgentLoop(
        backend,
        ConversationStore(tmp_path),
        tools={"stream": stream},
        max_turns=1,
skill_catalog=SkillCatalog.empty(),
    )
    events = await collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await asyncio.gather(*late_tasks)

    for call in calls:
        tool_events = [event for event in events if event.tool_call == call]
        assert [event.type for event in tool_events] == [
            StreamEventType.TOOL_EXECUTION_START,
            StreamEventType.TOOL_EXECUTION_UPDATE,
            StreamEventType.TOOL_EXECUTION_END,
        ]
        assert tool_events[1].delta == "now"


@pytest.mark.asyncio
async def test_bash_streams_stdout_and_stderr_labels(tmp_path: Path) -> None:
    call = ToolCall(
        "split-1",
        "bash",
        {"cmd": "printf out; printf err >&2"},
    )
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    events = await collect(
        AgentLoop(
            backend,
            ConversationStore(tmp_path),
            max_turns=1,
skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    updates = [
        event
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE
    ]
    assert {event.data["stream"] for event in updates} == {"stdout", "stderr"}
    assert {event.delta for event in updates} == {"out", "err"}


@pytest.mark.asyncio
async def test_bash_stream_preserves_split_utf8_code_points(tmp_path: Path) -> None:
    call = ToolCall(
        "utf8-1",
        "bash",
        {"cmd": "printf '\\303'; sleep 0.03; printf '\\251'"},
    )
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    events = await collect(
        AgentLoop(
            backend,
            ConversationStore(tmp_path),
            max_turns=1,
skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    updates = [
        event
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE
    ]
    assert "".join(event.delta or "" for event in updates) == "é"
    assert all("�" not in (event.delta or "") for event in updates)


@pytest.mark.asyncio
async def test_bash_cancel_stops_updates_before_terminal_event(tmp_path: Path) -> None:
    call = ToolCall(
        "cancel-1",
        "bash",
        {"cmd": "printf first; sleep 5; printf second"},
    )
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    events: list[StreamEvent] = []

    async for event in loop.run_turn("start", origin=MessageOrigin.USER):
        events.append(event)
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            loop.abort()

    tool_events = [
        event
        for event in events
        if event.tool_call is not None and event.tool_call.id == call.id
    ]
    end_index = next(
        index
        for index, event in enumerate(tool_events)
        if event.type is StreamEventType.TOOL_EXECUTION_END
    )
    assert all(
        event.type is not StreamEventType.TOOL_EXECUTION_UPDATE
        for event in tool_events[end_index + 1 :]
    )
    assert tool_events[end_index].tool_result.is_error is True
    assert tool_events[end_index].tool_result.content == "tool execution canceled"
    results = [message.tool_result for message in branch_messages(store) if message.tool_result]
    assert len(results) == 1
    assert results[0].content == "tool execution canceled"
    assert "tool_execution_update" not in json.dumps(
        [entry.to_dict() for entry in resident_entries(store)]
    )


@pytest.mark.asyncio
async def test_streamed_message_log_is_cadence_stable(tmp_path: Path) -> None:
    async def run(cadence: str, root: Path) -> str:
        call = ToolCall("stable-1", "stream", {})

        async def stream(
            arguments: dict[str, object],
            abort_signal: object,
            publisher: ToolStreamPublisher,
        ) -> str:
            del arguments, abort_signal
            if cadence == "small":
                publisher.publish("a", "stdout")
                await asyncio.sleep(0.01)
                publisher.publish("b", "stdout")
            else:
                publisher.publish("ab", "stdout")
            return "ab"

        backend = FakeBackend(
            [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
        )
        store = ConversationStore(root)
        await collect(
            AgentLoop(backend, store, tools={"stream": stream}, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
        )
        messages = [
            entry.data["message"]
            for entry in resident_entries(store)
            if entry.type == "message"
        ]
        for message in messages:
            # wall-clock request and tool timing differ between any two runs
            message.get("metadata", {}).pop("request_timing", None)
            for key in ("started_at", "ended_at"):
                (message.get("tool_result") or {}).pop(key, None)
        return json.dumps(messages, sort_keys=True, separators=(",", ":"))

    small_chunks = await run("small", tmp_path / "small")
    large_chunks = await run("large", tmp_path / "large")
    assert small_chunks == large_chunks


@pytest.mark.asyncio
async def test_stream_update_queue_drops_oldest_without_truncating_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = ToolCall("burst-1", "stream", {})
    chunks = [f"chunk-{index}\n" for index in range(200)]
    final_text = "".join(chunks)
    loop_thread_id = threading.get_ident()
    original_sleep = time.sleep
    nonblocking_updates = 0
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent("done")])]
    )
    original_put_nowait = asyncio.Queue.put_nowait

    def put_nowait(queue: asyncio.Queue[object], item: object) -> None:
        nonlocal nonblocking_updates
        if (
            isinstance(item, StreamEvent)
            and item.type is StreamEventType.TOOL_EXECUTION_UPDATE
            and item.tool_call == call
        ):
            nonblocking_updates += 1
        original_put_nowait(queue, item)

    monkeypatch.setattr(asyncio.Queue, "put_nowait", put_nowait)

    original_put = asyncio.Queue.put

    def guard_stream_put(
        queue: asyncio.Queue[object], item: object
    ):
        if (
            isinstance(item, StreamEvent)
            and item.type is StreamEventType.TOOL_EXECUTION_UPDATE
            and item.tool_call == call
        ):
            raise AssertionError("stream publication used a blocking operation")
        return original_put(queue, item)

    monkeypatch.setattr(asyncio.Queue, "put", guard_stream_put)

    def guard_loop_thread_sleep(seconds: float) -> None:
        if threading.get_ident() == loop_thread_id:
            caller = "".join(traceback.format_stack(limit=8))
            raise AssertionError(
                "stream turn called time.sleep on the event loop thread; "
                f"seconds={seconds!r}\n{caller}"
            )
        original_sleep(seconds)

    monkeypatch.setattr(time, "sleep", guard_loop_thread_sleep)

    async def stream(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: ToolStreamPublisher,
    ) -> str:
        del arguments, abort_signal
        for chunk in chunks:
            publisher.publish(chunk, "stdout")
        return final_text

    events: list[StreamEvent] = []
    loop = AgentLoop(
        backend,
        ConversationStore(tmp_path),
        tools={"stream": stream},
        max_turns=1,
skill_catalog=SkillCatalog.empty(),
    )
    async for event in loop.run_turn("start", origin=MessageOrigin.USER):
        events.append(event)
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            # test-contract: latency preserve the consumer pacing that exercises queue retention
            await asyncio.sleep(0.001)

    updates = [
        event
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE
    ]
    end_events = [
        event
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END
    ]
    error_events = [
        event
        for event in events
        if event.type is StreamEventType.ERROR
    ]
    assert end_events, (
        "tool execution did not publish an end event; "
        f"events={[event.type.value for event in events]}, "
        f"errors={error_events}"
    )
    end = end_events[0]
    assert nonblocking_updates >= len(chunks)
    assert len(updates) == 128
    assert updates[0].delta == "chunk-72\n"
    assert updates[-1].delta == "chunk-199\n"
    assert end.tool_result.content == final_text


@pytest.mark.asyncio
async def test_parallel_cancellation_persists_resolved_results(tmp_path: Path) -> None:
    first_call = ToolCall("call-1", "first", {})
    second_call = ToolCall("call-2", "second", {})
    backend = FakeBackend([ScriptedTurn([], [first_call, second_call])])
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())

    async def first(arguments: dict[str, object]) -> str:
        return "one"

    async def second(arguments: dict[str, object]) -> str:
        return "two"

    registry.register("first", first, parallel_safe=True)
    registry.register("second", second, parallel_safe=True)
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())

    async def consume() -> None:
        async for event in loop.run_turn("start", origin=MessageOrigin.USER):
            if (
                event.type is StreamEventType.TOOL_EXECUTION_END
                and event.tool_call is not None
                and event.tool_call.id == first_call.id
            ):
                await asyncio.sleep(0)
                asyncio.current_task().cancel()

    task = asyncio.create_task(consume())
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)

    results = {
        message.tool_result.tool_call_id: message.tool_result
        for message in branch_messages(store)
        if message.tool_result is not None
    }
    assert results[first_call.id].content == "one"
    assert results[second_call.id].content == "two"
    assert not results[first_call.id].is_error
    assert not results[second_call.id].is_error


@pytest.mark.asyncio
async def test_parallel_dispatch_does_not_copy_tool_definitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())

    async def echo(arguments: dict[str, object]) -> str:
        return str(arguments["value"])

    registry.register("echo", echo, parallel_safe=True)
    loop = AgentLoop(FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty())
    copies = 0
    copy_definition = registry_module._copy_definition

    def counted_copy(*args: object) -> object:
        nonlocal copies
        copies += 1
        return copy_definition(*args)

    # test-contract: seam a schema deep copy per call shows only as time; count the copy seam.
    monkeypatch.setattr(registry_module, "_copy_definition", counted_copy)
    calls = [ToolCall(f"call-{index}", "echo", {"value": index}) for index in range(3)]
    try:
        events = [
            event
            async for event in dispatch_tool_calls(
                ToolBatchOutcome(loop, calls, _validated_tool_result)
            )
        ]
    finally:
        await loop.close()
        store.close()

    results = [
        event.tool_result.content
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_result is not None
    ]
    assert sorted(results) == ["0", "1", "2"]
    assert copies == 0, "tool dispatch copied a tool definition"


@pytest.mark.parametrize(
    "aborted_index",
    [0, 1],
    ids=["first-canceled", "second-canceled"],
)
@pytest.mark.asyncio
async def test_parallel_cancellation_errors_only_the_canceled_call(
    tmp_path: Path,
    aborted_index: int,
) -> None:
    calls = [
        ToolCall("call-1", "first", {}),
        ToolCall("call-2", "second", {}),
    ]
    backend = FakeBackend([ScriptedTurn([], calls)])
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    started = [asyncio.Event(), asyncio.Event()]
    completed = asyncio.Event()

    async def first(arguments: dict[str, object]) -> str:
        started[0].set()
        if aborted_index == 0:
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        completed.set()
        return "one"

    async def second(arguments: dict[str, object]) -> str:
        started[1].set()
        if aborted_index == 1:
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        completed.set()
        return "two"

    registry.register("first", first, parallel_safe=True)
    registry.register("second", second, parallel_safe=True)
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())
    task = asyncio.create_task(collect(loop.run_turn("start", origin=MessageOrigin.USER)))
    try:
        await asyncio.wait_for(started[0].wait(), 10)
        await asyncio.wait_for(started[1].wait(), 10)
        await asyncio.wait_for(completed.wait(), 10)
        await asyncio.sleep(0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)

        results = {
            message.tool_result.tool_call_id: message.tool_result.is_error
            for message in branch_messages(store)
            if message.tool_result is not None
        }
        # results are stored as calls end, so only the canceled call is an error
        assert results == {
            calls[0].id: aborted_index == 0,
            calls[1].id: aborted_index == 1,
        }
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        await loop.close()
        await registry.close()
        store.close()


@pytest.mark.asyncio
async def test_parallel_duplicate_ids_fail_before_dispatch(tmp_path: Path) -> None:
    calls = [
        ToolCall("same-id", "first", {}),
        ToolCall("same-id", "second", {}),
    ]
    backend = FakeBackend([ScriptedTurn([], calls)])
    store = ConversationStore(tmp_path)

    with pytest.raises(ValueError, match="duplicate tool call id"):
        await collect(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    assert not (store.session_dir / "agents").exists()


@pytest.fixture(scope="module")
def finalize_store_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("finalize-tool-results")


def reverse_completion_slots() -> list[ToolResult | None]:
    slots: list[ToolResult | None] = [None, None]
    slots[1] = ToolResult("call-2", "two")
    slots[0] = ToolResult("call-1", "one")
    return slots


@pytest.mark.parametrize(
    ("calls", "slots", "expected_contents", "expected_errors"),
    [
        pytest.param(
            [ToolCall("call-1", "first", {}), ToolCall("call-2", "second", {})],
            [ToolResult("call-1", "one"), ToolResult("call-2", "two")],
            ["one", "two"],
            [False, False],
            id="all-resolved-in-order",
        ),
        pytest.param(
            [ToolCall("call-1", "first", {}), ToolCall("call-2", "second", {})],
            reverse_completion_slots(),
            ["one", "two"],
            [False, False],
            id="all-resolved-reverse-completion",
        ),
        pytest.param(
            [
                ToolCall("call-1", "first", {}),
                ToolCall("call-2", "second", {}),
                ToolCall("call-3", "third", {}),
            ],
            [ToolResult("call-1", "one"), None, ToolResult("call-3", "three")],
            ["one", "tool execution canceled", "three"],
            [False, True, False],
            id="mixed-real-and-canceled",
        ),
        pytest.param(
            [ToolCall("same-id", "first", {}), ToolCall("same-id", "second", {})],
            [ToolResult("same-id", "one"), ToolResult("same-id", "two")],
            ["one", "two"],
            [False, False],
            id="duplicate-ids",
        ),
        pytest.param([], [], [], [], id="zero-calls"),
        pytest.param(
            [ToolCall("call-1", "first", {})],
            [None],
            ["tool execution canceled"],
            [True],
            id="one-canceled-call",
        ),
    ],
)
def test_finalize_tool_results(
    finalize_store_path: Path,
    calls: list[ToolCall],
    slots: list[ToolResult | None],
    expected_contents: list[str],
    expected_errors: list[bool],
) -> None:
    loop = AgentLoop(FakeBackend([]), ConversationStore(finalize_store_path), skill_catalog=SkillCatalog.empty())

    results = loop._finalize_tool_results(calls, slots)

    assert [result.content for result in results] == expected_contents
    assert [result.is_error for result in results] == expected_errors
    persisted = [
        message.tool_result
        for message in branch_messages(loop.store)
        if message.tool_result is not None
    ]
    assert [result.content for result in persisted] == expected_contents


@pytest.mark.asyncio
async def test_parallel_results_persist_as_each_ends_and_reach_the_model_in_call_order(
    tmp_path: Path,
) -> None:
    first_call = ToolCall("call-1", "first", {})
    second_call = ToolCall("call-2", "second", {})
    backend = FakeBackend(
        [ScriptedTurn([], [first_call, second_call]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    second_ended = asyncio.Event()

    async def first(arguments: dict[str, object]) -> str:
        await asyncio.wait_for(second_ended.wait(), 10)
        return "one"

    async def second(arguments: dict[str, object]) -> str:
        return "two"

    async def run() -> list[StreamEvent]:
        seen: list[StreamEvent] = []
        async for event in loop.run_turn("start", origin=MessageOrigin.USER):
            seen.append(event)
            if (
                event.type is StreamEventType.TOOL_EXECUTION_END
                and event.tool_call is not None
                and event.tool_call.id == second_call.id
            ):
                second_ended.set()
        return seen

    registry.register("first", first, parallel_safe=True)
    registry.register("second", second, parallel_safe=True)
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())
    try:
        events = await asyncio.wait_for(run(), 10)
        stored = [
            message.tool_result.tool_call_id
            for message in branch_messages(store)
            if message.tool_result is not None
        ]
    finally:
        await loop.close()
        await registry.close()
        store.close()

    ended = [
        event.tool_call.id
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call is not None
    ]
    # each result is written and announced when its call ends
    assert stored == ended == [second_call.id, first_call.id]
    request = backend.calls[1][0]
    sent = [
        (message.tool_result.tool_call_id, message.tool_result.content)
        for message in request
        if message.tool_result is not None
    ]
    assert sent == [(first_call.id, "one"), (second_call.id, "two")]


@pytest.mark.asyncio
async def test_tool_error_is_a_result_and_loop_continues(tmp_path: Path) -> None:
    call = ToolCall("call-1", "fail", {})
    backend = FakeBackend(
        [ScriptedTurn([], [call]), ScriptedTurn([TextContent("recovered")])]
    )
    store = ConversationStore(tmp_path)

    async def fail(arguments: dict[str, str]) -> str:
        raise RuntimeError("tool broke")

    events = await collect(AgentLoop(backend, store, tools={"fail": fail}, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    result = branch_messages(store)[2].tool_result
    assert result is not None and result.is_error
    assert "tool broke" in result.content
    assert events[-1].type is StreamEventType.AGENT_END


@pytest.mark.asyncio
async def test_wrong_tool_result_id_becomes_expected_error_result(tmp_path: Path) -> None:
    call = ToolCall("expected", "echo", {})
    backend = FakeBackend(
        [ScriptedTurn([], [call]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    def echo(arguments: dict[str, object]) -> ToolResult:
        return ToolResult("wrong", "bad result")

    await collect(AgentLoop(backend, store, tools={"echo": echo}, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result.tool_call_id == "expected"
    assert result.is_error
    assert "mismatch" in result.content


@pytest.mark.asyncio
async def test_wrong_typed_tool_result_becomes_valid_error_result(tmp_path: Path) -> None:
    call = ToolCall("expected", "echo", {})
    backend = FakeBackend(
        [ScriptedTurn([], [call]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    def echo(arguments: dict[str, object]) -> ToolResult:
        return ToolResult(call.id, 123)  # type: ignore[arg-type]

    await collect(AgentLoop(backend, store, tools={"echo": echo}, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result.tool_call_id == call.id
    assert result.is_error
    assert "invalid tool result" in result.content
    assert branch_messages(ConversationStore(tmp_path, session_id=store.session_id))


@pytest.mark.parametrize("output", [None, 123, {"value": "bad"}])
@pytest.mark.asyncio
async def test_invalid_tool_handler_output_becomes_error_result(
    tmp_path: Path,
    output: object,
) -> None:
    call = ToolCall("expected", "echo", {})
    backend = FakeBackend(
        [ScriptedTurn([], [call]), ScriptedTurn([TextContent("done")])]
    )
    store = ConversationStore(tmp_path)

    def echo(arguments: dict[str, object]) -> object:
        return output

    await collect(AgentLoop(backend, store, tools={"echo": echo}, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result.tool_call_id == call.id
    assert result.is_error
    assert "invalid tool handler result" in result.content


async def close_after(
    events: AsyncIterator[StreamEvent],
    event_type: StreamEventType,
) -> list[StreamEvent]:
    seen: list[StreamEvent] = []
    async for event in events:
        seen.append(event)
        if event.type is event_type:
            await events.aclose()
            break
    return seen


@pytest.mark.asyncio
async def test_aclose_after_message_update_persists_partial_state(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn([TextContent("partial")])],
        close_error=RuntimeError("close failed"),
    )
    store = ConversationStore(tmp_path)

    stream = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    await close_after(
        stream,
        StreamEventType.MESSAGE_UPDATE,
    )

    assert backend.completion_close_count == 1
    assert [message.role for message in branch_messages(store)] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]
    assert branch_messages(store)[-1].content[0].text == "partial"


@pytest.mark.asyncio
async def test_aclose_after_message_end_persists_complete_state(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn([TextContent("complete")])],
        close_error=RuntimeError("close failed"),
    )
    store = ConversationStore(tmp_path)

    await close_after(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER),
        StreamEventType.MESSAGE_END,
    )

    assert branch_messages(store)[-1].content[0].text == "complete"


@pytest.mark.asyncio
async def test_aclose_during_active_tool_persists_canceled_result(tmp_path: Path) -> None:
    call = ToolCall("active-close", "blocked", {})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    store = ConversationStore(tmp_path)
    started = asyncio.Event()

    async def blocked(arguments: dict[str, object]) -> str:
        del arguments
        started.set()
        await asyncio.wait_for(asyncio.Event().wait(), 10)
        return "unreachable"

    stream = AgentLoop(
        backend,
        store,
        tools={"blocked": blocked},
        max_turns=1,
skill_catalog=SkillCatalog.empty(),
    ).run_turn("start", origin=MessageOrigin.USER)
    async for event in stream:
        if event.type is StreamEventType.TOOL_EXECUTION_START:
            await asyncio.wait_for(started.wait(), 10)
            await stream.aclose()
            break

    result = branch_messages(store)[-1].tool_result
    assert result is not None
    assert result.content == "tool execution canceled"
    assert result.is_error is True


@pytest.mark.asyncio
async def test_plain_async_iterator_completes_without_aclose(tmp_path: Path) -> None:
    class PlainCompletion:
        def __init__(self) -> None:
            self.events = [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    content=TextContent("plain"),
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(
                        MessageRole.ASSISTANT,
                        [TextContent("plain")],
                    ),
                ),
            ]
            self.index = 0

        def __aiter__(self) -> "PlainCompletion":
            return self

        async def __anext__(self) -> StreamEvent:
            if self.index == len(self.events):
                raise StopAsyncIteration
            event = self.events[self.index]
            self.index += 1
            return event

    class PlainBackend(CompletionBackend):
        @owned_completion
        def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            return PlainCompletion()

    events = await collect(
        AgentLoop(PlainBackend(), ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert all(event.type is not StreamEventType.ERROR for event in events)
    assert events[-1].type is StreamEventType.AGENT_END


@pytest.mark.asyncio
async def test_cancellation_persists_partial_state(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn([TextContent("partial"), TextContent("more")], delay=0.1)],
        close_error=RuntimeError("close failed"),
    )
    store = ConversationStore(tmp_path)
    update_seen = asyncio.Event()

    async def collect_after_update() -> None:
        async for event in AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER):
            if event.type is StreamEventType.MESSAGE_UPDATE:
                update_seen.set()

    task = asyncio.create_task(collect_after_update())
    await asyncio.wait_for(update_seen.wait(), timeout=10)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
    assert backend.completion_close_count == 1
    assert len(branch_messages(store)) == 2
    assert branch_messages(store)[-1].role is MessageRole.ASSISTANT


@pytest.mark.asyncio
async def test_cancellation_keeps_control_error_when_partial_persist_fails(
    tmp_path: Path,
) -> None:
    class WaitingBackend(CompletionBackend):
        def __init__(self) -> None:
            self.update_seen = asyncio.Event()

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("partial"),
            )
            self.update_seen.set()
            await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")

    backend = WaitingBackend()
    store = ConversationStore(tmp_path)
    task = asyncio.create_task(collect(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)))
    await await_or_fail(backend.update_seen.wait(), what="backend.update_seen.wait()")

    with patch.object(
        store,
        "append_message",
        side_effect=OSError("disk full"),
    ), warnings.catch_warnings():
        warnings.simplefilter("error")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="task")


@pytest.mark.asyncio
async def test_aclose_keeps_control_error_when_partial_persist_fails(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    stream = AgentLoop(
        FakeBackend([ScriptedTurn([TextContent("partial")])]),
        store,
skill_catalog=SkillCatalog.empty(),
    ).run_turn("start", origin=MessageOrigin.USER)

    async for event in stream:
        if event.type is StreamEventType.MESSAGE_UPDATE:
            with patch.object(
                store,
                "append_message",
                side_effect=OSError("disk full"),
            ), warnings.catch_warnings():
                warnings.simplefilter("error")
                await stream.aclose()
            break


@pytest.mark.asyncio
async def test_max_turns_stops(tmp_path: Path) -> None:
    call = ToolCall("call-1", "echo", {})
    backend = FakeBackend([ScriptedTurn([], [call]), ScriptedTurn([], [call])])
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(backend, store, tools={"echo": lambda arguments: "ok"}, max_turns=1, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert events[-2].type is StreamEventType.ERROR
    assert events[-2].error is not None
    assert events[-2].error.code == "max_turns"
    assert len(backend.calls) == 1


@pytest.mark.asyncio
async def test_truncated_stream_persists_stop_reason_metadata(tmp_path: Path) -> None:
    class TruncatedBackend(CompletionBackend):
        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("partial")]),
                data={
                    "truncated": True,
                    "stop_reason": "max_tokens",
                    "usage": {"output_tokens": 37},
                },
            )
            raise ConnectionError("stream disconnected")

    store = ConversationStore(tmp_path)
    backend = TruncatedBackend()
    backend._completion_wait = _retry_now

    await collect(
        AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    partial = branch_messages(store)[-1]
    assert partial.content == [TextContent("partial")]
    assert partial.metadata["stop_reason"] == "max_tokens"
    assert partial.metadata["output_tokens"] == 37
    assert partial.metadata["turn_failed"] is True




@pytest.mark.asyncio
async def test_discarded_partial_is_not_finalized_when_stream_then_ends(
    tmp_path: Path,
) -> None:
    class PartialOnlyRetryBackend(CompletionBackend):
        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="discard me")
            yield StreamEvent(
                StreamEventType.RETRY,
                data={"text": "retrying"},
            )
            yield StreamEvent(StreamEventType.ASSISTANT_RESET)

    store = ConversationStore(tmp_path)
    backend = PartialOnlyRetryBackend()
    backend._completion_wait = _retry_now
    events = await collect(
        AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert not any(
        event.type is StreamEventType.MESSAGE_END
        and event.message is not None
        and event.message.content == [TextContent("discard me")]
        for event in events
    )
    assert all(
        message.content != [TextContent("discard me")] for message in branch_messages(store)
    )


@pytest.mark.asyncio
async def test_canceled_turn_persists_stop_reason_metadata(tmp_path: Path) -> None:
    class WaitingAfterMetadataBackend(CompletionBackend):
        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("partial")]),
                data={
                    "truncated": True,
                    "stop_reason": "max_tokens",
                    "usage": {"output_tokens": 23},
                },
            )
            await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")

    store = ConversationStore(tmp_path)
    metadata_seen = asyncio.Event()

    async def consume() -> None:
        async for event in AgentLoop(
            WaitingAfterMetadataBackend(), store, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER):
            if event.type is StreamEventType.MESSAGE_END:
                metadata_seen.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(metadata_seen.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="task")

    partial = branch_messages(store)[-1]
    assert partial.content == [TextContent("partial")]
    assert partial.metadata["stop_reason"] == "max_tokens"
    assert partial.metadata["output_tokens"] == 23
    assert partial.metadata["response_state"] == "aborted"


@pytest.mark.asyncio
async def test_backend_error_is_typed_and_user_state_is_persisted(tmp_path: Path) -> None:
    class BrokenBackend(CompletionBackend):
        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            raise RuntimeError("backend broke")
            yield

    store = ConversationStore(tmp_path)
    events = await collect(AgentLoop(BrokenBackend(), store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    assert events[-2].type is StreamEventType.ERROR
    assert events[-2].error is not None
    assert events[-2].error.code == "backend_error"
    messages = branch_messages(store)
    assert len(messages) == 2
    assert messages[-1].metadata["turn_failed"] is True
    assert messages[-1].metadata["turn_error"]["code"] == "backend_error"
    assert messages[-1].metadata["response_state"] == "failed"


@pytest.mark.asyncio
async def test_slow_context_assembly_does_not_exhaust_retry_budget(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    store = ConversationStore(tmp_path)
    assembler = ContextAssembler(store, backend=backend)
    original_assemble = assembler.assemble
    now = [0.0]

    async def slow_assemble(*args, **kwargs):
        messages = await original_assemble(*args, **kwargs)
        now[0] += 61.0
        return messages

    assembler.assemble = slow_assemble  # type: ignore[method-assign]
    with patch(
        "zeta.providers.must_complete_close.time.monotonic", side_effect=lambda: now[0]
    ):
        events = await collect(
            AgentLoop(
                backend,
                store,
                context_assembler=assembler,
                skill_catalog=SkillCatalog.empty(),
            ).run_turn("start", origin=MessageOrigin.USER)
        )

    assert len(backend.calls) == 1
    assert not any(event.type is StreamEventType.ERROR for event in events)






@pytest.mark.asyncio
async def test_child_backend_build_runs_off_loop_and_retries_server_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = 0

    def sse(events: list[dict[str, object]]) -> str:
        return "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
            for event in events
        )

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            events = [
                {"type": "response.created", "response": {"id": "failed"}},
                {
                    "type": "response.failed",
                    "response": {
                        "error": {"code": "server_error", "message": "provider failed"}
                    },
                },
            ]
        else:
            events = [
                {"type": "response.created", "response": {"id": "success"}},
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "message", "id": "message", "role": "assistant"},
                },
                {
                    "type": "response.content_part.added",
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text"},
                },
                {
                    "type": "response.output_text.done",
                    "output_index": 0,
                    "content_index": 0,
                    "text": "done",
                },
                {
                    "type": "response.content_part.done",
                    "output_index": 0,
                    "content_index": 0,
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "message",
                        "id": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "done"}],
                    },
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "success",
                        "status": "completed",
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    },
                },
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse(events),
            request=request,
        )

    class TokenStore:
        path = tmp_path / "codex.json"

        async def access_token(self, _client: httpx.AsyncClient) -> str:
            encode = lambda value: base64.urlsafe_b64encode(
                json.dumps(value).encode()
            ).decode().rstrip("=")
            return ".".join(
                (
                    encode({"alg": "none"}),
                    encode(
                        {
                            "exp": 4_000_000_000,
                            "https://api.openai.com/auth": {
                                "chatgpt_account_id": "account-test"
                            },
                        }
                    ),
                    encode({"signature": "fixture"}),
                )
            )

        def auth_headers(self, token: str) -> dict[str, str]:
            return CodexCredentialDriver().auth_headers(token)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    child_backend = codex_module.CodexBackend(
        client=client, token_store=TokenStore(), diagnostics_path=None
    )
    child_backend._completion_wait = _retry_now
    resolved_off_loop = False

    def resolve_child_backend(_loop, _model, *, pinned_context=None):
        nonlocal resolved_off_loop
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        resolved_off_loop = True
        return child_backend, None

    monkeypatch.setattr(
        agent_runner_module, "resolve_child_backend", resolve_child_backend
    )
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "session"),
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
    )
    loop.account_context = SimpleNamespace(
        child_snapshot=lambda _provider, _model=None, spread=False: None, spawn_hold_refusal=lambda _provider: None
    )
    call = ToolCall(
        "agent-1",
        "agent",
        {
            "prompt": "do the work",
            "description": "retry child",
            "model": "gpt-5.6-sol",
            "background": False,
        },
    )

    result = await loop._run_agent_tool(
        call, call.arguments, AbortSignal(), None
    )

    assert resolved_off_loop
    assert requests == 2, result
    assert result["isError"] is False
    assert result["content"][0]["text"].startswith("done")
    await loop.close()
    await client.aclose()


@pytest.mark.asyncio
async def test_server_error_after_completed_tool_call_is_not_retried(tmp_path: Path) -> None:
    failure = codex_module.CodexStreamError(
        "server_error: stream error", code="server_error", retryable=True
    )
    class Backend(CompletionBackend):
        calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            self.calls += 1
            yield StreamEvent(StreamEventType.MESSAGE_START)
            if self.calls == 1:
                yield StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(
                        MessageRole.ASSISTANT,
                        [ToolUseContent(ToolCall("tool-1", "echo", {}))],
                    ),
                )
                raise failure
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
            )

    backend = Backend()
    store = ConversationStore(tmp_path)
    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn(
            "start", origin=MessageOrigin.USER
        )
    )
    assert backend.calls == 2
    assert not any(event.type is StreamEventType.RETRY for event in events)


@pytest.mark.asyncio
async def test_retry_after_midstream_request_failed_succeeds(tmp_path: Path) -> None:
    backend = AttemptBackend(
        [
            [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    content=TextContent("discard me"),
                ),
            ],
            [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    content=TextContent("final"),
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("final")]),
                ),
            ],
        ]
    )
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 2
    assert [message.content for message in branch_messages(store)] == [
        [TextContent("start")],
        [TextContent("final")],
    ]
    retry = next(event for event in events if event.type is StreamEventType.RETRY)
    assert retry.data["kind"] == "provider_retry"
    assert retry.data["attempt"] == 2
    assert retry.data["reason"] == "http_error"
    assert "discard_partial" not in retry.data
    reset_index = next(
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.ASSISTANT_RESET
    )
    final_index = next(
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.MESSAGE_UPDATE
        and event.content == TextContent("final")
    )
    assert reset_index < final_index
    assert branch_messages(store)[-1].metadata["provider_retries"] == [
        {
            "attempt": 2,
            "reason": "http_error",
            "delay": 0.0,
            "decision": "retried",
        }
    ]


@pytest.mark.asyncio
async def test_retry_after_codex_stream_error_retryable(tmp_path: Path) -> None:
    failure = codex_module.CodexStreamError(
        "Codex output item completed with open blocks",
        retryable=True,
    )
    class RetryingCodexBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            self.calls += 1
            yield StreamEvent(StreamEventType.MESSAGE_START)
            if self.calls == 1:
                raise failure
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
            )

    backend = RetryingCodexBackend()
    backend._completion_wait = _retry_now

    await collect(
        AgentLoop(
            backend,
            ConversationStore(tmp_path),
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 2


@pytest.mark.asyncio
async def test_stall_after_partial_tool_call_delta_is_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    class StallError(RetryableProviderFailure):
        is_stall = True
        stall_seconds = 90.0

    class PartialToolCallBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            nonlocal now
            del messages, tool_schemas
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(StreamEventType.MESSAGE_START)
                yield StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    content=ThinkingContent("checking"),
                )
                yield StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    tool_call=ToolCall("echo-1", "echo", {"value": "part"}),
                    data={"tool_call_delta": '{"value":"part', "index": 1},
                )
                now += 90.0
                raise StallError("Codex stream stalled for 90s", retry_after=0.0)
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("recovered")]),
            )

    backend = PartialToolCallBackend()
    store = ConversationStore(tmp_path)
    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 2
    assert any(event.type is StreamEventType.ASSISTANT_RESET for event in events)
    assert branch_messages(store)[-1].content == [TextContent("recovered")]
    assert branch_messages(store)[-1].metadata["provider_retries"] == [
        {
            "attempt": 2,
            "reason": "http_error",
            "delay": 0.0,
            "decision": "retried",
        }
    ]


@pytest.mark.asyncio
async def test_stall_after_text_delta_is_retried_with_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    class StallError(RetryableProviderFailure):
        is_stall = True
        stall_seconds = 90.0

    class TextThenStallBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            nonlocal now
            del messages, tool_schemas
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(StreamEventType.MESSAGE_START)
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="discard me")
                now += 90.0
                raise StallError("Codex stream stalled for 90s", retry_after=0.0)
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("keep me")]),
            )

    backend = TextThenStallBackend()
    store = ConversationStore(tmp_path)
    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 2
    reset_index = next(
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.ASSISTANT_RESET
    )
    final_index = next(
        index
        for index, event in enumerate(events)
        if event.type is StreamEventType.MESSAGE_END
    )
    assert reset_index < final_index
    assert branch_messages(store)[-1].content == [TextContent("keep me")]


@pytest.mark.asyncio
async def test_stall_after_completed_tool_call_is_not_retried(tmp_path: Path) -> None:
    call = ToolCall("echo-1", "echo", {"value": "once"})
    backend = AttemptBackend(
        [
            [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    tool_call=call,
                    data={"tool_call_completed": True},
                ),
            ],
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("wrong")]),
                )
            ],
        ]
    )
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 1
    assert not any(event.type is StreamEventType.RETRY for event in events)
    assert events[-2].type is StreamEventType.ERROR
    assert branch_messages(store)[-1].metadata["provider_retries"] == [
        {"decision": "skipped-after-output", "reason": "tool_call_completed"}
    ]


@pytest.mark.asyncio
async def test_stall_after_completed_parallel_call_is_not_retried(tmp_path: Path) -> None:
    backend = AttemptBackend(
        [
            [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    data={"tool_call_completed": True, "index": 0},
                ),
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    tool_call=ToolCall("echo-2", "echo", {"value": "partial"}),
                    data={"tool_call_delta": '{"value":"partial', "index": 1},
                ),
            ],
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("wrong")]),
                )
            ],
        ]
    )
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 1
    assert not any(event.type is StreamEventType.RETRY for event in events)
    assert branch_messages(store)[-1].metadata["provider_retries"] == [
        {"decision": "skipped-after-output", "reason": "tool_call_completed"}
    ]


@pytest.mark.asyncio
async def test_stall_after_two_partial_parallel_calls_is_retried(tmp_path: Path) -> None:
    partial_calls = [
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            tool_call=ToolCall(f"echo-{index}", "echo", {"value": "partial"}),
            data={"tool_call_delta": '{"value":"partial', "index": index},
        )
        for index in range(2)
    ]
    backend = AttemptBackend(
        [
            [StreamEvent(StreamEventType.MESSAGE_START), *partial_calls],
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("recovered")]),
                )
            ],
        ]
    )
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 2
    assert any(event.type is StreamEventType.ASSISTANT_RESET for event in events)
    assert branch_messages(store)[-1].content == [TextContent("recovered")]


@pytest.mark.asyncio
async def test_failure_after_dispatched_tool_call_retries_without_reexecuting(
    tmp_path: Path,
) -> None:
    # the completion after a committed tool call is a new logical completion
    # with a fresh retry budget; retrying it never repeats the committed tool.
    call = ToolCall("echo-1", "echo", {"value": "once"})
    backend = AttemptBackend(
        [
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(
                        MessageRole.ASSISTANT,
                        [ToolUseContent(call)],
                    ),
                )
            ],
            RetryableProviderFailure(),
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
                )
            ],
        ]
    )
    executions: list[str] = []
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(
            backend,
            store,
            tools={"echo": lambda arguments: executions.append(arguments["value"]) or "ok"},
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    )

    assert executions == ["once"]
    assert backend.calls == 3
    assert [event.type for event in events].count(StreamEventType.RETRY) == 1
    assert branch_messages(store)[-1].content == [TextContent("done")]


@pytest.mark.asyncio
async def test_stall_after_approval_request_is_not_retried(tmp_path: Path) -> None:
    call = ToolCall("echo-1", "echo", {"value": "once"})
    backend = AttemptBackend(
        [
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                )
            ]
        ]
    )
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(default="ask", store=store)
    turn = AgentLoop(
        backend,
        store,
        tools={"echo": lambda arguments: arguments["value"]},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    ).run_turn("start", origin=MessageOrigin.USER)
    events: list[StreamEvent] = []

    try:
        async for event in turn:
            events.append(event)
            if event.type is StreamEventType.TOOL_APPROVAL_START:
                break
    finally:
        await turn.aclose()

    assert backend.calls == 1
    assert events[-1].type is StreamEventType.TOOL_APPROVAL_START
    assert not any(event.type is StreamEventType.RETRY for event in events)
    assistant = next(
        message for message in branch_messages(store) if message.role is MessageRole.ASSISTANT
    )
    assert assistant.content == [ToolUseContent(call)]


@pytest.mark.asyncio
async def test_no_retry_after_user_abort(tmp_path: Path) -> None:
    signal = AbortSignal()

    class AbortingBackend(CompletionBackend):
        calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            self.calls += 1
            signal.abort()
            raise RetryableProviderFailure()
            yield

    backend = AbortingBackend()
    events = await collect(
        AgentLoop(
            backend,
            ConversationStore(tmp_path),
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER, abort_signal=signal)
    )

    assert backend.calls == 1
    assert not any(event.type is StreamEventType.RETRY for event in events)


@pytest.mark.asyncio
async def test_abort_during_backoff_keeps_ui_and_store_consistent(
    tmp_path: Path,
) -> None:
    async def blocked_sleep(delay: float) -> None:
        del delay
        await await_or_fail(asyncio.Event().wait(), what="asyncio.Event().wait()")

    signal = AbortSignal()
    retry_seen = asyncio.Event()
    backend = AttemptBackend(
        [
            [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="keep me"),
            ],
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("wrong")]),
                )
            ],
        ]
    )
    backend._completion_wait = blocked_sleep
    store = ConversationStore(tmp_path)
    events: list[StreamEvent] = []

    async def consume() -> None:
        async for event in AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty()
        ).run_turn("start", origin=MessageOrigin.USER, abort_signal=signal):
            events.append(event)
            if event.type is StreamEventType.RETRY:
                retry_seen.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(retry_seen.wait(), timeout=10)
    signal.abort()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)

    retry = next(event for event in events if event.type is StreamEventType.RETRY)
    assert retry.data.get("discard_partial") is not True
    assert any(event.type.value == "assistant_reset" for event in events)
    assert backend.calls == 1
    assert [message.role for message in branch_messages(store)] == [MessageRole.USER]


@pytest.mark.asyncio
async def test_retry_budget_exhausted_fails_with_original_error(tmp_path: Path) -> None:
    backend = AttemptBackend(
        [
            [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("http_error", "first failure"),
                    data={"retryable": True, "retry_after": 0.0},
                ),
            ],
            *[
                [
                    StreamEvent(StreamEventType.MESSAGE_START),
                    StreamEvent(
                        StreamEventType.ERROR,
                        error=ErrorInfo("http_error", f"failure {number}"),
                        data={"retryable": True, "retry_after": 0.0},
                    ),
                ]
                for number in range(2, 6)
            ],
        ]
    )
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 5
    assert sum(event.type is StreamEventType.RETRY for event in events) == 4
    assert events[-2].error is not None
    assert events[-2].error.message == "first failure"
    assert branch_messages(store)[-1].metadata["turn_error"]["message"] == "first failure"


@pytest.mark.asyncio
async def test_account_lock_exhaustion_is_recoverable_on_next_turn(
    tmp_path: Path,
) -> None:
    backend = AttemptBackend(
        [
            *[AccountCredentialLockTimeoutError() for _ in range(5)],
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(
                        MessageRole.ASSISTANT,
                        [TextContent("still alive")],
                    ),
                )
            ],
        ]
    )

    async def no_wait(_delay: float) -> None:
        return None

    backend._completion_wait = no_wait
    loop = AgentLoop(
        backend,
        ConversationStore(tmp_path),
        skill_catalog=SkillCatalog.empty(),
    )
    failed = await collect(loop.run_turn("first", origin=MessageOrigin.USER))
    recovered = await collect(loop.run_turn("second", origin=MessageOrigin.USER))

    assert backend.calls == 6
    assert sum(event.type is StreamEventType.RETRY for event in failed) == 4
    assert failed[-2].error is not None
    assert failed[-2].error.code == "account_lock_timeout"
    assert not any(event.type is StreamEventType.ERROR for event in recovered)
    assert recovered[-2].message is not None
    assert recovered[-2].message.content == [TextContent("still alive")]


@pytest.mark.asyncio
async def test_429_retry_after_honored(tmp_path: Path) -> None:
    backend = AttemptBackend(
        [
            [
                StreamEvent(StreamEventType.MESSAGE_START),
                StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("http_error", "rate limited", status_code=429),
                    data={"retryable": True, "retry_after": 1.25},
                ),
            ],
            [
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
                )
            ],
        ]
    )

    with patch("zeta.runtime.loop._completion.asyncio.sleep") as sleep:
        await collect(
            AgentLoop(
                backend,
                ConversationStore(tmp_path),
                skill_catalog=SkillCatalog.empty(),
            ).run_turn("start", origin=MessageOrigin.USER)
        )

    sleep.assert_any_await(1.25)


@pytest.mark.asyncio
async def test_child_agent_survives_transient_provider_error(tmp_path: Path) -> None:
    call = ToolCall(
        "child-1",
        "agent",
        {"prompt": "child work", "description": "retrying child"},
    )

    class RetryingChildBackend(OfflineBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(
                        MessageRole.ASSISTANT,
                        [ToolUseContent(call)],
                    ),
                )
                return
            if self.calls == 2:
                yield StreamEvent(StreamEventType.MESSAGE_START)
                raise RetryableProviderFailure()
            text = "child survived" if self.calls == 3 else "parent done"
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent(text)]),
            )

    backend = RetryingChildBackend()
    store = ConversationStore(tmp_path)

    await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER)
    )

    assert backend.calls == 4
    result = next(
        message.tool_result
        for message in branch_messages(store)
        if message.tool_result is not None
    )
    assert result.is_error is False
    assert result.content.startswith("child survived")
    child_path = Path(result.structured_content["child_session_path"])
    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    assert branch_messages(child_store)[-1].content == [TextContent("child survived")]
    assert branch_messages(child_store)[-1].metadata["provider_retries"][0]["attempt"] == 2




@pytest.mark.asyncio
async def test_provider_error_event_persists_partial_state_and_ends_turn(
    tmp_path: Path,
) -> None:
    class ErrorEventBackend(CompletionBackend):
        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("partial"),
            )
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("stream_error", "provider disconnected"),
            )

    store = ConversationStore(tmp_path)
    events = await collect(AgentLoop(ErrorEventBackend(), store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    assert [event.type for event in events][-2:] == [
        StreamEventType.ERROR,
        StreamEventType.AGENT_END,
    ]
    assert StreamEventType.TURN_END not in [event.type for event in events]
    assert [message.content[0].text for message in branch_messages(store)[1:]] == [
        "partial"
    ]
    assert branch_messages(store)[-1].metadata["turn_failed"] is True
    assert branch_messages(store)[-1].metadata["turn_error"]["code"] == "stream_error"


@pytest.mark.asyncio
async def test_clean_stream_exit_retries_without_duplicate_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(completion_module, "retry_wait_seconds", lambda *_args: 0.0)

    class IncompleteBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("discard me"),
            )
            if self.calls == 1:
                return
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("keep me")]),
            )

    backend = IncompleteBackend()
    store = ConversationStore(tmp_path)
    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn(
            "start", origin=MessageOrigin.USER
        )
    )

    assert backend.calls == 2
    retry = next(event for event in events if event.type is StreamEventType.RETRY)
    assert retry.data["kind"] == "provider_retry"
    assert retry.data["reason"] == "stream_error"
    assert any(event.type is StreamEventType.ASSISTANT_RESET for event in events)
    assert [message.content for message in branch_messages(store)] == [
        [TextContent("start")],
        [TextContent("keep me")],
    ]


@pytest.mark.asyncio
async def test_clean_stream_exit_after_completed_tool_call_is_not_retried(
    tmp_path: Path,
) -> None:
    class CompletedToolBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                tool_call=ToolCall("echo-1", "echo", {"value": "once"}),
                data={"tool_call_completed": True},
            )

    backend = CompletedToolBackend()
    store = ConversationStore(tmp_path)
    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn(
            "start", origin=MessageOrigin.USER
        )
    )

    assert backend.calls == 1
    assert not any(event.type is StreamEventType.RETRY for event in events)
    assert events[-2].error == ErrorInfo(
        "stream_error", "provider stream ended before completion"
    )
    assert branch_messages(store)[-1].metadata["provider_retries"] == [
        {"decision": "skipped-after-output", "reason": "tool_call_completed"}
    ]


@pytest.mark.asyncio
async def test_clean_stream_exit_exhausts_normal_retry_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(completion_module, "retry_wait_seconds", lambda *_args: 0.0)

    class IncompleteBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            yield StreamEvent(StreamEventType.MESSAGE_START)

    backend = IncompleteBackend()
    store = ConversationStore(tmp_path)
    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn(
            "start", origin=MessageOrigin.USER
        )
    )

    assert backend.calls == 5
    assert sum(event.type is StreamEventType.RETRY for event in events) == 4
    assert events[-2].error == ErrorInfo(
        "stream_error", "provider stream ended before completion"
    )
    assert branch_messages(store)[-1].metadata["turn_error"]["message"] == (
        "provider stream ended before completion"
    )


@pytest.mark.asyncio
async def test_no_output_failure_closes_turn_and_persists_marker(tmp_path: Path) -> None:
    class BrokenBackend(CompletionBackend):
        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            raise RuntimeError("provider broke")
            yield

    store = ConversationStore(tmp_path)
    await collect(AgentLoop(BrokenBackend(), store, skill_catalog=SkillCatalog.empty()).run_turn("start", origin=MessageOrigin.USER))

    messages = branch_messages(store)
    assert messages[-1].content == []
    assert messages[-1].metadata["turn_failed"] is True
    assert ends_between_turns(store)


@pytest.mark.asyncio
async def test_failed_child_returns_error_and_sibling_survives(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    backend = ParallelChildFailureBackend()
    backend._completion_wait = _retry_now
    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("delegate", origin=MessageOrigin.USER)
    )

    assert events[-1].type is StreamEventType.AGENT_END
    results = [
        message.tool_result
        for message in branch_messages(store)
        if message.tool_result is not None
    ]
    by_id = {result.tool_call_id: result for result in results}
    assert len(results) == 2
    assert by_id["child-dies"].is_error
    assert "child connection dropped" in by_id["child-dies"].content
    assert by_id["child-lives"].content.startswith("sibling complete")
    assert branch_messages(store)[-1].content[0].text == "parent survived"
    child_path = Path(by_id["child-dies"].structured_content["child_session_path"])
    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    assert branch_messages(child_store)[-1].metadata["turn_failed"] is True


@pytest.mark.asyncio
async def test_child_setup_failure_does_not_cancel_parallel_sibling(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    backend = ParallelChildFailureBackend()
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    original_ensure = AgentLoop._ensure_mcp_servers
    child_ids: list[str] = []
    sibling_ended = asyncio.Event()

    async def fail_first_child(self: AgentLoop) -> None:
        child_ids.append(self.store.session_id)
        if self.store.session_id == "1":
            # fail only after the sibling ends: a sibling still running must survive
            await asyncio.wait_for(sibling_ended.wait(), 10)
            raise httpx.ConnectError(
                "child setup disconnected",
                request=httpx.Request("GET", "https://test.invalid"),
            )
        await original_ensure(self)

    async def run() -> None:
        async for event in loop.run_turn("delegate", origin=MessageOrigin.USER):
            if (
                event.type is StreamEventType.TOOL_EXECUTION_END
                and event.tool_call is not None
                and event.tool_call.id == "child-lives"
            ):
                sibling_ended.set()

    with patch.object(AgentLoop, "_ensure_mcp_servers", fail_first_child):
        await asyncio.wait_for(run(), 10)

    assert "1" in child_ids
    # rows are stored in finish order; context assembly restores call order
    results = {
        message.tool_result.tool_call_id: message.tool_result
        for message in branch_messages(store)
        if message.tool_result is not None
    }
    assert results["child-dies"].is_error
    assert "child setup disconnected" in results["child-dies"].content
    assert results["child-lives"].content.startswith("sibling complete")
    assert list(results) == ["child-lives", "child-dies"]
    assert backend.model_result_ids == ["child-dies", "child-lives"]
    child_path = Path(results["child-dies"].structured_content["child_session_path"])
    child_store = ConversationStore(child_path.parent, session_id=child_path.name)
    assert ends_between_turns(child_store)


@pytest.mark.asyncio
async def test_thinking_only_nudge_runs_even_at_max_turns(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([ThinkingContent("planning", "sig-1")], stop_reason="end_turn"),
            ScriptedTurn([TextContent("visible answer")], stop_reason="end_turn"),
        ]
    )
    store = ConversationStore(tmp_path / "recovers")

    events = await collect(
        AgentLoop(
            backend,
            store,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("hi", origin=MessageOrigin.USER)
    )

    assert len(backend.calls) == 2
    assert events[-1].type is StreamEventType.AGENT_END
    assert ends_between_turns(store)
    messages = branch_messages(store)
    nudge_index = next(
        index
        for index, message in enumerate(messages)
        if message.metadata.get("zeta_event") == "empty_turn_nudge"
    )
    assert messages[nudge_index + 1].role is MessageRole.ASSISTANT
    assert messages[-1].content == [TextContent("visible answer")]

    still_empty = FakeBackend(
        [
            ScriptedTurn([ThinkingContent("planning", "sig-1")], stop_reason="end_turn"),
            ScriptedTurn(
                [ThinkingContent("still planning", "sig-2")],
                stop_reason="end_turn",
            ),
            ScriptedTurn([TextContent("must not run")], stop_reason="end_turn"),
        ]
    )
    empty_store = ConversationStore(tmp_path / "still-empty")

    empty_events = await collect(
        AgentLoop(
            still_empty,
            empty_store,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("hi", origin=MessageOrigin.USER)
    )

    assert len(still_empty.calls) == 2
    assert empty_events[-1].type is StreamEventType.AGENT_END
    assert ends_between_turns(empty_store)


@pytest.mark.asyncio
async def test_receipt_echo_reply_is_nudged_like_an_empty_reply(tmp_path: Path) -> None:
    from zeta.context_eviction.receipt_constructors import ASSISTANT_RECEIPT

    echo = ASSISTANT_RECEIPT.format(kind="assistant text", seq=5)
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent(echo)], stop_reason="end_turn"),
            ScriptedTurn([TextContent("here is the answer")], stop_reason="end_turn"),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        events = await collect(loop.run_turn("hi", origin=MessageOrigin.USER))
        messages = branch_messages(store)
        nudges = [
            index
            for index, message in enumerate(messages)
            if message.metadata.get("zeta_event") == "empty_turn_nudge"
        ]
        assert len(nudges) == 1, "a receipt-only reply must be nudged like an empty one"
        # The echo stays persisted as written, so the TUI still shows it.
        assert messages[nudges[0] - 1].content == [TextContent(echo)]
        assert len(backend.calls) == 2
        turn_ends = [e for e in events if e.type is StreamEventType.TURN_END]
        assert turn_ends[-1].message is not None
        assert turn_ends[-1].message.content == [TextContent("here is the answer")]
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_thinking_only_reply_is_nudged_once_and_recovers(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([ThinkingContent("planning", "sig-1")], stop_reason="end_turn"),
            ScriptedTurn([TextContent("here is the answer")], stop_reason="end_turn"),
        ]
    )
    store = ConversationStore(tmp_path)

    await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("hi", origin=MessageOrigin.USER)
    )

    # The thinking-only reply triggered exactly one extra completion.
    assert len(backend.calls) == 2
    nudges = [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "empty_turn_nudge"
    ]
    assert len(nudges) == 1
    assert nudges[0].role is MessageRole.SYSTEM
    assert nudges[0].content[0].text.startswith("[zeta] empty-turn recovery:")
    # The nudged completion delivered the visible reply as the final message.
    assert branch_messages(store)[-1].content == [TextContent("here is the answer")]


@pytest.mark.asyncio
async def test_thinking_only_reply_nudged_at_most_once_per_turn(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([ThinkingContent("planning", "sig-1")], stop_reason="end_turn"),
            ScriptedTurn([ThinkingContent("still thinking", "sig-2")], stop_reason="end_turn"),
        ]
    )
    store = ConversationStore(tmp_path)

    events = await collect(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()).run_turn("hi", origin=MessageOrigin.USER)
    )

    # A second thinking-only reply is not nudged again: no unbounded loop.
    assert len(backend.calls) == 2
    nudges = [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "empty_turn_nudge"
    ]
    assert len(nudges) == 1
    assert events[-1].type is StreamEventType.AGENT_END


@pytest.mark.asyncio
async def test_thinking_only_max_tokens_retries_then_continues(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(
                [ThinkingContent("planning", "sig-1")], stop_reason="max_tokens"
            ),
            ScriptedTurn([TextContent("here is the answer")]),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        events = await collect(loop.run_turn("hi", origin=MessageOrigin.USER))
    finally:
        await loop.close()
        store.close()

    # A thinking-only output-limit stop is retried once instead of ending the run.
    assert len(backend.calls) == 2
    from zeta.runtime.loop.empty_turn import THINKING_LIMIT_RECOVERY_EVENT

    assert [
        event.data["kind"] for event in events if event.type is StreamEventType.RETRY
    ] == ["output_limit_recovery"]
    assert not [
        event for event in events if event.type is StreamEventType.ERROR
    ]
    recoveries = [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == THINKING_LIMIT_RECOVERY_EVENT
    ]
    assert len(recoveries) == 1
    final = branch_messages(store)[-1]
    assert final.role is MessageRole.ASSISTANT
    assert any(
        isinstance(block, TextContent) and "here is the answer" in block.text
        for block in final.content
    )
    assert events[-1].type is StreamEventType.AGENT_END


@pytest.mark.asyncio
async def test_thinking_only_max_tokens_errors_when_retry_also_limited(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(
                [ThinkingContent("planning", "sig-1")], stop_reason="max_tokens"
            ),
            ScriptedTurn(
                [ThinkingContent("still planning", "sig-2")], stop_reason="max_tokens"
            ),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    try:
        events = await collect(loop.run_turn("hi", origin=MessageOrigin.USER))
    finally:
        await loop.close()
        store.close()

    # One bounded retry: the second output-limit stop surfaces the terminal error.
    assert len(backend.calls) == 2
    from zeta.runtime.loop.empty_turn import THINKING_LIMIT_RECOVERY_EVENT

    recoveries = [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == THINKING_LIMIT_RECOVERY_EVENT
    ]
    assert len(recoveries) == 1
    assert events[-2].type is StreamEventType.ERROR
    assert events[-2].error is not None
    assert events[-2].error.code == "max_tokens"
    assert "output-token limit" in events[-2].error.message
    assert not [
        message
        for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "empty_turn_nudge"
    ]
    assert events[-1].type is StreamEventType.AGENT_END


def test_run_turn_requires_explicit_origin(tmp_path: Path) -> None:
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path),
        skill_catalog=SkillCatalog.empty(),
    )

    with pytest.raises(TypeError):
        loop.run_turn("plain string without origin")  # type: ignore[call-arg]


@pytest.mark.asyncio
async def test_system_prompt_change_at_compaction_start_is_used(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        system_prompt="old prompt",
        skill_catalog=SkillCatalog.empty(),
    )
    assembler = loop.context_assembler
    real_prepare = assembler.prepare_context

    async def prepare_then_expose_compaction_window(**kwargs):
        await real_prepare(**kwargs)
        return True

    assembler.prepare_context = prepare_then_expose_compaction_window
    run = loop.run_turn("hello", origin=MessageOrigin.USER)
    try:
        while True:
            event = await asyncio.wait_for(anext(run), 10)
            if event.type is StreamEventType.COMPACTION_START:
                break
        _update_prompt(assembler, Message(MessageRole.SYSTEM, [TextContent("new prompt")]))
        async for _ in run:
            pass
        assert backend.calls[0][0][0].content[0].text == "new prompt"
    finally:
        await loop.close()
        store.close()
