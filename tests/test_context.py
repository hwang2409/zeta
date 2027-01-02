
from tests.support.branch_reads import branch_entries, branch_messages, resident_entries

from tests.support.owned import await_or_fail, hang_guard
from zeta.providers.completion import CompletionCleanupError, owned_completion
from zeta.runtime.loop._completion import ObservedCompletion
from pathlib import Path
import asyncio
import base64
import hashlib
from itertools import pairwise
import json
import re
import threading
from tempfile import TemporaryDirectory
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest

import zeta.core.context as context_module
from zeta.core.context import (
    AssembledContext,
    BudgetExceeded,
    CompactionPolicy,
    ContextAssembler,
    StaleBranchError,
    SummaryCompletionError,
    working_directory_notice,
)
from zeta.context_eviction import EVICTION_KIND
from zeta.core.context_parts.admission import RequestBudgetExceeded
from zeta.context_accounting import compact_json_length
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.core.store import ConversationEntry, ConversationStore
from zeta.runtime.backend_state import PreparedBackendState
from zeta.runtime.loop.agent import AgentLoop
from zeta.skills import SkillCatalog
from zeta.providers.anthropic import build_messages_payload
from zeta.codex import CodexStreamError
from zeta.providers.codex_payload import build_responses_payload
from zeta.providers.ollama import OllamaBackend, _messages as build_ollama_messages
from zeta.protocol.types import (
    MessageOrigin,
    with_message_origin,
    CompletionBackend,
    ErrorInfo,
    Message,
    MessageRole,
    ImageContent,
    RedactedThinkingContent,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    StreamEvent,
    StreamEventType,
    ThinkingContent,
)


def _update_prompt(assembler: ContextAssembler, prompt: Message) -> None:
    update = getattr(assembler, "update_system_prompt", None)
    if update is None:
        assembler.system_prompt = prompt
    else:
        update(prompt)


@pytest.fixture(scope="module")
def context_root() -> Path:
    with TemporaryDirectory(prefix="zeta-context-") as directory:
        # resolve: macOS temp dirs sit under the /var symlink, which private homes refuse
        yield Path(directory).resolve() / "home" / "sessions"


@pytest.fixture
def owned_context_store(tmp_path: Path):
    store = ConversationStore(tmp_path)
    try:
        yield store
    finally:
        store.close()


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        12,
        1.25,
        "",
        "plain / text",
        "quotes: \" \\ controls: \n unicode: café 音 𝄞",
        ["a", 2, False, None],
        {"z": ["large " * 10_000], "a": {"nested": "value"}},
    ],
)
def test_compact_json_length_matches_canonical_encoding(value: object) -> None:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
    assert compact_json_length(value) == len(encoded)


async def _append_during_preparation(
    store: ConversationStore,
    assembler_factory: Callable[[], ContextAssembler],
    monkeypatch: pytest.MonkeyPatch,
) -> AssembledContext:
    preparation_started = threading.Event()
    release_preparation = threading.Event()
    preparation_calls = 0
    real_prepare = ContextAssembler._prepare_assembly

    def blocked_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal preparation_calls
        preparation_calls += 1
        if preparation_calls == 1:
            preparation_started.set()
            assert release_preparation.wait(2)
        return real_prepare(self, *args, **kwargs)

    # test-contract: seam instrumentation verifies stale-head retry.
    monkeypatch.setattr(ContextAssembler, "_prepare_assembly", blocked_prepare)
    assembler = assembler_factory()
    assembly = asyncio.create_task(assembler.assemble_context())
    assert await asyncio.to_thread(preparation_started.wait, 2)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("appended")]), MessageOrigin.USER))
    release_preparation.set()
    assembled = await asyncio.wait_for(assembly, 10)

    assert preparation_calls == 2
    return assembled


@pytest.mark.asyncio
async def test_prepared_context_is_consumed_once(owned_context_store, monkeypatch: pytest.MonkeyPatch) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "hello"))
    calls = 0
    real_prepare = ContextAssembler._prepare_assembly

    def observed_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return real_prepare(self, *args, **kwargs)

    # test-contract: seam instrumentation verifies one preparation per head.
    monkeypatch.setattr(ContextAssembler, "_prepare_assembly", observed_prepare)
    assembler = ContextAssembler(store, token_budget=10_000)
    assert await assembler.prepare_context() is False
    first = await assembler.assemble_context()
    second = await assembler.assemble_context()

    assert first.messages == second.messages
    assert calls == 2


@pytest.mark.asyncio
async def test_context_preparation_completes_with_saturated_default_executor(
    owned_context_store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    logger_name = "zeta.core.context_parts.preparation"
    caplog.set_level("DEBUG", logger=logger_name)
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "hello"))
    assembler = ContextAssembler(store, token_budget=10_000)
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    occupied = asyncio.Event()
    release = threading.Event()
    queued_on_default = asyncio.Event()
    run_in_executor = loop.run_in_executor

    def occupy_worker() -> None:
        loop.call_soon_threadsafe(occupied.set)
        assert release.wait(timeout=30), "default executor worker was not released"

    def observe_submit(executor, func, *args):  # type: ignore[no-untyped-def]
        future = run_in_executor(executor, func, *args)
        if executor is None:
            queued_on_default.set()
        return future

    blocker = run_in_executor(None, occupy_worker)
    tasks = []
    try:
        await asyncio.wait_for(occupied.wait(), 10)
        # test-contract: seam signals a losing submission without a timing race.
        monkeypatch.setattr(loop, "run_in_executor", observe_submit)
        preparation = asyncio.create_task(assembler.prepare_context())
        queued = asyncio.create_task(asyncio.wait_for(queued_on_default.wait(), 15))
        tasks = [preparation, queued]
        done, _ = await asyncio.wait(tasks, timeout=10, return_when=asyncio.FIRST_COMPLETED)
        assert done, "neither preparation nor default executor submission made progress"
        assert preparation.done() and not queued_on_default.is_set(), (
            "context preparation must finish while the default executor is blocked"
        )
        assert preparation.result() is False
        timings = [record.getMessage() for record in caplog.records if record.name == logger_name]
        assert len(timings) == 2
        for phase, message in zip(("load rows", "account context"), timings, strict=True):
            assert f"{phase} ended" in message
            assert "queue_ms=" in message and "run_ms=" in message
    finally:
        for task in tasks:
            task.cancel()
        release.set()
        await asyncio.wait_for(asyncio.gather(blocker, *tasks, return_exceptions=True), 10)
    blocker.result()


@pytest.mark.asyncio
async def test_budget_update_discards_prepared_context(owned_context_store, monkeypatch: pytest.MonkeyPatch) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "hello"))
    budgets: list[int] = []
    real_prepare = ContextAssembler._prepare_assembly

    def observed_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        budgets.append(kwargs["assembly_budget"])
        return real_prepare(self, *args, **kwargs)

    # test-contract: seam instrumentation verifies budget invalidation.
    monkeypatch.setattr(ContextAssembler, "_prepare_assembly", observed_prepare)
    assembler = ContextAssembler(store, token_budget=10_000)
    await assembler.prepare_context()
    assembler.update_token_budget(5_000)
    await assembler.assemble_context()

    assert budgets == [10_000, 5_000]


@pytest.mark.asyncio
async def test_budget_update_during_preparation_retries_with_new_budget(
    owned_context_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "hello"))
    started = threading.Event()
    release = threading.Event()
    budgets: list[int] = []
    real_prepare = ContextAssembler._prepare_assembly

    def blocked_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        budgets.append(kwargs["assembly_budget"])
        if len(budgets) == 1:
            started.set()
            assert release.wait(2)
        return real_prepare(self, *args, **kwargs)

    # test-contract: seam instrumentation verifies concurrent budget invalidation.
    monkeypatch.setattr(ContextAssembler, "_prepare_assembly", blocked_prepare)
    assembler = ContextAssembler(store, token_budget=10_000)
    task = asyncio.create_task(assembler.prepare_context())
    assert await asyncio.to_thread(started.wait, 2)
    assembler.update_token_budget(5_000)
    release.set()
    await asyncio.wait_for(task, 10)
    await asyncio.wait_for(assembler.assemble_context(), 10)

    assert budgets[:2] == [10_000, 5_000]


@pytest.mark.asyncio
async def test_failed_replacement_discards_previous_preparation(
    owned_context_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "hello"))
    calls = 0
    fail = False
    real_prepare = ContextAssembler._prepare_assembly

    def observed_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if fail:
            raise RuntimeError("replacement failed")
        return real_prepare(self, *args, **kwargs)

    # test-contract: seam instrumentation proves failed replacement is not consumed.
    monkeypatch.setattr(ContextAssembler, "_prepare_assembly", observed_prepare)
    assembler = ContextAssembler(store, token_budget=10_000)
    await assembler.prepare_context()
    fail = True
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(assembler.prepare_context(), 10)
    fail = False
    await asyncio.wait_for(assembler.assemble_context(), 10)

    assert calls == 3


@pytest.mark.asyncio
async def test_prepared_context_retries_after_append(owned_context_store, monkeypatch: pytest.MonkeyPatch) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "before"))
    calls = 0
    real_prepare = ContextAssembler._prepare_assembly

    def observed_prepare(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return real_prepare(self, *args, **kwargs)

    # test-contract: seam instrumentation verifies stale-head retry.
    monkeypatch.setattr(ContextAssembler, "_prepare_assembly", observed_prepare)
    assembler = ContextAssembler(store, token_budget=10_000)
    await assembler.prepare_context()
    store.append_message(text(MessageRole.USER, "after"))
    assembled = await assembler.assemble_context()

    assert calls == 2
    assert assembled.messages[-1].content[0].text == "after"


@pytest.mark.asyncio
async def test_discard_prepared_context_releases_unconsumed_graph(owned_context_store) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "large"))
    assembler = ContextAssembler(store, token_budget=10_000)

    await assembler.prepare_context()
    assert assembler._preparation_owner._prepared is not None
    assembler.discard_prepared_context()

    assert assembler._preparation_owner._prepared is None


@pytest.mark.asyncio
async def test_context_assembly_does_not_hash_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hash_calls = 0
    real_sha256 = hashlib.sha256

    def observed_sha256(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal hash_calls
        hash_calls += 1
        return real_sha256(*args, **kwargs)

    store = ConversationStore(tmp_path)
    for index in range(100):
        store.append_message(text(MessageRole.USER, f"message {index} " * 1_000))
    assembler = ContextAssembler(store, token_budget=10_000, token_counter=lambda _: 1)
    monkeypatch.setattr(hashlib, "sha256", observed_sha256)

    try:
        assembled = await assembler.assemble_context()
    finally:
        store.close()

    assert assembled.token_count == 100
    assert hash_calls == 0


@pytest.mark.asyncio
async def test_append_during_offloop_preparation_is_included(
    owned_context_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = owned_context_store
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("initial")]), MessageOrigin.USER))
    assembled = await _append_during_preparation(
        store, lambda: ContextAssembler(store, token_budget=10_000), monkeypatch
    )

    assert not assembled.compacted
    assert assembled.messages[-1] == with_message_origin(
        Message(MessageRole.USER, [TextContent("appended")]), MessageOrigin.USER
    )


@pytest.mark.asyncio
async def test_append_during_offloop_preparation_is_included_when_compacting(
    owned_context_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = owned_context_store
    call = ToolCall("read-1", "read", {"path": "large.txt"})
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("request")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("large output " * 1500)],
            tool_result=ToolResult(call.id, "large output " * 1500),
        )
    )
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("result consumed")])
    )
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("latest request")]), MessageOrigin.USER))
    assembled = await _append_during_preparation(
        store,
        lambda: ContextAssembler(store, token_budget=700, retained_tail=1),
        monkeypatch,
    )

    assert assembled.compacted
    assert assembled.messages[-1] == with_message_origin(
        Message(MessageRole.USER, [TextContent("appended")]), MessageOrigin.USER
    )


def text(role: MessageRole, value: str) -> Message:
    message = Message(role, [TextContent(value)])
    if role is MessageRole.USER:
        return with_message_origin(message, MessageOrigin.USER)
    return message


def count(message: Message) -> int:
    return (
        sum(
            len(block.text)
            for block in message.content
            if isinstance(block, TextContent)
        )
        + 1
    )


def compact_count(message: Message) -> int:
    if message.role in {
        MessageRole.SYSTEM,
        MessageRole.COMPACTION,
    } or message.metadata.get("compaction_summary"):
        return 1
    return 30


@pytest.mark.asyncio
async def test_retained_tail_is_verbatim(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old"), MessageOrigin.USER))
    store.append_message(text(MessageRole.ASSISTANT, "recent one"))
    store.append_message(with_message_origin(text(MessageRole.USER, "recent two"), MessageOrigin.USER))

    assembler = ContextAssembler(
        store,
        token_budget=10_000,
        retained_tail=2,
        system_prompt="system",
    )

    messages = await assembler.assemble()

    assert [message.to_dict() for message in messages[-2:]] == [
        text(MessageRole.ASSISTANT, "recent one").to_dict(),
        text(MessageRole.USER, "recent two").to_dict(),
    ]


@pytest.mark.asyncio
async def test_failed_assistant_output_is_excluded_from_retry_context(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "prompt"), MessageOrigin.USER))
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("partial")],
            metadata={
                "turn_failed": True,
                "turn_error": {"code": "stream_error", "message": "disconnected"},
            },
        )
    )

    assembled = await ContextAssembler(store).assemble()

    assert [message.role for message in assembled] == [MessageRole.USER]


@pytest.mark.asyncio
async def test_compaction_requires_non_tail_content(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    assembler = ContextAssembler(
        store,
        token_budget=1,
        retained_tail=1,
        token_counter=lambda _: 2,
    )

    with pytest.raises(BudgetExceeded, match="retained tail"):
        await assembler.assemble()


@pytest.mark.asyncio
async def test_tool_call_and_result_force_tail_extension(context_root: Path) -> None:
    call = ToolCall("call-1", "read", {"path": "a"})
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old"), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("result")],
            tool_result=ToolResult(call.id, "result"),
        )
    )
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=35,
        retained_tail=2,
        token_counter=count,
        backend=backend,
    )

    messages = await assembler.assemble()

    assert any(
        any(
            isinstance(block, ToolUseContent) and block.tool_call.id == call.id
            for block in message.content
        )
        for message in messages
    )
    assert any(
        message.tool_result is not None and message.tool_result.tool_call_id == call.id
        for message in messages
    )






@pytest.mark.asyncio
async def test_retained_tail_keeps_call_before_interleaved_delivery(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall("call-a", "read", {"path": "a"})
    try:
        store.append_message(text(MessageRole.USER, "old " * 100))
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_client_delivery(
            "delivery-1", "send", "delivered",
            {"accepted": True, "session_id": store.session_id},
            message=text(MessageRole.USER, "interleaved"),
        )
        store.append_message(
            Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call.id, "result"))
        )
        store.append_message(text(MessageRole.USER, "tail"))
        backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
        context = await ContextAssembler(
            store, token_budget=2000, retained_tail=3, token_counter=count, backend=backend
        ).assemble_context(force=True)

        assert context.compacted
        preceding_calls: set[str] = set()
        results: set[str] = set()
        for message in context.messages:
            if message.tool_result is not None:
                call_id = message.tool_result.tool_call_id
                assert call_id in preceding_calls, f"orphan tool result: {call_id}"
                results.add(call_id)
            preceding_calls.update(
                block.tool_call.id for block in message.content
                if isinstance(block, ToolUseContent)
            )
        assert call.id in results
    finally:
        store.close()


@pytest.mark.asyncio
async def test_parallel_mixed_tool_results_keep_flags_and_pairing_when_truncated(
    tmp_path: Path,
) -> None:
    image = {
        "type": "image",
        "data": (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg"
            "+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg=="
        ),
        "mimeType": "image/png",
    }
    calls = [
        ToolCall("call-error", "bash", {"command": "fail"}),
        ToolCall("call-canceled", "bash", {"command": "wait"}),
        ToolCall("call-image", "read", {"path": "image.png"}),
    ]
    originals = [
        ToolResult(calls[0].id, "error " + "x" * 4_000, is_error=True),
        ToolResult(calls[1].id, "canceled " + "y" * 4_000, is_canceled=True),
        ToolResult(
            calls[2].id,
            "image receipt " + "z" * 4_000,
            content_blocks=[image],
            structured_content={"kind": "image", "count": 1},
        ),
    ]
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(text(MessageRole.USER, "inspect these tool results"), MessageOrigin.USER))
    store.append_message(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call) for call in calls])
    )
    for result in originals:
        store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=result))
    assembler = ContextAssembler(
        store,
        token_budget=500,
        retained_tail=8,
        backend=FakeBackend([ScriptedTurn([TextContent("generic summary")])] * 20),
    )

    assembled = await assembler.assemble_context()

    results = [
        message.tool_result
        for message in assembled.messages
        if message.tool_result is not None
    ]
    assert len(results) == 3
    assert all("[output truncated for context:" in result.content for result in results)
    assert [(result.is_error, result.is_canceled) for result in results] == [
        (True, False),
        (False, True),
        (False, False),
    ]

    anthropic = build_messages_payload(
        assembled.messages, [], model="claude-sonnet-4-5", max_tokens=10_000
    )
    anthropic_results = [
        block
        for message in anthropic["messages"]
        for block in message["content"]
        if block.get("type") == "tool_result"
    ]
    assert [result["tool_use_id"] for result in anthropic_results] == [
        call.id for call in calls
    ]
    assert [result["is_error"] for result in anthropic_results] == [True, False, False]

    codex = build_responses_payload(assembled.messages, [], model="gpt-5.6-luna")[
        "input"
    ]
    assert [
        item["call_id"] for item in codex if item.get("type") == "function_call_output"
    ] == [call.id for call in calls]

    ollama = build_ollama_messages(assembled.messages)
    assert [
        message["tool_name"] for message in ollama if message["role"] == "tool"
    ] == [call.name for call in calls]


@pytest.mark.asyncio
async def test_minimal_tool_tail_is_truncated_without_mutating_store(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(text(MessageRole.USER, "old request"), MessageOrigin.USER))
    call = ToolCall("call-large", "bash", {"command": "noisy"})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    original_result = ToolResult(call.id, "head" + "x" * 4_000 + "tail")
    store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=original_result))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")]) for _ in range(20)])
    assembler = ContextAssembler(
        store,
        token_budget=240,
        retained_tail=8,
        backend=backend,
    )

    first = await assembler.assemble_context()
    second = await assembler.assemble_context()

    assert first.messages == second.messages
    assembled_result = first.messages[-1].tool_result
    assert assembled_result is not None
    assert assembled_result.tool_call_id == call.id
    assert assembled_result.content.startswith("head")
    assert "tail\n[output truncated for context:" in assembled_result.content
    assert "full output: recall_history seq_start=3, seq_end=3" in assembled_result.content
    assert branch_messages(store)[2].tool_result == original_result

    anthropic = build_messages_payload(
        first.messages, [], model="claude-sonnet-4-5", max_tokens=10_000
    )
    codex = build_responses_payload(first.messages, [], model="gpt-5.6-luna")
    ollama = build_ollama_messages(first.messages)
    assert any(
        block.get("tool_use_id") == call.id
        for message in anthropic["messages"]
        for block in message["content"]
        if block.get("type") == "tool_result"
    )
    assert any(item.get("call_id") == call.id for item in codex["input"])
    assert any(message.get("role") == "tool" for message in ollama)


@pytest.mark.asyncio
async def test_truncated_assembly_is_admitted_under_calibrated_budget(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("earlier reply")],
            metadata={"context_calibration_ratio": 1.2},
        )
    )
    store.append_message(with_message_origin(text(MessageRole.USER, "old request"), MessageOrigin.USER))
    call = ToolCall("call-edge", "bash", {"command": "noisy"})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult(call.id, "head" + "x" * 4_000 + "tail"),
        )
    )
    backend = FakeBackend([ScriptedTurn([TextContent("summary")]) for _ in range(20)])
    assembler = ContextAssembler(
        store, token_budget=240, retained_tail=8, backend=backend
    )
    assert assembler.estimator_token_budget < assembler.token_budget

    try:
        assembled = await assembler.assemble_context()
        # the first assembly fits the budget admission enforces: no second, emergency pass
        admitted = await assembler.admit_request(assembled.messages, ())
    finally:
        store.close()
    assert admitted.estimated_tokens <= assembler.estimator_token_budget


@pytest.mark.asyncio
async def test_after_tools_request_at_budget_edge_assembles_once(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall("call-edge", "echo", {"text": "noisy"})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    loop = AgentLoop(
        backend,
        store,
        max_turns=2,
        token_budget=2_000,
        retained_tail=8,
        tools={"echo": lambda _: "head" + "x" * 40_000 + "tail"},
        skill_catalog=SkillCatalog.empty(),
    )
    assembler = loop.context_assembler
    assemblies = 0
    real_assemble = assembler.assemble_context

    async def counted_assemble(**kwargs):
        nonlocal assemblies
        assemblies += 1
        return await real_assemble(**kwargs)

    assembler.assemble_context = counted_assemble
    try:
        events = [
            event
            async for event in loop.run_turn("go", origin=MessageOrigin.USER)
        ]
    finally:
        await loop.close()
        store.close()

    # the truncated tool result fills the budget left after the tool schemas:
    # each provider request takes exactly one assembly and is sent
    assert [e.error for e in events if e.type is StreamEventType.ERROR] == []
    assert len(backend.calls) == 2
    assert assemblies == 2


@pytest.mark.asyncio
async def test_delivery_retry_reserves_tool_schemas(tmp_path: Path) -> None:
    from zeta.agent.pending_delivery import StepDeliveryFlow

    store = ConversationStore(tmp_path)
    for index in range(7):
        store.append_message(with_message_origin(text(MessageRole.USER, f"ask {index} " * 50), MessageOrigin.USER))
        call = ToolCall(f"read-{index}", "read", {"path": f"f{index}"})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult(call.id, f"output {index}\n" * 60),
            )
        )
        store.append_message(text(MessageRole.ASSISTANT, f"answer {index} " * 50))
    # the tool schemas take more than the emergency target leaves free
    tools = [{"name": "probe", "description": "d " * 4_800, "input_schema": {}}]
    assembler = ContextAssembler(
        store,
        token_budget=4_000,
        retained_tail=1,
        backend=FakeBackend([ScriptedTurn([TextContent("summary")]) for _ in range(20)]),
    )
    flow = StepDeliveryFlow(store, context_assembler=assembler)
    try:
        # assembled without the reserve, so the request must take the delivery retry
        assembled = await assembler.assemble()
        assert assembler.estimate_request(assembled, tools) > assembler.estimator_token_budget
        prepared = await flow.prepare_request("after_tools", assembled, tools)
    finally:
        store.close()

    assert prepared.overflow_message is None
    assert prepared.admitted_request is not None


@pytest.mark.asyncio
async def test_adaptive_compaction_uses_configured_budget(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(text(MessageRole.ASSISTANT, "older context"))
    store.append_message(with_message_origin(text(MessageRole.USER, "latest request"), MessageOrigin.USER))
    call = ToolCall("call-budget", "bash", {"command": "noisy"})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult(call.id, "result" * 200),
        )
    )

    def adaptive_count(message: Message) -> int:
        if message.role is MessageRole.USER:
            return 190
        if message.role is MessageRole.COMPACTION or message.metadata.get(
            "compaction_summary"
        ):
            return 5
        if message.tool_result is not None:
            return max(20, len(message.tool_result.content) // 10)
        return 20

    assembler = ContextAssembler(
        store,
        token_budget=260,
        retained_tail=8,
        token_counter=adaptive_count,
        backend=FakeBackend([ScriptedTurn([TextContent("summary")])] * 20),
    )

    assembled = await assembler.assemble_context()

    assert assembled.compacted
    assert assembled.token_count <= assembler.token_budget
    assert any(
        block.text == "latest request"
        for message in assembled.messages
        for block in message.content
        if isinstance(block, TextContent)
    )




@pytest.mark.asyncio
async def test_system_prompt_over_budget_still_raises(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(text(MessageRole.USER, "request"), MessageOrigin.USER))
    assembler = ContextAssembler(
        store,
        token_budget=10,
        retained_tail=1,
        system_prompt="system prompt is much too large",
        token_counter=count,
    )

    with pytest.raises(BudgetExceeded, match="system prompt and retained tail"):
        await assembler.assemble()


@pytest.mark.asyncio
async def test_ollama_model_window_error_names_binding_limit(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(text(MessageRole.USER, "request"), MessageOrigin.USER)
    )
    backend = OllamaBackend(
        model="local-model",
        model_context_window=10,
        token_budget=10,
    )
    assembler = ContextAssembler(
        store,
        token_budget=10,
        retained_tail=1,
        system_prompt="system prompt is much too large",
        token_counter=count,
        backend=backend,
    )

    with pytest.raises(BudgetExceeded) as error:
        await assembler.assemble()

    message = str(error.value)
    assert "Ollama model 'local-model'" in message
    assert "context window (10 tokens)" in message
    assert "increase num_ctx" in message
    assert "--token-budget" not in message


@pytest.mark.asyncio
async def test_fitting_compaction_output_is_byte_identical(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(with_message_origin(text(MessageRole.USER, "old" * 300), MessageOrigin.USER))
    tail = text(MessageRole.USER, "current")
    store.append_message(tail)
    assembler = ContextAssembler(
        store,
        token_budget=200,
        retained_tail=1,
        backend=FakeBackend(
            [ScriptedTurn([TextContent("summary")]) for _ in range(10)]
        ),
    )

    assembled = await assembler.assemble()

    assert [message.to_dict() for message in assembled] == [
        Message(
            MessageRole.COMPACTION,
            [TextContent("[compaction marker: entries 1–1]")],
            metadata={"source_seq_start": 1, "source_seq_end": 1},
        ).to_dict(),
        Message(
            MessageRole.ASSISTANT,
            [TextContent("summary")],
            metadata={
                "compaction_summary": True,
                "source_seq_start": 1,
                "source_seq_end": 1,
            },
        ).to_dict(),
        tail.to_dict(),
    ]






@pytest.mark.asyncio
async def test_summary_completion_has_no_tools(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old content"), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=40,
        retained_tail=1,
        token_counter=compact_count,
        backend=backend,
    )

    await assembler.assemble()

    assert backend.calls[0][1] == []


@pytest.mark.asyncio
async def test_compaction_strips_thinking_from_input_and_summary(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [
                ThinkingContent("private plan", "signature-secret"),
                RedactedThinkingContent("redacted-secret"),
                TextContent("visible fact"),
            ],
            metadata={"codex_output_items": [{"encrypted_content": "opaque-secret"}]},
        )
    )
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend(
        [
            ScriptedTurn(
                [
                    ThinkingContent("summary private", "summary-signature"),
                    RedactedThinkingContent("summary-redacted"),
                    TextContent("summary visible"),
                ]
            )
        ]
    )
    assembler = ContextAssembler(
        store,
        token_budget=40,
        retained_tail=1,
        token_counter=compact_count,
        backend=backend,
    )

    compacted = await assembler.assemble()

    source_prompt = backend.calls[0][0][-1].content[0].text
    assert "private plan" not in source_prompt
    assert "signature-secret" not in source_prompt
    assert "redacted-secret" not in source_prompt
    assert "opaque-secret" not in source_prompt
    assert '"thinking"' not in source_prompt
    assert '"redacted_thinking"' not in source_prompt
    assert all(
        isinstance(block, TextContent)
        for message in compacted
        for block in message.content
    )
    assert "summary visible" in "".join(
        block.text
        for message in compacted
        for block in message.content
        if isinstance(block, TextContent)
    )

    replayed = await assembler.assemble()

    assert [message.to_dict() for message in replayed] == [
        message.to_dict() for message in compacted
    ]
    assert all(
        isinstance(block, TextContent)
        for message in replayed
        for block in message.content
    )


@pytest.mark.asyncio
async def test_compaction_summary_replaces_image_base64_with_placeholder(
    context_root: Path,
) -> None:
    image_data = base64.b64encode(b"\xff\xd8\xff\xd9").decode()
    store = ConversationStore(context_root)
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult(
                "call-1",
                "stale",
                content_blocks=[
                    {
                        "type": "image",
                        "data": image_data,
                        "mimeType": "image/jpeg",
                        "caption": "a test image",
                    }
                ],
            ),
        )
    )
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=90,
        retained_tail=1,
        token_counter=lambda message: (
            100 if message.role is MessageRole.TOOL_RESULT else 1
        ),
        backend=backend,
    )

    await assembler.assemble()

    summary_prompt = backend.calls[0][0][-1].content[0].text
    assert image_data not in summary_prompt
    assert (
        "[image block] media_type=image/jpeg bytes=4 caption=a test image"
        in summary_prompt
    )


@pytest.mark.asyncio
async def test_compaction_summary_replaces_message_image_with_placeholder(
    context_root: Path,
) -> None:
    raw_image = b"\xff\xd8\xffimage bytes"
    image_data = base64.b64encode(raw_image).decode()
    store = ConversationStore(context_root)
    store.append_message(
        with_message_origin(Message(
            MessageRole.USER,
            [
                ImageContent(
                    image_data, "image/jpeg", "/tmp/reference.png", len(raw_image)
                )
            ],
        ), MessageOrigin.USER)
    )
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=90,
        retained_tail=1,
        token_counter=lambda message: (
            100
            if message.role is MessageRole.USER
            and any(isinstance(block, ImageContent) for block in message.content)
            else 1
        ),
        backend=backend,
    )

    await assembler.assemble()

    summary_prompt = backend.calls[0][0][-1].content[0].text
    assert image_data not in summary_prompt
    assert (
        "[image attachment] filename=reference.png media_type=image/jpeg bytes=14"
        in summary_prompt
    )


@pytest.mark.asyncio
async def test_failed_summary_leaves_store_unchanged(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old content"), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    before = store.path.read_bytes()
    backend = FakeBackend([ScriptedTurn()])
    assembler = ContextAssembler(
        store,
        token_budget=40,
        retained_tail=1,
        token_counter=compact_count,
        backend=backend,
    )

    with pytest.raises(RuntimeError):
        await assembler.assemble()

    assert store.path.read_bytes() == before
    assert not any(entry.type == "compaction" for entry in resident_entries(store))


@pytest.mark.asyncio
async def test_marker_replays_as_digest_not_source_range(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(text(MessageRole.ASSISTANT, "old content"))
    store.append_message(with_message_origin(text(MessageRole.USER, "current request"), MessageOrigin.USER))
    store.append_message(text(MessageRole.ASSISTANT, "tail"))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=70,
        retained_tail=1,
        # a range receipt does not fit either, so the summary path runs
        token_counter=lambda message: (
            100 if message.metadata.get("eviction_range") else compact_count(message)
        ),
        backend=backend,
    )

    messages = await assembler.assemble()
    replayed = await assembler.assemble()

    assert [entry.type for entry in branch_entries(store)] == [
        "message",
        "message",
        "message",
        "compaction",
    ]
    assert [message.role for message in replayed] == [
        MessageRole.COMPACTION,
        MessageRole.ASSISTANT,
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]
    assert all(
        "old content" not in (block.text if isinstance(block, TextContent) else "")
        for message in replayed
        for block in message.content
    )
    assert replayed[2] == text(MessageRole.USER, "current request")
    assert messages[-1] == replayed[-1]


@pytest.mark.asyncio
async def test_provider_usage_informs_next_assembly(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=20,
        retained_tail=1,
        token_counter=lambda _: 1,
        backend=backend,
    )
    await assembler.assemble()
    assembler.record_usage({"input_tokens": 100})

    with pytest.raises(BudgetExceeded):
        await assembler.assemble()


@pytest.mark.asyncio
async def test_removed_automation_session_fixture_evicts(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    transcript_path = store.path
    session_id = store.session_id
    store.close()
    fixture = Path(__file__).parent / "fixtures" / "automation-session-compat.jsonl"
    with transcript_path.open("ab") as transcript:
        transcript.write(fixture.read_bytes())
    reopened = ConversationStore(tmp_path, session_id=session_id)
    assembler = ContextAssembler(
        reopened,
        token_budget=100,
        retained_tail=1,
        token_counter=lambda message: 1
        if message.metadata.get("context_evicted")
        else 40,
        safety_margin=0.1,
    )
    assembler.last_context = assembler._context(
        [Message(MessageRole.ASSISTANT, [TextContent("previous")])], False
    )
    assembler.record_usage({"input_tokens": 48})

    compacted = await assembler.assemble_context()

    assert compacted.compacted is True
    assert any(
        message.metadata.get("context_evicted")
        for message in compacted.messages
    )
    assert any(
        message.metadata.get("response_state") == "synthetic"
        for message in branch_messages(reopened)
    )


def test_context_assembler_init_does_not_replay_branch(
    context_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(context_root)
    branch_read_calls = 0
    original_branch_refs = ConversationStore.branch_refs

    def counted_branch_refs(self: ConversationStore):
        nonlocal branch_read_calls
        branch_read_calls += 1
        return original_branch_refs(self)

    monkeypatch.setattr(ConversationStore, "branch_refs", counted_branch_refs)

    ContextAssembler(store)

    assert branch_read_calls == 0


def test_context_calibration_matches_previous_budgets(context_root: Path) -> None:
    store = ConversationStore(context_root)
    for index in range(200):
        ratio = 1.0 + (index % 5) / 10
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [TextContent(f"calibration {index}")],
                metadata={"context_calibration_ratio": ratio},
            )
        )
    assembler = ContextAssembler(store, token_counter=lambda _message: 1)

    assert assembler.calibration_ratio == pytest.approx(1.4)
    assert assembler.trigger_token_budget == 180_000
    assert assembler.estimator_token_budget == 142_857
    assembler.update_token_budget(100_000)
    assert assembler.calibration_ratio == pytest.approx(1.4)
    assert assembler.trigger_token_budget == 90_000
    assert assembler.estimator_token_budget == 71_428


@pytest.mark.asyncio
async def test_context_calibration_allows_below_one_with_floor_and_guards(
    tmp_path: Path,
) -> None:
    with ConversationStore(tmp_path) as store:
        store.append_message(
            with_message_origin(text(MessageRole.USER, "work"), MessageOrigin.USER)
        )
        assembler = ContextAssembler(
            store,
            token_budget=400_000,
            retained_tail=1,
            token_counter=lambda _message: 200_000,
            safety_margin=0.1,
        )
        await assembler.assemble()
        assembler.begin_provider_attempt([], estimated_tokens=100_000)
        assembler.record_usage({"input_tokens": 45_000})

        assert assembler.calibration_ratio == pytest.approx(0.45)
        assert assembler.request_context_tokens == 90_000
        assert assembler.estimator_token_budget == 888_888

        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [TextContent("completed")],
                metadata=assembler.completion_metadata(),
            )
        )
        session_id = store.session_id

        # Repeated low outliers cannot push calibration below the 0.3 floor.
        for _ in range(20):
            assembler.begin_provider_attempt([], estimated_tokens=100_000)
            assembler.record_usage({"input_tokens": 1_000})
        assert assembler.calibration_ratio >= 0.3
        assert assembler.calibration_ratio == pytest.approx(0.3, abs=1e-4)
        assert assembler.estimator_token_budget <= 1_333_333

        # A request reporting more tokens moves the ratio upward and keeps the
        # exact provider total as the immediate floor.
        assembler.begin_provider_attempt([], estimated_tokens=200_000)
        assembler.record_usage({"input_tokens": 200_000})
        assert assembler.calibration_ratio == pytest.approx(0.65, abs=1e-4)
        assert assembler.request_context_tokens == 200_000

    # Persisted ratio below 1.0 reloads cleanly, and overflow guards tighten
    # immediately for both counted and uncounted overflows.
    with ConversationStore(tmp_path, session_id=session_id) as reopened_store:
        reopened = ContextAssembler(reopened_store, token_budget=400_000)
        assert reopened.calibration_ratio == pytest.approx(0.45)

        reopened.begin_provider_attempt([], estimated_tokens=800_000)
        reopened.record_context_overflow(420_000)
        assert reopened.calibration_ratio == pytest.approx(0.525)
        assert reopened.estimator_token_budget == 761_904

        # A counted overflow with a lower observed ratio never loosens calibration.
        reopened.begin_provider_attempt([], estimated_tokens=800_000)
        reopened.record_context_overflow(400_000)
        assert reopened.calibration_ratio == pytest.approx(0.525)
        assert reopened.estimator_token_budget == 761_904

        reopened.begin_provider_attempt([], estimated_tokens=800_000)
        reopened.record_context_overflow(None)
        assert reopened.calibration_ratio == pytest.approx(1.0)
        assert reopened.estimator_token_budget == 400_000


class _ProviderBackend(CompletionBackend):
    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.model = f"{provider}-model"

    def complete(self, messages, tool_schemas, *, control):
        raise AssertionError("unexpected completion")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "opened_on", "switched_to", "bound_ratio", "observed_ratio"),
    [
        # live cross-provider switch: the codex ratio does not transfer
        pytest.param((0.45, "codex"), "codex", "claude", 1.0, 1.2, id="live-cross-provider"),
        # account switch on the same provider keeps the measured ratio
        pytest.param((0.45, "codex"), "codex", "codex", 0.45, 0.825, id="live-same-provider"),
        # resume on another provider (--force-provider builds the loop on it)
        pytest.param((0.45, "codex"), "claude", None, 1.0, 1.2, id="resume-cross-provider"),
        pytest.param((0.45, "codex"), "codex", None, 0.45, 0.825, id="resume-same-provider"),
        # records written before calibration stored its provider
        pytest.param((1.3, None), "claude", None, 1.3, 1.25, id="legacy-at-least-one"),
        pytest.param((0.45, None), "claude", None, 1.0, 1.2, id="legacy-below-one"),
    ],
)
async def test_context_calibration_belongs_to_the_provider_it_was_measured_on(
    tmp_path: Path,
    stored: tuple[float, str | None],
    opened_on: str,
    switched_to: str | None,
    bound_ratio: float,
    observed_ratio: float,
) -> None:
    ratio, provider = stored
    metadata: dict[str, object] = {"context_calibration_ratio": ratio}
    if provider is not None:
        metadata["context_calibration_provider"] = provider
    with ConversationStore(tmp_path) as store:
        store.append_message(
            with_message_origin(text(MessageRole.USER, "work"), MessageOrigin.USER)
        )
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent("done")], metadata=metadata)
        )
        session_id = store.session_id

    with ConversationStore(tmp_path, session_id=session_id) as reopened:
        loop = AgentLoop(
            _ProviderBackend(opened_on),
            reopened,
            token_budget=400_000,
            skill_catalog=SkillCatalog.empty(),
        )
        try:
            assembler = loop.context_assembler
            if switched_to is not None:
                assert assembler.calibration_ratio == pytest.approx(ratio)
                loop.apply_backend_state(
                    PreparedBackendState(_ProviderBackend(switched_to), 400_000)
                )
            assert assembler.calibration_ratio == pytest.approx(bound_ratio)

            # after a reset the first observation replaces the ratio; a kept
            # measurement blends with it
            assembler.begin_provider_attempt([], estimated_tokens=100_000)
            assembler.record_usage({"input_tokens": 120_000})
            assert assembler.calibration_ratio == pytest.approx(observed_ratio)
            assert assembler.completion_metadata()["context_calibration_provider"] == (
                switched_to or opened_on
            )
        finally:
            await await_or_fail(loop.close(), what="close calibration loop")


@pytest.mark.asyncio
async def test_eviction_triggers_with_safety_margin_and_calibration(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(text(MessageRole.ASSISTANT, "old"))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        token_counter=lambda message: 1
        if message.metadata.get("context_evicted")
        else 40,
        safety_margin=0.1,
    )
    assembler.last_context = assembler._context(
        [text(MessageRole.ASSISTANT, "previous")], False
    )
    assembler.record_usage({"input_tokens": 48})

    compacted = await assembler.assemble_context()

    assert compacted.compacted is True
    assert assembler.calibration_ratio == pytest.approx(1.2)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("completed")],
            metadata=assembler.completion_metadata(),
        )
    )
    reopened = ContextAssembler(
        ConversationStore(context_root, session_id=store.session_id)
    )
    assert reopened.calibration_ratio == pytest.approx(1.2)


@pytest.mark.asyncio
async def test_calibrated_eviction_targets_provider_space(
    context_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(context_root)
    for index in range(10):
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [TextContent(f"old {index}")],
                metadata={"eviction_range": True},
            )
        )
    store.append_message(
        with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER)
    )
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        token_counter=lambda message: 1
        if message.metadata.get("context_evicted")
        else 10,
        safety_margin=0.1,
    )
    assembler._request_budget.provider_budgets = assembler._request_budget.calibration.calibrate(100, 200)
    raw_target = 55
    targets: list[int] = []
    raw_results = []
    real_evict_messages = context_module.evict_messages

    def capture_target(*args, **kwargs):
        targets.append(kwargs["target_tokens"])
        raw_results.append(
            real_evict_messages(*args, **{**kwargs, "target_tokens": raw_target})
        )
        return real_evict_messages(*args, **kwargs)

    monkeypatch.setattr("zeta.core.context.evict_messages", capture_target)
    compacted = await assembler.assemble_context()

    assert targets == [27]
    assert raw_results[0].tokens_after * assembler.calibration_ratio > 90
    assert compacted.compacted is True
    assert compacted.token_count * assembler.calibration_ratio < 90


@pytest.mark.asyncio
async def test_emergency_eviction_targets_half_provider_limit(
    context_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(context_root)
    for index in range(10):
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [TextContent(f"old {index}")],
                metadata={"eviction_range": True},
            )
        )
    store.append_message(
        with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER)
    )
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        token_counter=lambda message: 1
        if message.metadata.get("context_evicted")
        else 10,
    )
    assembler._request_budget.provider_budgets = assembler._request_budget.calibration.calibrate(100, 200)
    raw_target = 50
    targets: list[int] = []
    raw_results = []
    real_evict_messages = context_module.evict_messages

    def capture_target(*args, **kwargs):
        targets.append(kwargs["target_tokens"])
        raw_results.append(
            real_evict_messages(*args, **{**kwargs, "target_tokens": raw_target})
        )
        return real_evict_messages(*args, **kwargs)

    monkeypatch.setattr("zeta.core.context.evict_messages", capture_target)
    compacted = await assembler.assemble_context(force=True, emergency=True)

    assert targets == [25]
    assert raw_results[0].tokens_after * assembler.calibration_ratio > 90
    assert compacted.compacted is True
    assert compacted.token_count * assembler.calibration_ratio < 90


def _lone_tool_result_assembler(
    root: Path, result_floor: int, *after: Message
) -> ContextAssembler:
    store = ConversationStore(root)
    store.bind_owner_thread()
    store.append_message(
        Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("c1", "line\n" * 4_000))
    )
    for message in after:
        store.append_message(message)

    def count(message: Message) -> int:
        result = message.tool_result
        return 10 if result is None else result_floor + len(result.content) // 10

    return ContextAssembler(store, token_budget=400, retained_tail=1, token_counter=count)


@pytest.mark.asyncio
async def test_emergency_assembly_truncates_lone_tool_result(context_root: Path) -> None:
    assembler = _lone_tool_result_assembler(context_root, 10)
    try:
        assembled = await assembler.assemble_context(force=True, emergency=True)
    finally:
        assembler.store.close()

    (message,) = assembled.messages
    assert message.tool_result is not None
    assert "recall_history seq_start=" in message.tool_result.content
    assert assembled.token_count == 10 + len(message.tool_result.content) // 10
    assert assembled.token_count <= assembler.estimator_token_budget == 400


@pytest.mark.asyncio
async def test_emergency_assembly_raises_when_truncation_cannot_fit(
    context_root: Path,
) -> None:
    assembler = _lone_tool_result_assembler(context_root, 500)
    try:
        with pytest.raises(
            BudgetExceeded, match=r"retained tail \(2500 tokens\) exceed the token budget \(400\)"
        ):
            await assembler.assemble_context(force=True, emergency=True)
    finally:
        assembler.store.close()


@pytest.mark.asyncio
async def test_emergency_assembly_raises_when_older_result_cannot_fit(
    context_root: Path,
) -> None:
    latest = with_message_origin(text(MessageRole.USER, "next"), MessageOrigin.USER)
    assembler = _lone_tool_result_assembler(context_root, 500, latest)
    try:
        with pytest.raises(
            BudgetExceeded,
            match=r"context \(2510 tokens\) exceeds the token budget \(400\) after tool-result truncation",
        ):
            await assembler.assemble_context(force=True, emergency=True)
    finally:
        assembler.store.close()


def test_summary_usage_does_not_change_context_calibration(
    context_root: Path,
) -> None:
    assembler = ContextAssembler(ConversationStore(context_root))
    assembler._request_budget.provider_budgets = assembler._request_budget.calibration.calibrate(100, 200)

    assembler._record_session_usage({"input_tokens": 1})

    assert assembler.calibration_ratio == pytest.approx(2.0)
    assert assembler.tokens_used_this_session == 1


@pytest.mark.asyncio
async def test_cached_provider_usage_triggers_compaction(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old"), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")]) for _ in range(20)])
    assembler = ContextAssembler(
        store,
        token_budget=30,
        retained_tail=1,
        token_counter=lambda _: 1,
        backend=backend,
    )

    await assembler.assemble()
    assembler.record_usage(
        {
            "input_tokens": 18,
            "cache_read_input_tokens": 10,
            "cache_creation_input_tokens": 5,
            "output_tokens": 7,
        }
    )

    compacted = await assembler.assemble_context()

    assert compacted.compacted is True
    assert assembler.tokens_used_this_session == 40
    assert assembler.cache_read_input_tokens_this_session == 10
    assert assembler.cache_creation_input_tokens_this_session == 5
    assert assembler.uncached_input_tokens_this_session == 18
    assert assembler.output_tokens_this_session == 7


@pytest.mark.parametrize(
    ("usage", "expected_total"),
    [
        ({"input_tokens": 8, "cache_read_input_tokens": 5}, 13),
        ({"cache_read_input_tokens": 5, "output_tokens": 2}, 7),
    ],
)
def test_partial_provider_usage_counts_known_tokens(
    context_root: Path,
    usage: dict[str, int],
    expected_total: int,
) -> None:
    assembler = ContextAssembler(ConversationStore(context_root))

    assembler.record_usage(usage)

    assert assembler.tokens_used_this_session == expected_total


@pytest.mark.asyncio
async def test_compaction_is_idempotent_for_same_store_state(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(text(MessageRole.ASSISTANT, "old content"))
    store.append_message(with_message_origin(text(MessageRole.USER, "current request"), MessageOrigin.USER))
    store.append_message(text(MessageRole.ASSISTANT, "tail"))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=70,
        retained_tail=1,
        token_counter=compact_count,
        backend=backend,
    )

    await assembler.assemble()
    before = store.path.read_bytes()
    await assembler.assemble()

    assert store.path.read_bytes() == before
    assert len([entry for entry in resident_entries(store) if entry.type == "compaction"]) == 1


@pytest.mark.asyncio
async def test_over_budget_compaction_does_not_persist_marker(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old"), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])

    def output_count(message: Message) -> int:
        if message.role in {MessageRole.SYSTEM, MessageRole.COMPACTION}:
            return 1
        if message.metadata.get("compaction_summary"):
            return 100
        return 30

    assembler = ContextAssembler(
        store,
        token_budget=40,
        retained_tail=1,
        token_counter=output_count,
        backend=backend,
    )
    before = store.path.read_bytes()

    with pytest.raises(BudgetExceeded, match="compacted context"):
        await assembler.assemble()

    assert store.path.read_bytes() == before
    assert not any(entry.type == "compaction" for entry in resident_entries(store))


@pytest.mark.asyncio
async def test_repeated_compaction_replays_flattened_marker_range(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    for index in range(5):
        store.append_message(with_message_origin(text(MessageRole.USER, f"old {index}"), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "first tail"), MessageOrigin.USER))
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first summary")]),
            ScriptedTurn([TextContent("second summary")]),
        ]
    )

    def repeat_count(message: Message) -> int:
        if message.role in {
            MessageRole.SYSTEM,
            MessageRole.COMPACTION,
        } or message.metadata.get("compaction_summary"):
            return 1
        return 200

    assembler = ContextAssembler(
        store,
        token_budget=500,
        retained_tail=1,
        token_counter=repeat_count,
        backend=backend,
    )

    await assembler.assemble()
    for value in ("new one", "new two", "new tail"):
        store.append_message(with_message_origin(text(MessageRole.USER, value), MessageOrigin.USER))
    await assembler.assemble()

    markers = [entry for entry in resident_entries(store) if entry.type == "compaction"]
    assert [
        (entry.data["source_seq_start"], entry.data["source_seq_end"])
        for entry in markers
    ] == [
        (1, 5),
        (1, 9),
    ]
    assert markers[0].data["replaces"] == []
    assert markers[1].data["replaces"] == [markers[0].id]

    reopened = ConversationStore(context_root, session_id=store.session_id)
    fresh = ContextAssembler(
        reopened,
        token_budget=500,
        retained_tail=1,
        token_counter=repeat_count,
    )
    messages = await fresh.assemble()

    assert [message.role for message in messages] == [
        MessageRole.COMPACTION,
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]
    assert [
        message.metadata.get("compaction_summary")
        for message in messages
        if message.role is MessageRole.ASSISTANT
    ] == [True]
    assert all(
        value not in (block.text if isinstance(block, TextContent) else "")
        for message in messages
        for block in message.content
        for value in ("old 0", "old 4")
    )


@pytest.mark.asyncio
async def test_repeated_compaction_replacement_is_idempotent(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old"), MessageOrigin.USER))
    store.append_compaction_marker("summary", 1, 1)
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    assembler = ContextAssembler(
        store,
        token_budget=10_000,
        retained_tail=1,
        token_counter=compact_count,
    )

    first = [message.to_dict() for message in await assembler.assemble()]
    before = store.path.read_bytes()
    second = [message.to_dict() for message in await assembler.assemble()]

    assert second == first
    assert store.path.read_bytes() == before


@pytest.mark.asyncio
async def test_same_state_recompaction_survives_cold_reload(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old"), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first summary")]),
            ScriptedTurn([TextContent("second summary")]),
        ]
    )

    def same_state_count(message: Message) -> int:
        if message.role in {
            MessageRole.SYSTEM,
            MessageRole.COMPACTION,
        } or message.metadata.get("compaction_summary"):
            return 1
        if message.content[0].text.startswith("Summarize the conversation range"):
            return 10
        return 100

    assembler = ContextAssembler(
        store,
        token_budget=210,
        retained_tail=1,
        token_counter=same_state_count,
        backend=backend,
    )

    await assembler.assemble()
    first_marker = next(entry for entry in resident_entries(store) if entry.type == "compaction")
    assembler.record_usage({"input_tokens": 300})
    await assembler.assemble()
    markers = [entry for entry in resident_entries(store) if entry.type == "compaction"]

    assert markers[1].data["replaces"] == [first_marker.id]
    reopened = ConversationStore(context_root, session_id=store.session_id)
    fresh = ContextAssembler(
        reopened,
        token_budget=210,
        retained_tail=1,
        token_counter=same_state_count,
    )

    messages = await fresh.assemble()

    assert [message.role for message in messages] == [
        MessageRole.COMPACTION,
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]


def test_marker_replay_chain_uses_bounded_id_comparisons(
    context_root: Path,
) -> None:
    class CountingId(str):
        comparisons = 0

        def __eq__(self, other: object) -> bool:
            type(self).comparisons += 1
            return super().__eq__(other)

        __hash__ = str.__hash__

    chain_length = 100
    entries = [
        ConversationEntry(
            seq=index + 1,
            id=CountingId(f"marker-{index}"),
            parent_id=None,
            lane="main",
            type="compaction",
            data={
                "summary": f"summary {index}",
                "source_seq_start": 1,
                "source_seq_end": 1,
                "replaces": []
                if index == 0
                else [CountingId(f"marker-{index - 1}")],
            },
        )
        for index in range(chain_length)
    ]
    assembler = ContextAssembler(
        ConversationStore(context_root), token_budget=10_000, retained_tail=1
    )

    items = assembler._visible_items(
        entries, active_source_seqs={entry.seq for entry in entries}
    )

    assert [item.message.role for item in items] == [
        MessageRole.COMPACTION,
        MessageRole.ASSISTANT,
    ]
    # test-contract: complexity comparison count proves marker projection stays linear
    assert CountingId.comparisons <= chain_length


def test_zero_retained_tail_is_rejected(context_root: Path) -> None:
    store = ConversationStore(context_root)

    with pytest.raises(ValueError, match="at least one"):
        ContextAssembler(store, retained_tail=0)


@pytest.mark.asyncio
async def test_stale_branch_discards_summary(context_root: Path) -> None:
    store = ConversationStore(context_root)
    store.append_message(with_message_origin(text(MessageRole.USER, "old"), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))

    class RebranchingBackend:
        @owned_completion
        async def complete(self, messages: object, tool_schemas: object):
            store.append_message(with_message_origin(text(MessageRole.USER, "rebranched"), MessageOrigin.USER))
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "summary"),
            )

    assembler = ContextAssembler(
        store,
        token_budget=40,
        retained_tail=1,
        token_counter=compact_count,
        backend=RebranchingBackend(),
    )

    with pytest.raises(StaleBranchError):
        await assembler.assemble()

    assert not any(entry.type == "compaction" for entry in resident_entries(store))




@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overflow", "replace_backend"),
    [
        ("provider", False),
        ("fixed", False),
        ("fixed", True),
        ("no-progress", False),
    ],
    ids=["provider", "fixed", "fixed-replacement-backend", "no-progress"],
)
async def test_compaction_adapts_to_summary_request_overflow(
    owned_context_store: ConversationStore, overflow: str, replace_backend: bool
) -> None:
    store = owned_context_store
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("calibration")],
            metadata={"context_calibration_ratio": 1.25},
        )
    )
    for content in ("old " * 3_000, "current"):
        store.append_message(
            with_message_origin(text(MessageRole.USER, content), MessageOrigin.USER)
        )
    calls = []
    source_sizes: list[int] = []

    class SummaryBackend:
        @owned_completion
        async def complete(self, messages, tool_schemas):
            calls.append((messages, tool_schemas))
            source = messages[-1].content[0].text.split("\n\n", 1)[1]
            source_sizes.append(len(source))
            if overflow == "provider" and len(source) > 9_000:
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("context_length_exceeded", "stream error"),
                )
                return
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "summary"),
            )

    backend = SummaryBackend()
    prompt_size = {"fixed": 28_000, "no-progress": 26_000}.get(overflow)
    assembler = ContextAssembler(
        store,
        token_budget=8_192,
        retained_tail=1,
        system_prompt="system",
        backend=backend,
        compaction_policy=(
            CompactionPolicy(backend, summary_prompt="s" * prompt_size)
            if prompt_size is not None
            else None
        ),
    )
    if replace_backend:
        assembler.update_backend(SummaryBackend())

    assert assembler.estimator_token_budget == 6_553
    if prompt_size is not None:
        with pytest.raises(
            BudgetExceeded, match=r"provider request exceeds .* \(\d+ of 6553 tokens\)"
        ) as caught:
            await assembler.assemble(force=True)
        assert type(caught.value) is BudgetExceeded
        assert not calls
        assert store.compaction_marker_count() == 0
        return

    try:
        await assembler.assemble(force=True)
    except BudgetExceeded as exc:
        pytest.fail(f"compaction should shrink the source and persist a summary: {exc}")

    assert store.compaction_marker_count() == 1
    assert len(calls) > 2
    assert all(
        assembler.estimate_request(messages, tools) <= assembler.estimator_token_budget
        for messages, tools in calls
    )
    if overflow == "provider":
        assert source_sizes[0] > 9_000
        assert all(size <= 9_000 for size in source_sizes[1:])
    else:
        assert all(size <= 9_000 for size in source_sizes)


@pytest.mark.asyncio
async def test_dispatched_compaction_request_equals_admitted_request(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(
        with_message_origin(text(MessageRole.USER, "old " * 100), MessageOrigin.USER)
    )
    store.append_message(
        with_message_origin(text(MessageRole.USER, "current"), MessageOrigin.USER)
    )
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    assembler = ContextAssembler(
        store,
        token_budget=1_000,
        retained_tail=1,
        token_counter=count,
        backend=backend,
    )

    await assembler.assemble(force=True)

    dispatched_messages, dispatched_tools = backend.calls[-1]
    assert assembler.provider_attempt_estimate == assembler.estimate_request(
        dispatched_messages, dispatched_tools
    )


@pytest.mark.asyncio
async def test_compaction_summarizes_large_source_in_bounded_requests(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    old_parts = [f"fact-{index}-" + chr(65 + index) * 2_000 for index in range(4)]
    for part in old_parts:
        store.append_message(with_message_origin(text(MessageRole.USER, part), MessageOrigin.USER))
    store.append_message(with_message_origin(text(MessageRole.USER, "current request"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])] * 20)
    assembler = ContextAssembler(
        store,
        token_budget=2_000,
        retained_tail=1,
        token_counter=lambda message: (
            1
            if message.role is MessageRole.COMPACTION
            or message.metadata.get("compaction_summary")
            else 500
        ),
        backend=backend,
    )

    await assembler.assemble()

    assert store.compaction_marker_count() == 1
    assert len(backend.calls) > 1
    sources = [
        call[0][-1].content[0].text.split("\n\n", 1)[1] for call in backend.calls
    ]
    assert all(len(source) <= 4_000 for source in sources)
    assert all(any(part in source for source in sources) for part in old_parts)


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", ["…", "✅", "---"])
async def test_nonblank_non_alphanumeric_summary_is_accepted_verbatim(
    summary: str,
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent(summary)])])

    result = await CompactionPolicy(backend).summarize_chunked(
        [text(MessageRole.USER, "source")]
    )

    assert result == summary
    assert len(backend.calls) == 1


@pytest.mark.asyncio
async def test_empty_summary_is_retried_with_stronger_instruction() -> None:
    telemetry: list[dict[str, object]] = []
    backend = FakeBackend(
        [ScriptedTurn([TextContent("   ")]), ScriptedTurn([TextContent("summary")])]
    )

    result = await CompactionPolicy(backend).summarize_chunked(
        [text(MessageRole.USER, "source")], on_telemetry=telemetry.append
    )

    assert result == "summary"
    assert len(backend.calls) == 2
    retry_prompt = backend.calls[1][0][-1].content[0]
    assert isinstance(retry_prompt, TextContent)
    assert "Return a non-empty summary" in retry_prompt.text
    assert telemetry[-1]["retries"] == 1


@pytest.mark.asyncio
async def test_summary_stream_error_is_retried() -> None:
    telemetry: list[dict[str, object]] = []

    class StreamErrorBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls += 1
            if self.calls == 1:
                raise CodexStreamError("Codex output item completed with open blocks", retryable=True)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "summary"),
            )

    backend = StreamErrorBackend()
    result = await CompactionPolicy(backend).summarize_chunked(
        [text(MessageRole.USER, "source")], on_telemetry=telemetry.append
    )

    assert result == "summary"
    assert backend.calls == 2
    assert telemetry[-1]["retries"] == 1


@pytest.mark.asyncio
async def test_summary_aclose_error_propagates_after_success() -> None:
    class ClosingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            if hasattr(self, "sent"):
                raise StopAsyncIteration
            self.sent = True
            return StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "summary"),
            )

        async def aclose(self):
            raise RuntimeError("close failed")

    class Backend:
        @owned_completion
        def complete(self, messages, tool_schemas):
            return ClosingStream()

    with pytest.raises(CompletionCleanupError, match="close failed") as failure:
        await CompactionPolicy(Backend()).summarize_chunked([text(MessageRole.USER, "source")])
    # summary runs before the turn's own provider stream; the turn must still see a provider failure
    info = ObservedCompletion().error_info(failure.value)
    assert (info.code, info.provider_error) == ("backend_error", True)


@pytest.mark.asyncio
async def test_summary_aclose_cancellation_propagates_after_success() -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    class ClosingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            if hasattr(self, "sent"):
                raise StopAsyncIteration
            self.sent = True
            return StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "summary"),
            )

        async def aclose(self):
            close_started.set()
            await await_or_fail(release_close.wait(), what="release_close.wait()")

    class Backend:
        @owned_completion
        def complete(self, messages, tool_schemas):
            return ClosingStream()

    task = asyncio.create_task(
        CompactionPolicy(Backend()).summarize_chunked([text(MessageRole.USER, "source")])
    )
    await await_or_fail(close_started.wait(), what="close_started.wait()")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="task")
    release_close.set()


@pytest.mark.asyncio
async def test_summary_provider_error_stays_primary_when_aclose_fails() -> None:
    class ClosingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("provider_failed", "provider failed"),
            )

        async def aclose(self):
            raise RuntimeError("close failed")

    class Backend:
        @owned_completion
        def complete(self, messages, tool_schemas):
            return ClosingStream()

    with pytest.raises(SummaryCompletionError, match="provider failed") as raised:
        await CompactionPolicy(Backend()).summarize_chunked([text(MessageRole.USER, "source")])
    assert raised.value.code == "provider_failed"


@pytest.mark.asyncio
async def test_chunked_compaction_maps_chunks_with_bounded_overlap_and_order() -> None:
    class OverlapBackend(CompletionBackend):
        def __init__(self) -> None:
            self.active = 0
            self.maximum = 0
            self.sources: list[str] = []

        @owned_completion
        async def complete(self, messages, tool_schemas):
            source = messages[-1].content[0].text.split("\n\n", 1)[1]
            self.sources.append(source)
            self.active += 1
            self.maximum = max(self.maximum, self.active)
            await asyncio.sleep(0.01 * (5 - len(self.sources)))
            self.active -= 1
            label = (
                source.split("chunk-")[1].split("-")[0]
                if "chunk-" in source
                else "reduce"
            )
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, f"summary-{label}"),
            )

    backend = OverlapBackend()
    result = await CompactionPolicy(backend).summarize_chunked(
        [text(MessageRole.USER, f"chunk-{index}-" + "x" * 40) for index in range(8)],
        max_source_tokens=30,
    )

    assert backend.maximum <= 3
    assert backend.maximum > 1
    assert result.startswith("summary-")
    map_sources = [source for source in backend.sources if "chunk-" in source]
    assert map_sources == sorted(
        map_sources, key=lambda source: int(source.split("chunk-")[1].split("-")[0])
    )
    reduction = [source for source in backend.sources if "summary-" in source]
    assert reduction
    assert [reduction[-1].index(f"summary-{index}") for index in range(8)] == sorted(
        reduction[-1].index(f"summary-{index}") for index in range(8)
    )


@pytest.mark.asyncio
async def test_chunked_compaction_cancellation_cleans_up_map_tasks() -> None:
    started: list[int] = []
    finalized: list[int] = []

    class CancelBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            index = len(started)
            started.append(index)
            try:
                await asyncio.sleep(10)
            finally:
                finalized.append(index)
            yield StreamEvent(
                StreamEventType.MESSAGE_END, message=text(MessageRole.ASSISTANT, "ok")
            )

    task = asyncio.create_task(
        CompactionPolicy(CancelBackend()).summarize_chunked(
            [text(MessageRole.USER, "x" * 80) for _ in range(8)], max_source_tokens=30
        )
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="task")
    assert set(finalized) == set(started)
    assert len(started) <= 3


@pytest.mark.asyncio
async def test_chunked_error_closes_all_started_streams_and_does_not_start_queued() -> (
    None
):
    started: list[int] = []
    closed: list[int] = []

    class ErrorBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            index = len(started)
            started.append(index)
            try:
                if index == 0:
                    yield StreamEvent(StreamEventType.RETRY)
                    yield StreamEvent(
                        StreamEventType.ERROR,
                        error=ErrorInfo("failed", "map failed"),
                    )
                    return
                await asyncio.sleep(10)
                yield StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=text(MessageRole.ASSISTANT, "ok"),
                )
            finally:
                closed.append(index)

    with pytest.raises(Exception, match="map failed"):
        await CompactionPolicy(ErrorBackend()).summarize_chunked(
            [text(MessageRole.USER, f"chunk-{i}-" + "x" * 40) for i in range(8)],
            max_source_tokens=30,
        )
    assert set(closed) == set(started)
    assert len(started) <= 3


@pytest.mark.asyncio
async def test_chunked_telemetry_uses_provider_model_and_bounded_sanitized_usage() -> (
    None
):
    telemetry: list[dict] = []

    class ProviderBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            yield StreamEvent(StreamEventType.MESSAGE_START, data={"model": "model-a"})
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="x")
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "summary"),
                data={
                    "usage": {
                        "input_tokens": 2,
                        "output_tokens": 3,
                        "secret": "nope",
                        "content": {"bad": 1},
                    }
                },
            )

    await CompactionPolicy(ProviderBackend()).summarize_chunked(
        [text(MessageRole.USER, "x" * 80) for _ in range(4)],
        max_source_tokens=30,
        on_telemetry=telemetry.append,
    )
    assert telemetry
    assert telemetry[-1]["models"] == ["model-a"]
    assert telemetry[-1]["output_tokens"] == 3 * (telemetry[-1]["chunk_count"] + 1)
    assert set(telemetry[-1]) == {
        "source_size",
        "chunk_count",
        "map_seconds",
        "reduce_seconds",
        "total_seconds",
        "retries",
        "output_tokens",
        "models",
    }


@pytest.mark.asyncio
async def test_chunked_compaction_counts_retry_events_in_telemetry() -> None:
    telemetry: list[dict[str, object]] = []
    calls = 0

    class RetryBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            nonlocal calls
            call = calls
            calls += 1
            source = messages[-1].content[0].text.split("\n\n", 1)[1]
            if call in {0, 2} or "summary" in source:
                yield StreamEvent(StreamEventType.RETRY)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "summary"),
            )

    await CompactionPolicy(RetryBackend()).summarize_chunked(
        [text(MessageRole.USER, "x" * 80) for _ in range(4)],
        max_source_tokens=30,
        on_telemetry=telemetry.append,
    )

    assert telemetry[-1]["retries"] == 3


@pytest.mark.asyncio
async def test_compaction_retries_only_before_no_reset_output() -> None:
    class RetryBeforeOutputBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls += 1
            if self.calls == 1:
                raise CodexStreamError("Codex output item completed with open blocks", retryable=True)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "fresh"),
            )

    retry_backend = RetryBeforeOutputBackend()
    summary = await CompactionPolicy(retry_backend).summarize_chunked(
        [text(MessageRole.USER, "source")]
    )

    assert summary == "fresh"
    assert retry_backend.calls == 2

    class FailAfterOutputBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls += 1
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="stale")
            raise CodexStreamError("Codex output item completed with open blocks", retryable=True)

    committed_backend = FailAfterOutputBackend()
    with pytest.raises(SummaryCompletionError, match="open blocks"):
        await CompactionPolicy(committed_backend).summarize_chunked(
            [text(MessageRole.USER, "source")]
        )
    assert committed_backend.calls == 1


@pytest.mark.asyncio
async def test_chunked_compaction_reports_non_content_telemetry() -> None:
    telemetry: list[dict[str, object]] = []
    backend = FakeBackend(
        [ScriptedTurn([TextContent("summary")], usage={"output_tokens": 2})] * 40
    )
    await CompactionPolicy(backend).summarize_chunked(
        [text(MessageRole.USER, "x" * 80) for _ in range(8)],
        max_source_tokens=30,
        on_telemetry=telemetry.append,
    )
    assert telemetry
    assert telemetry[-1]["chunk_count"] > 1
    assert telemetry[-1]["source_size"] > 0
    assert telemetry[-1]["map_seconds"] >= 0
    assert telemetry[-1]["total_seconds"] >= telemetry[-1]["map_seconds"]


@pytest.mark.asyncio
async def test_summary_request_carries_no_session_system_prompt(
    owned_context_store: ConversationStore,
) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "old " * 100))
    store.append_message(text(MessageRole.USER, "current request"))
    backend = FakeBackend([ScriptedTurn([TextContent("summary")])] * 10)
    assembler = ContextAssembler(
        store,
        token_budget=200,
        retained_tail=1,
        system_prompt="SESSION-RULES " * 20,
        backend=backend,
    )

    await assembler.assemble_context()

    assert backend.calls
    sent = [
        block.text
        for messages, _tools in backend.calls
        for message in messages
        for block in message.content
    ]
    assert not any("SESSION-RULES" in part for part in sent), sent
    from zeta.compaction import SUMMARY_ROLE

    assert all(
        messages[0].content[0].text == SUMMARY_ROLE for messages, _ in backend.calls
    )


@pytest.mark.asyncio
async def test_compaction_splits_source_rejected_by_session_admission(
    owned_context_store: ConversationStore,
) -> None:
    store = owned_context_store
    store.append_message(
        text(MessageRole.USER, "fact-1 " + "word " * 14_400 + " fact-2")
    )
    store.append_message(text(MessageRole.USER, "current request"))
    estimates: list[int] = []

    class OrderedBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            estimates.append(assembler.estimate_request(messages, tool_schemas))
            source = messages[-1].content[0].text.split("\n\n", 1)[1]
            summary = " ".join(re.findall(r"fact-[12]", source)) or "no facts"
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, summary),
            )

    def dense_count(message: Message) -> int:
        # denser than the 4 characters per token that sizes summary chunks
        return sum(len(block.text) for block in message.content) // 2 + 1

    assembler = ContextAssembler(
        store,
        token_budget=32_000,
        retained_tail=1,
        token_counter=dense_count,
        backend=OrderedBackend(),
    )

    try:
        assembled = await assembler.assemble_context()
    except RequestBudgetExceeded as exc:
        pytest.fail(f"compaction should split and admit the source: {exc}")

    assert assembled.compacted
    assert len(estimates) >= 3  # At least two maps and a reduce.
    assert max(estimates) <= 32_000
    with ConversationStore(store.root_dir, session_id=store.session_id) as reopened:
        markers = [
            entry for entry in branch_entries(reopened) if entry.type == "compaction"
        ]
    assert len(markers) == 1
    assert markers[0].data["summary"] == "fact-1 fact-2"


@pytest.mark.asyncio
async def test_compaction_skips_summary_when_fixed_prompt_cannot_fit(
    owned_context_store: ConversationStore,
) -> None:
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "old context"))
    store.append_message(text(MessageRole.USER, "current request"))
    before = store.path.read_bytes()
    backend = FakeBackend([])
    assembler = ContextAssembler(
        store,
        token_budget=32_000,
        retained_tail=1,
        system_prompt=text(MessageRole.SYSTEM, "word " * 26_000),
        backend=backend,
    )

    with pytest.raises(BudgetExceeded, match="system prompt and retained tail"):
        await assembler.assemble_context()

    assert not backend.calls
    assert store.path.read_bytes() == before


@pytest.mark.asyncio
async def test_provider_context_error_never_retries_the_same_source_unchanged() -> None:
    sources: list[str] = []

    class SmallWindowBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            sources.append(messages[-1].content[0].text.split("\n\n", 1)[1])
            if len(sources[-1]) > 2_000:
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("context_length_exceeded", "stream error"),
                )
                return
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, "s"),
            )

    result = await CompactionPolicy(SmallWindowBackend()).summarize_chunked(
        [text(MessageRole.USER, "x" * 40_000)]
    )

    assert result == "s"
    assert all(len(b) < len(a) for a, b in pairwise(sources) if len(a) > 2_000)


@pytest.mark.asyncio
async def test_context_error_with_empty_split_summaries_uses_bounded_fallback() -> None:
    calls = 0
    telemetry: list[dict[str, object]] = []

    class ContextThenEmptyBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("context_length_exceeded", "stream error"),
                )
                return
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, ""),
            )

    result = await CompactionPolicy(ContextThenEmptyBackend()).summarize_chunked(
        [text(MessageRole.USER, "x" * 150)],
        max_source_tokens=60,
        on_telemetry=telemetry.append,
    )

    assert result.startswith("[automatic fallback summary:")
    assert len(result) <= 120
    assert calls == 7
    # Both parts fall back to the same whole-source fallback, which is kept once
    # and returned; no third fallback of the source is needed.
    assert telemetry[-1]["fallback_count"] == 2


@pytest.mark.asyncio
async def test_chunked_telemetry_counts_map_fallbacks_before_normal_reduce() -> None:
    telemetry: list[dict[str, object]] = []

    class PartlyEmptyBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            source = messages[-1].content[0].text.split("\n\n", 1)[1]
            is_map_request = source.startswith('[{"')
            output = (
                ""
                if is_map_request and ("chunk-0-" in source or "chunk-1-" in source)
                else "summary"
            )
            if source.startswith('["'):
                output = "reduced"
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, output),
            )

    result = await CompactionPolicy(PartlyEmptyBackend()).summarize_chunked(
        [text(MessageRole.USER, f"chunk-{index}-" + "x" * 40) for index in range(8)],
        max_source_tokens=30,
        on_telemetry=telemetry.append,
    )

    assert result == "reduced"
    assert telemetry[-1]["fallback_count"] == 2


@pytest.mark.asyncio
async def test_oversized_message_fallback_uses_original_structured_message() -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("")])] * 100)

    result = await CompactionPolicy(backend).summarize_chunked(
        [text(MessageRole.USER, "UNIQUE-CONTENT-" + "x" * 1_000)],
        max_source_tokens=40,
    )

    assert "UNIQUE-CONTENT" in result


@pytest.mark.asyncio
async def test_oversized_message_fallback_appears_once_across_its_fragments() -> None:
    reduce_sources: list[str] = []

    class EmptyMapBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            source = messages[-1].content[0].text.split("\n\n", 1)[1]
            output = ""
            if source.startswith('["'):
                reduce_sources.append(source)
                output = "reduced"
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, output),
            )

    result = await CompactionPolicy(EmptyMapBackend()).summarize_chunked(
        [text(MessageRole.USER, "UNIQUE-CONTENT-" + "x" * 6_000)],
        max_source_tokens=500,
    )

    assert result == "reduced"
    assert len(reduce_sources) == 1
    summaries = json.loads(reduce_sources[0])
    assert sum("UNIQUE-CONTENT" in summary for summary in summaries) == 1, summaries
    assert all(summary.strip() for summary in summaries), summaries


@pytest.mark.asyncio
async def test_oversized_message_keeps_its_tail_when_only_the_head_is_summarized() -> None:
    reduce_sources: list[str] = []

    class HeadOnlyBackend(CompletionBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            source = messages[-1].content[0].text.split("\n\n", 1)[1]
            output = ""
            if source.startswith('["'):
                reduce_sources.append(source)
                output = "reduced"
            elif source.startswith('{"'):
                output = "MODEL-SUMMARY-OF-HEAD"
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=text(MessageRole.ASSISTANT, output),
            )

    result = await CompactionPolicy(HeadOnlyBackend()).summarize_chunked(
        [text(MessageRole.ASSISTANT, "HEAD\n" + "x" * 6_000 + "\nTAIL-LINE-UNIQUE")],
        max_source_tokens=500,
    )

    assert result == "reduced"
    assert len(reduce_sources) == 1
    summaries = json.loads(reduce_sources[0])
    assert summaries[0] == "MODEL-SUMMARY-OF-HEAD", summaries
    assert sum("TAIL-LINE-UNIQUE" in summary for summary in summaries) == 1, summaries
    assert len(summaries) == 2, summaries


@pytest.mark.asyncio
async def test_bounded_fallback_uses_space_left_after_retained_messages(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(text(MessageRole.ASSISTANT, "x" * 30))
    store.append_message(with_message_origin(text(MessageRole.USER, "retained"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("")])] * 20)

    def count_with_large_tail(message: Message) -> int:
        if message.role in {MessageRole.COMPACTION, MessageRole.SYSTEM}:
            return 1
        if message.metadata.get("compaction_summary"):
            return (len(message.content[0].text) + 9) // 10
        if message.role is MessageRole.USER:
            return 18
        return 30

    assembler = ContextAssembler(
        store,
        token_budget=23,
        retained_tail=1,
        token_counter=count_with_large_tail,
        backend=backend,
    )

    compacted = await assembler.assemble_context()

    assert compacted.token_count <= 25


@pytest.mark.asyncio
async def test_bounded_fallback_keeps_small_compacted_context_in_budget(
    context_root: Path,
) -> None:
    store = ConversationStore(context_root)
    store.append_message(text(MessageRole.ASSISTANT, "old source"))
    store.append_message(with_message_origin(text(MessageRole.USER, "tail"), MessageOrigin.USER))
    backend = FakeBackend([ScriptedTurn([TextContent("")])] * 20)

    def small_budget_count(message: Message) -> int:
        if message.role in {MessageRole.COMPACTION, MessageRole.SYSTEM}:
            return 1
        if message.metadata.get("compaction_summary"):
            return (len(message.content[0].text) + 3) // 4
        if message.content[0].text == "tail":
            return 1
        if message.content[0].text.startswith("Summarize the conversation range"):
            return 10
        return 30

    assembler = ContextAssembler(
        store,
        token_budget=20,
        retained_tail=1,
        token_counter=small_budget_count,
        backend=backend,
    )

    compacted = await assembler.assemble_context()

    assert compacted.token_count <= 20
    assert store.compaction_marker_count() == 1


@pytest.mark.asyncio
async def test_model_context_strips_client_delivery_marker(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    message = with_message_origin(
        Message(MessageRole.USER, [TextContent("hello")]), MessageOrigin.USER
    )
    store.append_client_delivery(
        "private-context-id",
        "send",
        "delivered",
        {"accepted": True, "session_id": store.session_id},
        message=message,
    )

    assembled = await ContextAssembler(store).assemble()

    assert len(assembled) == 1
    assert "zeta_client_delivery_id" not in assembled[0].metadata
    store.close()


@pytest.mark.asyncio
async def test_ephemeral_host_instruction_counts_toward_context_budget_without_persisting(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(text(MessageRole.USER, "request"))

    def exact_text_tokens(message: Message) -> int:
        return sum(
            len(block.text)
            for block in message.content
            if isinstance(block, TextContent)
        )

    assembler = ContextAssembler(
        store,
        # the working-directory notice rides with every request
        token_budget=100 + exact_text_tokens(working_directory_notice(store.cwd)),
        system_prompt="base",
        token_counter=exact_text_tokens,
    )
    instruction = "host instruction " * 8

    assert not await assembler.prepare_context()
    assert await assembler.prepare_context(system_append=instruction)
    assembled = await assembler.assemble_context(
        force=True,
        system_append=instruction,
    )

    assert assembled.messages[0].content[-1].text.endswith(instruction)
    assert assembled.token_count >= len(instruction)
    assert all(instruction not in json.dumps(entry.data) for entry in branch_entries(store))


@pytest.mark.asyncio
async def test_ephemeral_system_append_with_empty_base_is_used(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    try:
        store.append_message(text(MessageRole.USER, "request"))
        assembler = ContextAssembler(store, system_prompt="")
        instruction = "request-local host instruction"

        without_append = await assembler.assemble_context()
        assembled = await assembler.assemble_context(system_append=instruction)
        system_messages = [msg for msg in assembled.messages if msg.role is MessageRole.SYSTEM]

        assert system_messages == [
            text(MessageRole.SYSTEM, instruction), working_directory_notice(store.cwd),
        ], (
            "the system append must be the system message when the base is empty"
        )
        assert assembled.messages[0] == system_messages[0]
        assert assembled.token_count > without_append.token_count
        assert all(instruction not in json.dumps(entry.data) for entry in branch_entries(store))
    finally:
        store.close()


TOOL_SCHEMAS = ({"name": "probe", "description": "d", "input_schema": {}},)


async def _turn(assembler: ContextAssembler) -> tuple[bool, AssembledContext, int]:
    needs = await assembler.prepare_context()
    context = await assembler.assemble_context()
    return needs, context, assembler.estimate_request(context.messages, TOOL_SCHEMAS)


@pytest.mark.asyncio
async def test_turn_counts_only_new_messages_after_the_first_turn(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    for index in range(40):
        role = MessageRole.USER if index % 2 == 0 else MessageRole.ASSISTANT
        store.append_message(text(role, f"message {index} " * 20))
    counted: list[Message] = []

    def counter(message: Message) -> int:
        if message.role is not MessageRole.SYSTEM:
            counted.append(message)
        return context_module._message_token_count(message)

    assembler = ContextAssembler(
        store, token_budget=1_000_000, system_prompt="system", token_counter=counter
    )
    await _turn(assembler)
    await _turn(assembler)
    store.append_message(text(MessageRole.USER, "new"))
    counted.clear()

    await _turn(assembler)

    assert len(counted) <= 2, len(counted)
    assert all(message.content == [TextContent("new")] for message in counted)


def _append_read_exchange(store: ConversationStore, index: int) -> None:
    call = ToolCall(f"read-{index}", "read", {"path": f"file-{index}.txt"})
    store.append_message(
        with_message_origin(
            text(MessageRole.USER, f"read file {index}"), MessageOrigin.USER
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult(call.id, f"line {index}\n" * 300),
        )
    )
    store.append_message(text(MessageRole.ASSISTANT, f"file {index} read"))


@pytest.mark.asyncio
async def test_turn_after_eviction_counts_only_new_messages(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    counted: list[Message] = []

    def counter(message: Message) -> int:
        if message.role is not MessageRole.SYSTEM:
            counted.append(message)
        return context_module._message_token_count(message)

    assembler = ContextAssembler(
        store, token_budget=20_000, system_prompt="system", token_counter=counter
    )
    for index in range(80):
        _append_read_exchange(store, index)
        _, context, _ = await _turn(assembler)
        if context.compacted:
            break
    assert context.compacted
    pinned_text = f"read file {index}"
    await _turn(assembler)
    store.append_message(text(MessageRole.USER, "new"))
    counted.clear()

    _, context, _ = await _turn(assembler)

    assert not context.compacted
    assert sum("source_seq" in m.metadata for m in context.messages) >= 10
    # Only the new row and the marker's small pinned request are counted again.
    new_counts = [m for m in counted if m.content == [TextContent("new")]]
    assert len(new_counts) <= 2, len(new_counts)
    assert {m.content[0].text for m in counted} <= {"new", pinned_text}, len(counted)
    assert len(counted) <= 6, len(counted)


@pytest.mark.asyncio
async def test_token_cache_on_and_off_give_identical_turns_across_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = [ConversationStore(tmp_path / name) for name in ("on", "off")]
    cached, uncached = (
        ContextAssembler(store, token_budget=20_000, system_prompt="system")
        for store in stores
    )
    # test-contract: seam bind no messages so every count is recomputed
    monkeypatch.setattr(uncached._token_counts, "track", lambda pairs: None)
    compacted = 0
    for index in range(80):
        for store in stores:
            _append_read_exchange(store, index)
        cached_needs, cached_context, cached_estimate = await _turn(cached)
        uncached_needs, uncached_context, uncached_estimate = await _turn(uncached)
        compacted += cached_context.compacted

        assert cached_needs is uncached_needs
        assert cached_context.compacted is uncached_context.compacted
        assert [m.to_dict() for m in cached_context.messages] == [
            m.to_dict() for m in uncached_context.messages
        ]
        assert (
            cached_context.token_count
            == uncached_context.token_count
            == sum(map(context_module._message_token_count, cached_context.messages))
        )
        assert cached_estimate == uncached_estimate
    markers = [
        [
            # Replaced marker ids are random per store; their count must match.
            {
                **entry.data,
                "replaces": len(entry.data.get("replaces", [])),
                "view_base": "view_base" in entry.data,
            }
            for entry in branch_entries(store)
            if entry.type == "compaction"
        ]
        for store in stores
    ]
    assert markers[0] == markers[1]
    assert compacted >= 2, compacted
    assert {marker.get("kind") for marker in markers[0]} == {EVICTION_KIND}


@pytest.mark.asyncio
async def test_system_prompt_change_during_preparation_is_retried(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        backend,
        store,
        system_prompt="old prompt",
        skill_catalog=SkillCatalog.empty(),
    )
    assembler = loop.context_assembler
    started = threading.Event()
    release = threading.Event()
    calls = 0
    real_prepare = assembler._preparation_owner._prepare

    def blocked_prepare(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(2)
        return real_prepare(*args, **kwargs)

    assembler._preparation_owner._prepare = blocked_prepare
    preparation = asyncio.create_task(assembler.prepare_context())
    try:
        assert await asyncio.to_thread(started.wait, 2)
        _update_prompt(assembler, Message(MessageRole.SYSTEM, [TextContent("new prompt")]))
        release.set()
        await asyncio.wait_for(preparation, 10)
        messages = await asyncio.wait_for(assembler.assemble(), 10)
        assert messages[0].content[0].text == "new prompt"
        assert calls == 2
    finally:
        if not preparation.done():
            preparation.cancel()
            await asyncio.wait_for(preparation, 10)
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_words", [1, 7000])
async def test_measure_compaction_pressure_matches_production_floor(owned_context_store, prompt_words):
    from dataclasses import asdict

    from zeta.context_accounting import message_token_count

    store = owned_context_store
    user = with_message_origin(text(MessageRole.USER, "latest user"), MessageOrigin.USER)
    call = ToolCall("call-1", "read", {"path": "synthetic"})
    assistant = Message(MessageRole.ASSISTANT, [ToolUseContent(call)])
    result = Message(MessageRole.TOOL_RESULT, [TextContent("result")], tool_result=ToolResult(call.id, "result"))
    prompt = text(MessageRole.SYSTEM, "synthetic floor " * prompt_words)
    store.append_message(with_message_origin(text(MessageRole.USER, "covered"), MessageOrigin.USER))
    store.append_compaction_marker("fixed summary", 1, 1)
    store.append_message(text(MessageRole.ASSISTANT, "compactible history"))
    assembler = ContextAssembler(store, token_budget=80_000, retained_tail=1, system_prompt=prompt)
    before = store.path.read_bytes()
    head = store.active_branch_head_id()
    projected = [user, assistant, result]
    measured = await assembler.measure_compaction_pressure(projected)
    assert store.path.read_bytes() == before and store.active_branch_head_id() == head
    assert assembler.token_budget == 80_000 and assembler.last_context is None
    assert all(type(value) is int for value in asdict(measured).values())
    assert (measured.fixed_floor_tokens > 8192) == (prompt_words == 7000)

    for message in projected:
        store.append_message(message)
    full = await assembler.assemble_context()
    floor = sum(message_token_count(m) for m in full.messages if m != text(MessageRole.ASSISTANT, "compactible history"))
    assert asdict(measured) == {"fixed_floor_tokens": floor, "pressured_context_tokens": full.token_count}
    assert floor < full.token_count
    with pytest.raises(ValueError, match="pressure messages"):
        await assembler.measure_compaction_pressure([])


@pytest.mark.asyncio
async def test_a_compaction_summary_is_counted_once_across_assemblies(owned_context_store):
    # A cold prepare counted every summary on each count of the context (the
    # tail search counts once per candidate), so a session with 20 large
    # summaries spent seconds of CPU per wake on a loaded runner.
    store = owned_context_store
    store.append_message(text(MessageRole.USER, "covered"))
    store.append_compaction_marker("summary sentinel", 1, 1)
    for turn in range(6):
        store.append_message(text(MessageRole.USER, f"prompt {turn}"))
        store.append_message(text(MessageRole.ASSISTANT, f"answer {turn} " * 40))
    summary_counts = []

    def count(message: Message) -> int:
        body = "".join(block.text for block in message.content if isinstance(block, TextContent))
        if "summary sentinel" in body:
            summary_counts.append(body)
        return max(1, len(body) // 4)

    assembler = ContextAssembler(store, token_budget=100_000, retained_tail=1, token_counter=count)
    summary_counts.clear()  # the resume display estimate counts it once, before any assembly
    first = await assembler.assemble_context()
    second = await assembler.assemble_context()
    assert any("summary sentinel" in str(m.to_dict()) for m in first.messages)
    assert first.token_count == second.token_count
    assert len(summary_counts) == 1, f"the summary was counted {len(summary_counts)} times"


@pytest.mark.asyncio
async def test_pressure_measurement_retries_changed_branch_and_prompt(owned_context_store):
    store = owned_context_store
    entered, release = threading.Event(), threading.Event()
    old_prompt = text(MessageRole.SYSTEM, "old prompt")
    new_prompt = text(MessageRole.SYSTEM, "new prompt")
    pressure = [text(MessageRole.ASSISTANT, "pressure"), text(MessageRole.ASSISTANT, "tail")]

    def count_message(message):
        content = message.content[0].text
        if content == "old prompt":
            entered.set()
            assert release.wait(hang_guard(10)), "test did not release measurement"
        return {"old prompt": 123, "new prompt": 20, "new branch": 9}.get(content, 1)

    assembler = ContextAssembler(store, token_budget=30, retained_tail=1, system_prompt=old_prompt, token_counter=count_message)
    task = asyncio.create_task(assembler.measure_compaction_pressure(pressure))
    try:
        assert await asyncio.to_thread(entered.wait, hang_guard(10)), "measurement did not reach old snapshot"
        store.append_message(text(MessageRole.ASSISTANT, "new branch"))
        _update_prompt(assembler, new_prompt)
        release.set()
        measured = await await_or_fail(task, what="pressure measurement")
        # 20 prompt + 1 working-directory notice + 1 tail (+ 10 pressured)
        assert (measured.fixed_floor_tokens, measured.pressured_context_tokens) == (22, 32)
    finally:
        release.set()
        await await_or_fail(task, what="pressure measurement")


@pytest.mark.asyncio
async def test_working_directory_follows_the_cached_system_block(tmp_path: Path) -> None:
    # The prompt names instruction files relative to the checkout, so the
    # absolute working directory must reach the model after the system
    # breakpoint, never inside the cached system block.
    checkout = tmp_path / "repo" / ".worktrees" / "alpha"
    checkout.mkdir(parents=True)
    store = ConversationStore(tmp_path / "session", cwd=checkout)
    try:
        store.append_message(text(MessageRole.USER, "hello"))
        assembler = ContextAssembler(store, token_budget=50_000, system_prompt="system rules")
        assembled = await assembler.assemble_context()
        payload = build_messages_payload(
            assembled.messages, [], model="claude-test", max_tokens=4096, thinking_budget=0
        )
    finally:
        store.close()

    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert str(checkout) not in json.dumps(payload["system"])
    head = payload["messages"][0]
    assert head["role"] == "user"
    assert f"working directory: {checkout}" in json.dumps(head["content"]), "cwd missing after the system block"
    assert payload["messages"][-1]["content"][-1]["text"] == "hello"
