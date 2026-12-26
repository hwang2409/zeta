import asyncio
import hashlib
import json
import threading

import pytest

from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import hang_guard
from zeta.agent.pending_delivery import NotificationInput, StepDeliveryFlow
from zeta.core.context import ContextAssembler
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, TextContent


async def deliver(store, kind, handle, **fields):
    flow = StepDeliveryFlow(store)
    data = {**notification_payloads()[kind], "child_instance_id": handle, **fields}
    if kind == "agent_completion":
        row, _ = store.append_agent_notification_if_absent(data)
    else:
        row = (await flow.produce(NotificationInput(kind, data, dedupe_key=data.get("question_id")))).entries[0]
    staged = await flow.prepare_request("after_tools", [])
    assert staged.notification_ids == (row.id,)
    await flow.acknowledge_active()
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("consumed")]))
    return row.id


def install_view(store, kind, notification_id, *, count, transform=lambda line: line):
    source = next(ref for ref in store.branch_refs() if ref.type == "message")
    digest = hashlib.sha256(json.dumps(
        ["zeta.notification.unresolved", 1, kind, notification_id, "root:1", None],
        separators=(",", ":"),
    ).encode()).hexdigest()
    identity = f"{kind} {digest}"
    receipt = Message(
        MessageRole.SYSTEM, [TextContent(transform(f"@zeta-unresolved/1 {identity}\told notice"))],
        metadata={"eviction_receipt": "notification", "zeta.notification_bundle": 1,
                  "zeta.notification_unresolved_count": count},
    )
    return store.append_compaction_marker(
        "notification view", source.seq, store.active_branch_head_sequence(), kind="evict",
        view=[{"seq": source.seq, "message": receipt.to_dict()}],
    )


def bundles(context):
    return [m for m in context.messages if m.metadata.get("eviction_receipt") == "notification"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["hold", "stall"])
async def test_undelivered_later_activity_settles_a_delivered_notice(tmp_path, kind):
    with ConversationStore(tmp_path) as store:
        item_id = await deliver(store, f"child_{kind}", "root:1")
        marker = install_view(store, kind, item_id, count=1)
        await StepDeliveryFlow(store).produce(NotificationInput(
            "child_idle", {**notification_payloads()["child_idle"], "display_only": True},
        ))
        context = await ContextAssembler(store, token_budget=12_000).assemble_context()
        assert store.latest_compaction_marker().id != marker.id, "undelivered activity must trigger settlement below hysteresis"
        (receipt,) = bundles(context)
        assert receipt.metadata["zeta.notification_unresolved_count"] == 0
        assert f"child_{kind}" in receipt.content[0].text
        assert "child_idle" not in receipt.content[0].text


@pytest.mark.asyncio
async def test_declared_zero_with_machine_line_rebuilds(tmp_path):
    with ConversationStore(tmp_path) as store:
        item_id = await deliver(store, "child_hold", "root:1")
        marker = install_view(store, "hold", item_id, count=0)
        context = await ContextAssembler(store, token_budget=12_000).assemble_context()
        assert store.latest_compaction_marker().id != marker.id, "declared zero cannot hide an unresolved machine line"
        (receipt,) = bundles(context)
        assert receipt.metadata["zeta.notification_unresolved_count"] == 1


@pytest.mark.asyncio
async def test_legacy_view_rebuilds_from_active_raw_delivery(tmp_path):
    with ConversationStore(tmp_path) as store:
        await deliver(store, "child_hold", "root:1")
        source = next(ref for ref in store.branch_refs() if ref.type == "message")
        legacy = Message(MessageRole.SYSTEM, [TextContent("old lossy prose")],
                         metadata={"eviction_receipt": "notification"})
        store.append_compaction_marker(
            "legacy view", source.seq, store.active_branch_head_sequence(), kind="evict",
            view=[{"seq": source.seq, "message": legacy.to_dict()}],
        )
        context = await ContextAssembler(store, token_budget=12_000).assemble_context()
        (receipt,) = bundles(context)
        assert "@zeta-unresolved/1 " in receipt.content[0].text, "legacy view must recover the represented hold from raw delivery"


@pytest.mark.asyncio
async def test_growing_eviction_keeps_one_bundle_with_overflow_and_reactivation(tmp_path):
    with ConversationStore(tmp_path) as store:
        assembler = ContextAssembler(store, token_budget=12_000)
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("old filler " * 9000)]))

        for index in range(20):
            await deliver(store, "child_idle", f"root:{index + 1}")
        for handle in ("root:21", "root:1"):
            await deliver(store, "child_idle", handle)
            context = await assembler.assemble_context(force=True, bypass_eviction_hysteresis=True)
            packed = bundles(context)
            assert len(packed) == 1, "fresh eviction must pack all settled lanes at one raw anchor"
            assert "overflow" in packed[0].content[0].text.lower()
            assert len(packed[0].content[0].text) <= 10_880


@pytest.mark.asyncio
async def test_long_handle_and_question_survive_packing_and_reopen(tmp_path):
    from zeta.context_eviction.notification_lanes import PendingQuestionSnapshot

    handle = "x" * 800
    other = "x" * 799 + "y"
    question = "question-" + "q" * 119
    pending = frozenset({(other, question)})
    generation = 0

    def bind(assembler):
        assembler.notification_lifecycle = lambda full: PendingQuestionSnapshot(
            1, generation, pending if full else frozenset(),
        )
        return assembler

    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        hold = await deliver(store, "child_hold", handle)
        ask = await deliver(store, "child_question", other, question_id=question)
        assembler = bind(ContextAssembler(store, token_budget=12_000))
        (receipt,) = bundles(await assembler.assemble_context(force=True))
        lines = receipt.content[0].text.splitlines()
        assert len(lines) == 2 and all(len(line) + 1 <= 768 for line in lines)
        tokens = tuple(line.partition("\t")[0] for line in lines)
        assert len(set(tokens)) == 2
    with ConversationStore(tmp_path, session_id=session_id) as store:
        assembler = bind(ContextAssembler(store, token_budget=12_000))
        (receipt,) = bundles(await assembler.assemble_context())
        assert tuple(line.partition("\t")[0] for line in receipt.content[0].text.splitlines()) == tokens
        await StepDeliveryFlow(store).produce(NotificationInput(
            "child_stall", {**notification_payloads()["child_stall"], "child_instance_id": other},
        ))
        (receipt,) = bundles(await assembler.assemble_context())
        assert tokens[0] in receipt.content[0].text, "same-prefix child cannot settle the hold"
        pending = frozenset()
        generation += 1
        await StepDeliveryFlow(store).produce(NotificationInput(
            "question_answer_ack", {"child_instance_id": other, "question_id": question},
        ))
        store.append_agent_notification_if_absent({
            **notification_payloads()["agent_completion"], "child_instance_id": handle, "display_only": True,
        })
        (receipt,) = bundles(await assembler.assemble_context())
        assert all(token not in receipt.content[0].text for token in tokens)
        rows = {ref.id: store.entry(ref) for ref in store.branch_refs() if ref.id in {hold, ask}}
        assert rows[hold].data["child_instance_id"] == handle
        assert rows[ask].data["child_instance_id"] == other
        assert rows[ask].data["question_id"] == question


@pytest.mark.asyncio
async def test_blocked_reuse_retries_after_token_snapshot(tmp_path, monkeypatch):
    import zeta.core.context_parts.runs as runs_module

    with ConversationStore(tmp_path) as store:
        store.bind_owner_thread()
        await deliver(store, "child_hold", "root:1")
        assembler = ContextAssembler(store, token_budget=12_000)
        await assembler.assemble_context(force=True)
        entered = asyncio.Event()
        released = threading.Event()
        loop = asyncio.get_running_loop()
        owner_thread = threading.get_ident()
        plan = runs_module.plan_bounded_reuse
        snapshots = []

        def blocked(bundle, tokens):
            assert threading.get_ident() != owner_thread
            snapshots.append(tokens)
            if len(snapshots) == 1:
                loop.call_soon_threadsafe(entered.set)
                assert released.wait(hang_guard(15))
            return plan(bundle, tokens)

        monkeypatch.setattr(runs_module, "plan_bounded_reuse", blocked)
        pending = asyncio.create_task(assembler.assemble_context())
        try:
            await asyncio.wait_for(entered.wait(), hang_guard(15))
            await StepDeliveryFlow(store).produce(NotificationInput(
                "child_idle", {**notification_payloads()["child_idle"], "display_only": True},
            ))
        finally:
            released.set()
            result = await asyncio.wait_for(pending, hang_guard(15))
        assert [len(snapshot) for snapshot in snapshots] == [1, 0]
        (receipt,) = bundles(result)
        assert receipt.metadata["zeta.notification_unresolved_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("count,transform", [
    (1, lambda line: line.replace("/1 hold ", "/1 stall ")),
    (1, lambda line: line.replace("/1 hold ", "/1 hold Z")),
    (2, lambda line: f"{line}\n{line}"),
    (2, lambda line: line),
])
async def test_invalid_tokens_force_rebuild(tmp_path, count, transform):
    with ConversationStore(tmp_path) as store:
        item_id = await deliver(store, "child_hold", "root:1")
        old = install_view(store, "hold", item_id, count=count, transform=transform)
        (receipt,) = bundles(await ContextAssembler(store, token_budget=12_000).assemble_context())
        assert store.latest_compaction_marker().id != old.id
        assert receipt.metadata["zeta.notification_unresolved_count"] == 1


@pytest.mark.asyncio
async def test_inbox_without_durable_done_stays_individual_across_fresh_evictions(tmp_path):
    from zeta.protocol.types import ToolCall, ToolResult, ToolUseContent

    with ConversationStore(tmp_path) as store:
        flow = StepDeliveryFlow(store)
        for message_id in ('unknown-inbox', 'done-inbox'):
            delivery = await flow.produce(NotificationInput(
                'inbox', {'project_id': 'project', 'message_ids': [message_id],
                          'description': 'inbox', 'status': 'new', 'text': 'inbox wake'},
                dedupe_key=message_id,
            ))
            assert (await flow.prepare_request('after_tools', [])).notification_ids == (delivery.entries[0].id,)
            await flow.acknowledge_active()
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(
            ToolCall('inbox-done', 'inbox', {'action': 'done', 'id': 'done-inbox'}),
        )]))
        store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(
            'inbox-done', 'done', structured_content={'message': {
                'id': 'done-inbox', 'to_project': 'project', 'done_at': '2026-12-11T00:00:00Z',
            }},
        )))
        assembler = ContextAssembler(store, token_budget=12_000)
        for index in range(3):
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f'new filler {index}')]))
            (receipt,) = bundles(await assembler.assemble_context(force=True, bypass_eviction_hysteresis=True))
            text = receipt.content[0].text
            assert text.count('[project inbox: settlement unknown]') == 1
            assert '[notification nonlane] project_inbox=1' in text


@pytest.mark.asyncio
async def test_raw_delivery_order_survives_warm_reopen(tmp_path):
    with ConversationStore(tmp_path) as store:
        flow = StepDeliveryFlow(store)
        ids = []
        for handle in ('root:z', 'root:a'):
            appended = await flow.produce(NotificationInput(
                'child_hold', {**notification_payloads()['child_hold'], 'child_instance_id': handle},
            ))
            ids.append(appended.entries[0].id)
        result = await flow.prepare_request('after_tools', [])
        assert result.notification_ids == tuple(ids)
        await flow.acknowledge_active()
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent('consumed')]))
        session_id = store.session_id
    with ConversationStore(tmp_path, session_id=session_id) as store:
        (receipt,) = bundles(await ContextAssembler(store, token_budget=12_000).assemble_context(force=True))
        assert receipt.content[0].text.index('child_instance_id=root:z') < receipt.content[0].text.index('child_instance_id=root:a')


@pytest.mark.asyncio
async def test_fresh_non_question_history_skips_question_recovery_while_bundle_fails_closed(tmp_path):
    from zeta.agent.background_owner import BackgroundAgentOwner

    with ConversationStore(tmp_path) as store:
        owner = BackgroundAgentOwner(store)
        flow = StepDeliveryFlow(store)
        task_exit = await flow.produce(NotificationInput(
            'task_exit',
            {
                'origin': 'notification',
                'kind': 'task_exited',
                'task_id': 'task',
                'headline': 'work',
                'exit_code': 0,
                'output_tail': '',
                'background_owner': 'run_background',
                'background_phase': 'natural_exit',
            },
            dedupe_key='task',
        ))
        assert (await flow.prepare_request('after_tools', [])).notification_ids == (task_exit.entries[0].id,)
        await flow.acknowledge_active()
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent('consumed')]))
        # An undelivered child_question is not in selected raw delivery sources.
        await flow.produce(NotificationInput(
            'child_question',
            {**notification_payloads()['child_question'], 'child_instance_id': 'root:u', 'question_id': 'q-undelivered'},
            dedupe_key='q-undelivered',
        ))
        assembler = ContextAssembler(store, token_budget=12_000)
        requested_full: list[bool] = []

        def lifecycle(full: bool):
            requested_full.append(full)
            return owner.pending_for_view(store, full)

        assembler.notification_lifecycle = lifecycle
        (receipt,) = bundles(await assembler.assemble_context(force=True))
        assert '[notification nonlane] task_exited=1' in receipt.content[0].text
        assert requested_full and not any(requested_full)

        # Once a represented notification bundle exists, assembly fails closed until recovery is ready.
        with pytest.raises(RuntimeError, match='notification recovery is not ready for context assembly'):
            await assembler.assemble_context()
        owner.notification_recovery_ready(store)
        (reused,) = bundles(await assembler.assemble_context())
        assert reused.content[0].text == receipt.content[0].text


@pytest.mark.asyncio
async def test_fresh_question_history_fails_closed_until_recovery_ready(tmp_path):
    from zeta.agent.background_owner import BackgroundAgentOwner

    with ConversationStore(tmp_path) as store:
        owner = BackgroundAgentOwner(store)
        owner.conversation_channel.register_delivery_flow(None, StepDeliveryFlow(store))
        try:
            await deliver(store, 'child_question', 'root:1', question_id='q-1')
            assembler = ContextAssembler(store, token_budget=12_000)
            assembler.notification_lifecycle = lambda full: owner.pending_for_view(store, full)
            with pytest.raises(RuntimeError, match='notification recovery is not ready for context assembly'):
                await assembler.assemble_context(force=True)
            owner.notification_recovery_ready(store)
            (receipt,) = bundles(await assembler.assemble_context(force=True))
            assert 'child_question=1' in receipt.content[0].text
        finally:
            await owner.conversation_channel.unregister_delivery_flow(None)
