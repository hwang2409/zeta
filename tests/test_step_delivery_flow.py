from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from zeta.agent.conversation_channel import ConversationChannel
from zeta.agent.finish_gate import CausalEpisodeRegistry
from zeta.agent.pending_delivery import (
    NotificationInput,
    ProducerResult,
    PromptInput,
    StepDeliveryFlow,
)
from zeta.protocol.types import MessageOrigin


class _PendingPromptQueue:
    def explicit_finish_report_snapshot(self) -> None:
        return None


class _Store:
    def __init__(self) -> None:
        self.calls: list[tuple[object, int]] = []
        self.installed = False
        self.pending_prompt_queue = _PendingPromptQueue()
        self._delivery_fold = SimpleNamespace(active_notifications={})

    def _warm_step_delivery_writer(self) -> None:
        return None

    def _commit_delivery_input(self, item: object) -> ProducerResult:
        self.calls.append((item, threading.get_ident()))
        return ProducerResult((), True, 1)

    async def warm_step_delivery_writer(self) -> None:
        await asyncio.to_thread(self._warm_step_delivery_writer)
        self.installed = True

    async def commit_delivery_input(
        self, item: object, **_kwargs: object
    ) -> ProducerResult:
        result = await asyncio.to_thread(self._commit_delivery_input, item)
        self.installed = True
        return result


@pytest.mark.asyncio
async def test_step_delivery_produce_validates_and_commits_before_edge() -> None:
    store = _Store()
    edges: list[str] = []
    flow = StepDeliveryFlow(store, wake_sink=lambda source: edges.append(source))

    result = await flow.produce(
        PromptInput("keep going", MessageOrigin.AGENT_SEND, None)
    )

    assert result.changed
    assert store.calls[0][1] != threading.get_ident()
    assert store.installed
    assert edges == ["prompt"]
    with pytest.raises(ValueError):
        await flow.produce(NotificationInput("task_exit", {}, dedupe_key=None))


@pytest.mark.asyncio
async def test_delivery_registry_routes_same_and_cross_loop() -> None:
    channel = ConversationChannel(
        SimpleNamespace(causal_episodes=CausalEpisodeRegistry()), SimpleNamespace()
    )
    local = StepDeliveryFlow(_Store())
    channel.register_delivery_flow("local", local)
    item = PromptInput("local", MessageOrigin.AGENT_SEND, None)
    assert (await channel.produce_to("local", item)).changed

    ready = threading.Event()
    stop = threading.Event()
    holder: dict[str, object] = {}

    def run_loop() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def serve() -> None:
            remote = StepDeliveryFlow(_Store())
            holder.update(loop=loop, flow=remote)
            ready.set()
            await asyncio.to_thread(stop.wait)

        loop.run_until_complete(serve())
        loop.close()

    thread = threading.Thread(target=run_loop)
    thread.start()
    assert ready.wait(2)
    channel.register_delivery_flow("remote", holder["flow"], loop=holder["loop"])
    try:
        assert (await channel.produce_to("remote", item)).changed
        await channel.unregister_delivery_flow("remote")
    finally:
        stop.set()
        thread.join(2)
    with pytest.raises(LookupError):
        await channel.produce_to("remote", item)


@pytest.mark.asyncio
async def test_digest_staging_priority_budget_and_resume(tmp_path) -> None:
    from tests.support.notification_fixtures import notification_payloads
    from zeta.agent._delivery_notifications import _select_notification_delivery
    from zeta.core.store import ConversationStore

    payloads = notification_payloads()
    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        ordinary_data = {**payloads["child_idle"], "display_only": True, "text": "old shape"}
        ordinary = store._append_row("notification", ordinary_data)
        flow = StepDeliveryFlow(store)
        priority = []
        for kind in ("child_idle", "child_question", "child_hold", "child_stall"):
            data = {**payloads[kind], "text": f"urgent {kind}"}
            result = await flow.produce(NotificationInput(kind, data, dedupe_key=data.get("question_id")))
            priority.extend(result.entries)
        assert flow.has_pending_edge

        first = await store.stage_delivery_request(
            1, lambda messages: 1 + ("Ordinary child updates" in messages[0].content[0].text),
            _select_notification_delivery, include_update_digest=True,
        )
        assert first.notification_ids == tuple(entry.id for entry in priority)
        assert not first.more_notifications
        assert store.delivery_fold.last_digest_at is None
        assert ordinary.id in store.delivery_fold.active_notifications

        prepared = await flow.prepare_request("after_tools", [], include_update_digest=True)
        text = prepared.messages[-1].content[0].text
        assert prepared.notification_ids == (*first.notification_ids, ordinary.id)
        assert text.index("urgent child_stall") < text.index("Ordinary child updates") < text.index("old shape")
        later = store._append_row("notification", {**ordinary_data, "text": "after staging"})
        retried = await flow.prepare_request("retry", [])
        assert retried == prepared
        assert set(store.delivery_fold.active_notifications) == {*prepared.notification_ids, later.id}

    with ConversationStore(tmp_path, session_id=session_id) as store:
        flow = StepDeliveryFlow(store)
        retried = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert retried == prepared
        urgent = await flow.produce(NotificationInput(
            "child_idle", {**payloads["child_idle"], "text": "priority arrived during request"},
        ))
        assert flow.has_pending_edge
        await flow.acknowledge_active()
        following = await flow.prepare_request("after_tools", [])
        assert following.notification_ids == (urgent.entries[0].id,)
        assert "Ordinary child updates" not in following.messages[-1].content[0].text
        await flow.acknowledge_active()
        assert not flow.has_pending_edge
        assert set(store.delivery_fold.active_notifications) == {later.id}

    with ConversationStore(tmp_path, session_id=session_id) as store:
        flow = StepDeliveryFlow(store)
        assert store.delivery_fold.last_digest_at is not None
        assert not (await flow.prepare_request("after_tools", [], include_update_digest=True)).notification_ids
        assert set(store.delivery_fold.active_notifications) == {later.id}


@pytest.mark.asyncio
async def test_staged_digest_survives_intervening_priority_across_reopen(tmp_path) -> None:
    from tests.support.notification_fixtures import notification_payloads
    from zeta.core.store import ConversationStore

    idle = notification_payloads()["child_idle"]
    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        ordinary = store._append_row("notification", {**idle, "display_only": True})
        flow = StepDeliveryFlow(store)
        staged = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert staged.notification_ids == (ordinary.id,)
        digest_text = staged.messages[-1].content[0].text
        assert "Ordinary child updates" in digest_text
        assert idle["text"] in digest_text
        # Close before provider-start acknowledgement.

    with ConversationStore(tmp_path, session_id=session_id) as store:
        flow = StepDeliveryFlow(store)
        priority = await flow.produce(NotificationInput("child_idle", {**idle, "text": "urgent"}))
        intervening = await flow.prepare_request("after_tools", [])
        assert intervening.notification_ids == (priority.entries[0].id,)
        assert "urgent" in intervening.messages[-1].content[0].text
        assert "Ordinary child updates" not in intervening.messages[-1].content[0].text
        await flow.acknowledge_active()
        assert not flow.has_pending_edge

    with ConversationStore(tmp_path, session_id=session_id) as store:
        assert set(store.delivery_fold.active_notifications) == {ordinary.id}
        assert store.delivery_fold.last_digest_at is not None
        flow = StepDeliveryFlow(store)
        before_resume = store.active_branch_head_sequence()
        resumed = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert resumed.notification_ids == staged.notification_ids
        assert store.active_branch_head_sequence() == before_resume
        assert resumed.messages[-1].content[0].text == digest_text
        assert resumed.messages[-1] == staged.messages[-1]
        await flow.acknowledge_active()
        assert not store.delivery_fold.active_notifications


@pytest.mark.asyncio
async def test_duplicate_cleanup_receipt_survives_reopen_without_digest(tmp_path) -> None:
    from tests.support.notification_fixtures import notification_payloads
    from zeta.core.store import ConversationStore

    idle = notification_payloads()["child_idle"]
    ordinary = {**idle, "display_only": True}
    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        store._append_row("notification", ordinary)
        flow = StepDeliveryFlow(store)
        await flow.prepare_request("after_tools", [], include_update_digest=True)
        await flow.acknowledge_active()
        cadence = store.delivery_fold.last_digest_at
        duplicate = store._append_row("notification", ordinary)
        priority = await flow.produce(NotificationInput("child_idle", {**idle, "text": "urgent"}))
        staged = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert staged.notification_ids == (priority.entries[0].id, duplicate.id)
        assert "Ordinary child updates" not in staged.messages[-1].content[0].text

    with ConversationStore(tmp_path, session_id=session_id) as store:
        # Another meaningful update must not replace the original cleanup receipt.
        newer = store._append_row("notification", {**ordinary, "text": "changed after staging"})
        flow = StepDeliveryFlow(store)
        before_resume = store.active_branch_head_sequence()
        resumed = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert resumed.notification_ids == staged.notification_ids
        assert store.active_branch_head_sequence() == before_resume
        assert resumed.messages[-1].metadata["zeta.step_delivery"]["notification_ids"] == list(staged.notification_ids)
        assert resumed.messages[-1] == staged.messages[-1]
        await flow.acknowledge_active()
        assert set(store.delivery_fold.active_notifications) == {newer.id}
        assert store.delivery_fold.last_digest_at == cadence


@pytest.mark.asyncio
async def test_combined_digest_recovers_only_ordinary_after_priority_ack(tmp_path, monkeypatch) -> None:
    from datetime import UTC, datetime, timedelta

    from tests.support.notification_fixtures import notification_payloads
    from zeta.agent import _delivery_notifications
    from zeta.core.store import ConversationStore

    prepared_at = datetime(2026, 12, 11, 12, tzinfo=UTC)
    # test-contract: durability fix the clock to prove recovery inside the original cadence window.
    monkeypatch.setattr(_delivery_notifications, "_update_digest_now", lambda: prepared_at)
    idle = notification_payloads()["child_idle"]
    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        flow = StepDeliveryFlow(store)
        priority = (await flow.produce(NotificationInput(
            "child_idle", {**idle, "text": "urgent boundary payload"},
        ))).entries[0]
        ordinary = (await flow.produce(NotificationInput(
            "child_idle", {**idle, "display_only": True, "text": "ordinary boundary payload"},
        ))).entries[0]
        staged = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert staged.notification_ids == (priority.id, ordinary.id)
        assert "ordinary boundary payload" in staged.messages[-1].content[0].text
        assert "urgent boundary payload" in staged.messages[-1].content[0].text

    with ConversationStore(tmp_path, session_id=session_id) as store:
        flow = StepDeliveryFlow(store)
        priority_only = await flow.prepare_request("idle_start", [])
        assert priority_only.notification_ids == (priority.id,)
        notice = priority_only.messages[-1]
        assert notice.metadata["zeta.step_delivery"]["notification_ids"] == [priority.id]
        assert "urgent boundary payload" in notice.content[0].text
        assert "ordinary boundary payload" not in notice.content[0].text
        await flow.acknowledge_active()

    # test-contract: durability fix the clock to prove recovery inside the original cadence window.
    monkeypatch.setattr(_delivery_notifications, "_update_digest_now", lambda: prepared_at + timedelta(minutes=1))
    with ConversationStore(tmp_path, session_id=session_id) as store:
        assert set(store.delivery_fold.active_notifications) == {ordinary.id}
        before = store.active_branch_head_sequence()
        flow = StepDeliveryFlow(store)
        resumed = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert resumed.notification_ids == (ordinary.id,)
        assert store.active_branch_head_sequence() == before
        notice = resumed.messages[-1]
        assert notice.metadata["zeta.step_delivery"]["notification_ids"] == [ordinary.id]
        assert notice.metadata["notifications"] == []
        text = notice.content[0].text
        assert priority.id not in text
        assert "urgent boundary payload" not in text
        assert "Ordinary child updates (prepared 2026-12-11T12:00:00.000Z):" in text
        assert "ordinary boundary payload" in text
        await flow.acknowledge_active()

    with ConversationStore(tmp_path, session_id=session_id) as store:
        assert not store.delivery_fold.active_notifications
        assert store.delivery_fold.last_digest_at == prepared_at
        assert store.delivery_fold.last_digested_update_by_child[idle["child_instance_id"]] == "ordinary boundary payload"
        assert not (await StepDeliveryFlow(store).prepare_request(
            "after_tools", [], include_update_digest=True,
        )).messages


@pytest.mark.asyncio
async def test_partial_ordinary_digest_renders_newest_unacknowledged_owned_update(tmp_path, monkeypatch) -> None:
    from datetime import UTC, datetime

    from tests.support.notification_fixtures import notification_payloads
    from zeta.agent import _delivery_notifications, pending_delivery
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import TextContent

    # test-contract: durability fix the clock to prove recovery inside the original cadence window.
    monkeypatch.setattr(_delivery_notifications, "_update_digest_now", lambda: datetime(2026, 12, 11, 12, tzinfo=UTC))
    idle = notification_payloads()["child_idle"]
    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        flow = StepDeliveryFlow(store)
        updates = []
        for text in ("older owned update", "newest surviving update", "consumed newest update"):
            result = await flow.produce(NotificationInput(
                "child_idle", {**idle, "display_only": True, "text": text},
            ))
            updates.extend(result.entries)
        older, surviving, consumed = updates
        original = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert original.notification_ids == (older.id, surviving.id, consumed.id)
        assert "consumed newest update" in original.messages[-1].content[0].text

    with ConversationStore(tmp_path, session_id=session_id) as store:
        # Seed an overlapping receipt via the stage seam. Only the selector for
        # this fixture request is substituted; staging and provider-start ack are real.
        def select_overlap(*_args):
            from dataclasses import replace

            source = original.messages[-1]
            ids = [consumed.id]
            receipt = {
                "version": 1,
                "batch_id": _delivery_notifications.notification_batch_id([], ids),
                "notification_ids": ids,
            }
            return [consumed], replace(
                source,
                content=[TextContent(source.content[0].text.split("\nOrdinary child updates", 1)[0])],
                metadata={**source.metadata, "zeta.step_delivery": receipt},
            ), False

        with monkeypatch.context() as patch:
            # test-contract: seam seed only the overlapping subset; real stage and ack remain in use.
            patch.setattr(pending_delivery, "_select_notification_delivery", select_overlap)
            flow = StepDeliveryFlow(store)
            overlap = await flow.prepare_request("after_tools", [], include_update_digest=True)
        assert overlap.notification_ids == (consumed.id,)
        await flow.acknowledge_active()

    with ConversationStore(tmp_path, session_id=session_id) as store:
        assert set(store.delivery_fold.active_notifications) == {older.id, surviving.id}
        before = store.active_branch_head_sequence()
        flow = StepDeliveryFlow(store)
        resumed = await flow.prepare_request("after_tools", [], include_update_digest=True)
        text = "\n".join(block.text for message in resumed.messages for block in message.content)
        assert "newest surviving update" in text
        assert "consumed newest update" not in text
        assert "older owned update" not in text
        assert resumed.notification_ids == (older.id, surviving.id)
        assert resumed.messages[-1].metadata["zeta.step_delivery"]["notification_ids"] == [older.id, surviving.id]
        assert store.active_branch_head_sequence() == before
        await flow.acknowledge_active()
        assert not store.delivery_fold.active_notifications


@pytest.mark.asyncio
@pytest.mark.platform
async def test_budgeted_retry_keeps_exact_notification_selection(tmp_path) -> None:
    from tests.support.notification_fixtures import notification_payloads
    from zeta.core.store import ConversationStore

    async def admit(messages, schemas):
        return SimpleNamespace(messages=messages, tool_schemas=schemas)

    assembler = SimpleNamespace(
        estimator_token_budget=100,
        delivery_notification_budget=10,
        estimate_messages=len,
        estimate_tool_schemas=len,
        admit_request=admit,
    )
    payload = notification_payloads()["child_idle"]
    with ConversationStore(tmp_path) as store:
        flow = StepDeliveryFlow(store, context_assembler=assembler)
        prepared = await flow.prepare_request("after_tools", [])
        assert prepared.notification_ids == ()
        later = await flow.produce(NotificationInput("child_idle", payload))

        retry = await flow.prepare_request("retry", [])
        assert retry.notification_ids == (), "retry must not add an unclaimed notification to an empty batch"
        assert retry.messages == prepared.messages
        await flow.acknowledge_active()
        following = await flow.prepare_request("after_tools", [])
        assert following.notification_ids == (later.entries[0].id,)


async def _claim_mid_produce(
    store: object, flow: StepDeliveryFlow, item: object, monkeypatch, arm: str,
) -> tuple[object, ProducerResult]:
    """Order the writer commit, the claim's staging, and the producer's arm."""
    from tests.support.owned import await_or_fail

    committed = asyncio.Event()
    staged = asyncio.Event()
    commit = store.commit_delivery_input
    stage = store.stage_delivery_request

    async def commit_then_hold(item: object, **kwargs: object) -> ProducerResult:
        result = await commit(item, **kwargs)
        committed.set()
        if arm == "after_stage":
            await await_or_fail(staged.wait(), what="claim staging")
        return result

    async def stage_after_commit(*args: object, **kwargs: object) -> object:
        await await_or_fail(committed.wait(), what="input commit")
        if arm == "before_stage":
            await await_or_fail(producer, what="producer arm")
        try:
            return await stage(*args, **kwargs)
        finally:
            staged.set()

    # test-contract: seam orders the writer commit, the claim's staging, and the producer's arm
    monkeypatch.setattr(store, "commit_delivery_input", commit_then_hold)
    monkeypatch.setattr(store, "stage_delivery_request", stage_after_commit)
    await flow.initialize()
    producer = asyncio.create_task(flow.produce(item))
    claim = await await_or_fail(flow.claim_request("after_tools"), what="claim")
    return claim, await await_or_fail(producer, what="producer")


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["after_stage", "before_stage"])
async def test_claim_that_stages_a_prompt_mid_produce_leaves_no_stale_edge(
    tmp_path, monkeypatch, arm: str
) -> None:
    """ZETA-588: the prompt's edge arms after its commit; a claim staged it in between."""
    from zeta.core.store import ConversationStore

    store = ConversationStore(tmp_path)
    flow = StepDeliveryFlow(store)
    try:
        claim, produced = await _claim_mid_produce(
            store, flow, PromptInput("follow up", MessageOrigin.AGENT_SEND, None), monkeypatch, arm,
        )
        assert claim.staged.prompt_id == produced.entries[0].id
        assert not flow.has_pending_edge, "stale prompt edge for a prompt the claim staged"
    finally:
        flow.release_active()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["prompt", "notification"])
async def test_input_a_claim_staged_mid_produce_still_wakes_its_consumer(
    tmp_path, monkeypatch, source: str
) -> None:
    """ZETA-588: the claim that staged the input can end unsent; the consumer must still wake."""
    from tests.support.notification_fixtures import notification_payloads
    from zeta.core.store import ConversationStore

    store = ConversationStore(tmp_path)
    wakes: list[str] = []
    flow = StepDeliveryFlow(store, wake_sink=wakes.append)
    item = (
        PromptInput("follow up", MessageOrigin.AGENT_SEND, None) if source == "prompt"
        else NotificationInput("child_idle", notification_payloads()["child_idle"])
    )
    try:
        claim, produced = await _claim_mid_produce(store, flow, item, monkeypatch, "after_stage")
        staged_ids = (claim.staged.prompt_id,) if source == "prompt" else claim.staged.notification_ids
        assert staged_ids == (produced.entries[0].id,)
        assert wakes == [source], "committed input woke nothing"
        # the turn ends before the request is sent: the input is pending again
        flow.release_active()
        assert flow.has_pending_edge
    finally:
        flow.release_active()
        store.close()
