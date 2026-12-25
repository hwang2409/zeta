from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from pathlib import Path

import pytest

from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail, hang_guard
from zeta.agent._delivery_notifications import _select_notification_delivery
from zeta.agent.pending_delivery import NotificationInput, StepDeliveryFlow
from zeta.core.checkpoints import ConversationEntry
from zeta.core.checkpoints.mutation import ConversationGenerationConflict
from zeta.core.context import ContextAssembler
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import StagedDelivery
from zeta.protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
)

CASES = (
    ("partial-overlap", None, None, 0),
    ("disjoint-and-overlap", None, None, 0),
    ("duplicate-ack", None, None, 0),
    ("coalesced-remainder", None, None, 0),
    ("stage-lock", "stage", "lock", 0),
    ("ack-lock", "ack", "lock", 0),
    ("stage-before-start", "stage", "before-start", 1),
    ("ack-before-start", "ack", "before-start", 1),
    ("stage-after-start", "stage", "after-start", 1),
    ("ack-after-start", "ack", "after-start", 1),
    ("stage-before-install", "stage", "before-install", 1),
    ("ack-before-install", "ack", "before-install", 1),
    ("generation-retry", "stage", "retry", 1),
    ("stage-publication-failure", "stage", "publication-failure", 0),
    ("ack-publication-failure", "ack", "publication-failure", 0),
    ("stage-install-failure", "stage", "install-failure", 1),
    ("ack-install-failure", "ack", "install-failure", 1),
)


def _receipt_ids(message: Message) -> tuple[str, ...]:
    return tuple(message.metadata["zeta.step_delivery"]["notification_ids"])


def _text(message: Message) -> str:
    return "\n".join(block.text for block in message.content if isinstance(block, TextContent))


async def _stage(
    store: ConversationStore,
    budget: int | None = None,
    *,
    only: tuple[str, ...] = (),
    reject_batch: tuple[str, ...] = (),
    occurrence_turn_id: str | None = None,
    retry_batch=None,
) -> StagedDelivery:
    def count(messages: Sequence[Message]) -> int:
        if reject_batch and any(_receipt_ids(msg) == reject_batch for msg in messages):
            return 100
        return sum(len(_receipt_ids(message)) for message in messages)

    def select(writer, pending, limit, counter, include_update_digest):
        relevant = [entry for entry in pending if not only or entry.id in only]
        return _select_notification_delivery(writer, relevant, limit, counter, include_update_digest)

    return await store.stage_delivery_request(
        budget, count, select, occurrence_turn_id=occurrence_turn_id, retry_batch=retry_batch,
    )


async def _publish(store: ConversationStore, name: str) -> ConversationEntry:
    result = await StepDeliveryFlow(store).produce(
        NotificationInput(
            "child_question",
            {
                **notification_payloads()["child_question"],
                "child_instance_id": f"child-{name}",
                "question_id": f"question-{name}",
                "question": f"exact question {name}",
            },
            dedupe_key=f"question-{name}",
        )
    )
    return result.entries[0]


async def _interrupt(
    store: ConversationStore,
    invoke: Callable[[], Awaitable[object]],
    seam: str,
    patch: pytest.MonkeyPatch,
) -> None:
    # test-contract: hooks stop the production write at a precise lifecycle seam.
    if seam == "publication-failure":
        def fail_publish(_writer, _data):
            raise OSError("publication-failure")

        # test-contract: seam fails the exact byte-publication operation
        patch.setattr(ConversationStore, "_write_bytes", fail_publish)
    elif seam == "install-failure":
        async def fail_install():
            raise OSError("install-failure")

        # test-contract: seam fails after durable publication
        patch.setattr(store, "_before_committed_install", fail_install)
    if seam.endswith("-failure"):
        with pytest.raises(OSError, match=seam):
            await invoke()
        return

    reached = asyncio.Event()
    release_async = asyncio.Event()
    release_worker = threading.Event()
    cancellation_seen = asyncio.Event()
    loop = asyncio.get_running_loop()
    attempts = 0

    def pause_worker():
        nonlocal attempts
        attempts += 1
        if seam == "retry" and attempts == 1:
            raise ConversationGenerationConflict(0, 1)
        loop.call_soon_threadsafe(reached.set)
        assert release_worker.wait(timeout=hang_guard())

    async def pause_install():
        reached.set()
        await await_or_fail(release_async.wait(), what="release resident install")

    async def call_public():
        if seam == "lock":
            reached.set()
        return await invoke()

    if seam == "before-install":
        # test-contract: seam gates the precise cancellation phase
        patch.setattr(store, "_before_committed_install", pause_install)
    elif seam == "before-start":
        # test-contract: seam gates the precise cancellation phase
        patch.setattr(store, "_before_committed_mutation", pause_worker)
    elif seam != "lock":
        # test-contract: seam gates the precise cancellation phase
        patch.setattr(store, "_after_committed_mutation_started", pause_worker)
    # test-contract: seam gates the precise cancellation phase
    patch.setattr(store, "_submitted_mutation_cancelled", lambda _: cancellation_seen.set())

    if seam == "lock":
        await store._async_write_lock.acquire()
    task = asyncio.create_task(call_public())
    try:
        await await_or_fail(reached.wait(), what=f"reach {seam}")
        task.cancel()
        if seam != "lock":
            await await_or_fail(cancellation_seen.wait(), what="observe submitted cancellation")
            assert not task.done()  # Submitted stage/ack must finalize, even before write-start.
        release_worker.set()
        release_async.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="finish interrupted delivery")
        if seam == "retry":
            assert attempts == 2
    finally:
        release_worker.set()
        release_async.set()
        if seam == "lock":
            store._async_write_lock.release()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="drain delivery task")


def _batches(store: ConversationStore) -> list[tuple[tuple[str, ...], dict]]:
    return [
        (batch.notification_ids, batch.message.to_dict())
        for batch in store.delivery_fold.staged_notification_batches.newest_first
    ]


@pytest.mark.platform
@pytest.mark.parametrize(("case", "operation", "seam", "writes"), CASES, ids=[row[0] for row in CASES])
@pytest.mark.asyncio
async def test_staged_notification_batch_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    case: str, operation: str | None, seam: str | None, writes: int,
) -> None:
    open_store = partial(ConversationStore, tmp_path, session_id="staged")
    store = await asyncio.to_thread(open_store)
    notifications: dict[str, ConversationEntry] = {}

    async def restart(*active: str, installed: bool = True, durable_head: int | None = None):
        nonlocal store
        before = (store.active_branch_head_sequence(), _batches(store), store.agent_notifications())
        await asyncio.to_thread(store.close)
        store = await asyncio.to_thread(open_store)
        if installed:
            assert (store.active_branch_head_sequence(), _batches(store), store.agent_notifications()) == before
        if durable_head is not None:
            assert store.active_branch_head_sequence() == durable_head
        assert [entry.id for entry in store.agent_notifications()] == list(active)
        assert {item for ids, _ in _batches(store) for item in ids} == set(active)
        history = await asyncio.to_thread(store.agent_notifications, pending_only=False)
        assert {entry.id: entry for entry in history} == notifications

    async def publish(name: str) -> str:
        entry = await _publish(store, name)
        notifications[entry.id] = entry
        return entry.id

    async def recover(expected: tuple[str, ...]) -> None:
        before = store.active_branch_head_sequence()
        recovered = await _stage(store)
        assert recovered.notification_ids == expected
        assert store.active_branch_head_sequence() == before, "recovery must not append a third receipt"
        message = recovered.notification_message
        if not expected:
            assert message is None
            return
        assert message is not None
        assert _receipt_ids(message) == expected
        text = _text(message)
        assert {
            item for item, entry in notifications.items() if entry.data["question"] in text
        } == set(expected)

    try:
        a, b = await publish("A"), await publish("B")
        first = await _stage(store)
        assert first.notification_ids == (a, b)
        await restart(a, b)

        if seam is not None:
            head = store.active_branch_head_sequence()
            invoke = (
                partial(_stage, store, 1)
                if operation == "stage" else partial(store.acknowledge_staged_delivery, None, (a,))
            )
            with monkeypatch.context() as patch:
                await _interrupt(store, invoke, seam, patch)
            if seam == "install-failure":
                assert store.active_branch_head_sequence() == head
                assert [ids for ids, _ in _batches(store)] == [(a, b)]
            already_acked = operation == "ack" and writes == 1
            await restart(
                *((b,) if already_acked else (a, b)),
                installed=seam != "install-failure", durable_head=head + writes,
            )
            # A retry completes an uncommitted write or reuses the durable result.
            if operation == "stage":
                head = store.active_branch_head_sequence()
                assert (await _stage(store, 1)).notification_ids == (a,)
                assert store.active_branch_head_sequence() == head + (1 - writes)
                await restart(a, b)
            head = store.active_branch_head_sequence()
            await store.acknowledge_staged_delivery(None, (a,))
            assert store.active_branch_head_sequence() == head + (not already_acked)
            await restart(b)
        elif case in {"disjoint-and-overlap", "coalesced-remainder"}:
            c = await publish("C")
            crossed = await _stage(store, only=(b, c), reject_batch=(b,), budget=2)
            assert crossed.notification_ids == (b, c)
            if case == "coalesced-remainder":
                # Both overlap sources become [B]; the newer source wins.
                await restart(a, b, c)
                await store.acknowledge_staged_delivery(None, (a, c))
                await restart(b)
                assert [ids for ids, _ in _batches(store)] == [(b,)]
                await recover((b,))
                await store.acknowledge_staged_delivery(None, (b,))
                await restart()
                await recover(())
                return
            d = await publish("D")
            disjoint = await _stage(store, only=(d,))
            assert disjoint.notification_ids == (d,)
            await restart(a, b, c, d)
            await store.acknowledge_staged_delivery(None, (b,))
            await restart(a, c, d)
            for ids, active in [
                ((d,), (a, c)),
                ((c,), (a,)),
                ((a,), ()),
            ]:
                await recover(ids)
                await store.acknowledge_staged_delivery(None, ids)
                await restart(*active)
        else:
            newer = await _stage(store, budget=1)
            assert newer.notification_ids == (a,)
            await restart(a, b)
            head = store.active_branch_head_sequence()
            ids = (a, a) if case == "duplicate-ack" else newer.notification_ids
            delivered = await store.acknowledge_staged_delivery(None, ids)
            assert tuple(entry.id for entry in delivered.notifications) == (a,)
            assert store.active_branch_head_sequence() == head + 1
            await restart(b)
            if case == "duplicate-ack":
                repeated = await store.acknowledge_staged_delivery(None, ids)
                assert not repeated.notifications
                await restart(b, durable_head=head + 1)

        if b in store.delivery_fold.active_notifications:
            await recover((b,))
            await restart(b)
            await store.acknowledge_staged_delivery(None, (b,))
            await restart()
        await recover(())
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_wake_notification_keeps_exact_failed_origin_after_reopen(tmp_path, retry):
    from zeta.mesh_status.occurrence import TurnBinding

    open_store = partial(ConversationStore, tmp_path, session_id="staged")
    turn_id = "a" * 32
    store = await asyncio.to_thread(open_store)
    try:
        notice = await _publish(store, "private-answer")
        await store.begin_wake_occurrence(TurnBinding(turn_id, None))
        assert (await _stage(store, occurrence_turn_id=turn_id)).notification_ids == (notice.id,)
        await store.update_wake_notifications([notice.id], "runnable", expected={"reserved"})
        await store.append_turn_end_async(turn_id, "error", notification_retry=retry)
    finally:
        await asyncio.to_thread(store.close)

    store = await asyncio.to_thread(open_store)
    try:
        assert store.wake_terminal()["turn_id"] == turn_id
        if not retry:
            assert not store.delivery_fold.wake_notifications
            assert not (await _stage(store)).notification_ids
            return
        assert store.delivery_fold.wake_notifications[notice.id] == {
            "origin_turn_id": turn_id, "notification_id": notice.id, "retry_state": "waiting",
        }
        await store.update_wake_notifications([notice.id], "runnable", expected={"waiting"})
        assert len((await store.acknowledge_staged_delivery(None, (notice.id,))).notifications) == 1
        assert not store.delivery_fold.wake_notifications
        assert not (await store.acknowledge_staged_delivery(None, (notice.id,))).notifications
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_unadmitted_notification_does_not_become_a_retry(tmp_path):
    from zeta.mesh_status.occurrence import TurnBinding

    store = await asyncio.to_thread(ConversationStore, tmp_path, session_id="staged")
    try:
        turn_id = "b" * 32
        notice = await _publish(store, "unadmitted")
        await store.begin_wake_occurrence(TurnBinding(turn_id, None))
        assert (await _stage(store, occurrence_turn_id=turn_id)).notification_ids == (notice.id,)
        await store.append_turn_end_async(turn_id, "error", notification_retry=True)
        assert not store.delivery_fold.wake_notifications, "a reserved claim did not pass authority and cannot retry"
        fresh = "c" * 32
        await store.begin_wake_occurrence(TurnBinding(fresh, None))
        assert (await _stage(store, occurrence_turn_id=fresh)).notification_ids == (notice.id,)
        assert store.delivery_fold.wake_notifications.get(notice.id, {}).get("origin_turn_id") == fresh
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["completed", "user_stop", "error", "disconnect"])
async def test_restart_completes_exact_turn_end_prefix(tmp_path, reason):
    from zeta.mesh_status.occurrence import STATES, TurnBinding

    open_store = partial(ConversationStore, tmp_path, session_id="staged")
    turn_id = "a" * 32
    store = await asyncio.to_thread(open_store)
    try:
        await store.begin_wake_occurrence(TurnBinding(turn_id, "web", True))
        # Keep the exact on-disk prefix of the composite terminal append.
        await asyncio.to_thread(store._append_row, "turn_end", {"turn_id": turn_id, "reason": reason})
    finally:
        await asyncio.to_thread(store.close)

    store = await asyncio.to_thread(open_store)
    try:
        await store.recover_wake_occurrences()
        await store.recover_wake_occurrences()
        assert store.wake_terminal() == {
            "op": "terminal", "turn_id": turn_id, "state": STATES[reason],
            "request_source": "web", "notify_on_complete": True,
        }
        assert store.last_turn_end().data == {"turn_id": turn_id, "reason": reason}
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("newer", [False, True])
async def test_retry_dispatch_reopens_original_claim_not_newer_notification(tmp_path, newer):
    from zeta.authority.wire import AuthorityRefusal
    from zeta.mesh_status.occurrence import TurnBinding

    open_store = partial(ConversationStore, tmp_path, session_id="staged")
    origin, second, third = "a" * 32, "b" * 32, "c" * 32
    store = await asyncio.to_thread(open_store)
    try:
        notice = await _publish(store, "original")
        await store.begin_wake_occurrence(TurnBinding(origin, None))
        assert (await _stage(store, occurrence_turn_id=origin)).notification_ids == (notice.id,)
        await store.update_wake_notifications([notice.id], "runnable", expected={"reserved"}, origin=origin)
        await store.append_turn_end_async(origin, "error", notification_retry=True)
        unrelated = await _publish(store, "unrelated")
    finally:
        await asyncio.to_thread(store.close)

    store = await asyncio.to_thread(open_store)
    try:
        await store.recover_wake_occurrences()
        waiting = store.delivery_fold.wake_retry_batch()
        assert (waiting.origin, waiting.ids, waiting.state) == (origin, (notice.id,), "waiting")
        with pytest.raises(AuthorityRefusal, match="wake_source_unavailable"):
            await store.update_wake_notifications([notice.id], "runnable", expected={"waiting"}, origin=second)
        await store.begin_wake_occurrence(TurnBinding(second, None))
        claim = await _stage(store, occurrence_turn_id=second, retry_batch=waiting)
        assert claim.notification_ids == (notice.id,)
        await store.update_wake_notifications(claim.notification_ids, "runnable", expected={"waiting"}, origin=origin)
        with pytest.raises(AuthorityRefusal, match="wake_source_unavailable"):
            await store.update_wake_notifications(claim.notification_ids, "runnable", expected={"waiting"}, origin=origin)
        if newer:
            await store.begin_wake_occurrence(TurnBinding(third, "local"))
            assert store.delivery_fold.wake_notifications[notice.id]["origin_turn_id"] == origin
            await store.append_turn_end_async(third, "error", retry_batch=waiting)
            assert not store.delivery_fold.wake_notifications
        else:
            await store.append_turn_end_async(second, "error", notification_retry=True, retry_batch=waiting)
            assert store.delivery_fold.wake_retry_batch() == waiting
    finally:
        await asyncio.to_thread(store.close)

    store = await asyncio.to_thread(open_store)
    try:
        await store.recover_wake_occurrences()
        if not newer:
            waiting = store.delivery_fold.wake_retry_batch()
            assert (waiting.origin, waiting.ids, waiting.state) == (origin, (notice.id,), "waiting")
            await store.begin_wake_occurrence(TurnBinding(third, None))
            claim = await _stage(store, occurrence_turn_id=third, retry_batch=waiting)
            assert claim.notification_ids == (notice.id,)
            await store.update_wake_notifications([notice.id], "runnable", expected={"waiting"}, origin=origin)
            await store.append_turn_end_async(third, "error", retry_batch=waiting)
        assert store.delivery_fold.wake_retry_batch() is None
        assert (await _stage(store)).notification_ids == (unrelated.id,)
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize(("state", "reason"), [("completed", "completed"), ("cancelled", "user_stop"), ("failed", None)])
async def test_restart_reconciles_only_unambiguous_terminal_first_prefix(tmp_path, state, reason):
    from zeta.authority.wire import AuthorityRefusal
    from zeta.mesh_status.occurrence import TurnBinding

    turn_id = "a" * 32
    open_store = partial(ConversationStore, tmp_path, session_id="staged")
    store = await asyncio.to_thread(open_store)
    try:
        await store.begin_wake_occurrence(TurnBinding(turn_id, "web", True))
        terminal = {"op": "terminal", "turn_id": turn_id, "state": state}
        await asyncio.to_thread(store.append_many, [("wake_occurrence", terminal)])
    finally:
        await asyncio.to_thread(store.close)
    store = await asyncio.to_thread(open_store)
    try:
        if reason is None:
            with pytest.raises(AuthorityRefusal, match="^wake_source_unavailable$"):
                await store.recover_wake_occurrences()
            assert store.last_turn_end() is None
        else:
            await store.recover_wake_occurrences()
            await store.recover_wake_occurrences()
            assert store.last_turn_end().data == {"turn_id": turn_id, "reason": reason}
            assert store.wake_terminal() == terminal | {"request_source": "web", "notify_on_complete": True}
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.asyncio
async def test_wake_retry_state_rows_never_reach_model_context(tmp_path):
    from zeta.mesh_status.occurrence import TurnBinding

    open_store = partial(ConversationStore, tmp_path, session_id="staged")
    turn_id = "a" * 32
    store = await asyncio.to_thread(open_store)
    try:
        store.append_message(Message(MessageRole.USER, [TextContent("before")],
                                     metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value}))
        notice = await _publish(store, "context")
        await store.begin_wake_occurrence(TurnBinding(turn_id, None))
        assert (await _stage(store, occurrence_turn_id=turn_id)).notification_ids == (notice.id,)
        await store.update_wake_notifications([notice.id], "runnable", expected={"reserved"})
        assert len((await store.acknowledge_staged_delivery(None, (notice.id,))).notifications) == 1
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("after")]))
    finally:
        await asyncio.to_thread(store.close)

    store = await asyncio.to_thread(open_store)
    try:
        rows = [Message.from_dict(entry.data["message"])
                for entry in map(store.entry, store.branch_refs()) if entry.type == "message"]
        (state_row,) = [m for m in rows if m.metadata.get("zeta.step_delivery") == {"wake_retry": [
            {"origin_turn_id": turn_id, "notification_id": notice.id, "retry_state": "runnable"},
        ]}]
        (delivery,) = [m for m in rows if "notification_ids" in m.metadata.get("zeta.step_delivery", {})]
        # The skip rule is "step-delivery identity is only wake_retry"; a delivery that also carries it stays.
        assert _receipt_ids(delivery) == (notice.id,) and "wake_retry" in delivery.metadata["zeta.step_delivery"]
        context = await ContextAssembler(store, token_budget=12_000).assemble_context()
        assert state_row not in context.messages, "a retry-state-only row is bookkeeping, not model input"
        assert context.messages == [m for m in rows if m is not state_row], (
            "every other message, including the delivery that also carries wake_retry, stays unchanged and in order"
        )
        assert [_text(m) for m in context.messages] == ["before", _text(delivery), "after"]
    finally:
        await asyncio.to_thread(store.close)
