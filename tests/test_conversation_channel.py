from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import bind_notice_owner, seed_child_question
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.conversation_channel import recover_completion_mirrors
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog


async def _publish_completion(
    owner: BackgroundAgentOwner,
    child_instance_id: str,
    status: str = "completed",
) -> None:
    bind_notice_owner(owner, owner.notification_store, child_instance_id)
    await owner.conversation_channel.publish_completion(
        child_instance_id=child_instance_id,
        marker_key="child-call",
        child_session_path=f"/sessions/{child_instance_id}",
        description="nested work",
        status=status,
        text="nested work complete",
        stats=None,
        killed_task_ids=None,
        killed_task_count=None,
        killed_task_ids_truncated=False,
    )


@pytest.mark.asyncio
async def test_grandchild_completion_is_display_only_for_root_while_parent_lives(
    tmp_path: Path,
) -> None:
    with (
        ConversationStore(tmp_path, session_id="root") as root_store,
        ConversationStore(root_store.session_dir / "agents", session_id="1") as parent_store,
    ):
        owner = BackgroundAgentOwner(root_store)
        parent_id = "root:1"
        grandchild_id = "root:1:1"
        watcher = asyncio.current_task()
        assert watcher is not None
        owner.register(parent_id, lambda: None, watcher, parent_store=root_store)
        owner.register(
            grandchild_id,
            lambda: None,
            watcher,
            parent_store=parent_store,
            parent_instance_id=parent_id,
        )
        owner.conversation_channel.register_loop(parent_id)
        parent_flow = StepDeliveryFlow(
            parent_store,
            wake_sink=lambda _source: owner.conversation_channel.wake(parent_id),
        )
        root_flow = StepDeliveryFlow(
            root_store,
            wake_sink=lambda _source: owner.conversation_channel.wake(None),
        )
        owner.conversation_channel.register_delivery_flow(parent_id, parent_flow)
        owner.conversation_channel.register_delivery_flow(None, root_flow)
        root_wakes: list[None] = []
        owner.set_wake_callback(lambda: root_wakes.append(None))

        await _publish_completion(owner, grandchild_id)
        await asyncio.wait_for(owner.conversation_channel.wait(parent_id), timeout=1)

        parent_message = (await parent_flow.prepare_request("idle_start", [])).messages[-1]
        assert parent_message is not None
        assert parent_message.metadata["notifications"][0]["child_instance_id"] == (
            grandchild_id
        )
        root_entries = root_store.agent_notifications(pending_only=False)
        assert len(root_entries) == 1
        assert root_entries[0].data["display_only"] is True
        assert root_entries[0].data["child_disposition"] == "board_only"
        assert "child_disposition" not in parent_store.agent_notifications()[0].data
        assert root_store.agent_notifications() == []
        assert (await root_flow.prepare_request("idle_start", [])).messages == ()
        assert root_wakes == []

        await owner.conversation_channel.unregister_delivery_flow(None)
        backend = FakeBackend([ScriptedTurn([TextContent("root reply")])])
        root_loop = AgentLoop(
            backend,
            root_store,
            background_owner=owner,
            skill_catalog=SkillCatalog.empty(),
        )
        _ = [
            event
            async for event in root_loop.run_turn(
                "next root turn", origin=MessageOrigin.USER
            )
        ]
        await root_loop.close()
        assert not any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in backend.calls[0][0]
        )


@pytest.mark.asyncio
async def test_grandchild_failure_wakes_root_when_parent_is_not_live(
    tmp_path: Path,
) -> None:
    with (
        ConversationStore(tmp_path, session_id="root") as root_store,
        ConversationStore(root_store.session_dir / "agents", session_id="1") as parent_store,
    ):
        owner = BackgroundAgentOwner(root_store)
        parent_id = "root:1"
        grandchild_id = "root:1:1"
        watcher = asyncio.current_task()
        assert watcher is not None
        owner.register(parent_id, lambda: None, watcher, parent_store=root_store)
        owner.register(
            grandchild_id,
            lambda: None,
            watcher,
            parent_store=parent_store,
            parent_instance_id=parent_id,
        )
        root_flow = StepDeliveryFlow(
            root_store,
            wake_sink=lambda _source: owner.conversation_channel.wake(None),
        )
        owner.conversation_channel.register_delivery_flow(None, root_flow)
        root_wakes: list[None] = []
        owner.set_wake_callback(lambda: root_wakes.append(None))

        await _publish_completion(owner, grandchild_id, "error")

        root_message = (await root_flow.prepare_request("idle_start", [])).messages[-1]
        assert root_message is not None
        assert root_message.metadata["notifications"][0]["child_instance_id"] == (
            grandchild_id
        )
        assert "display_only" not in root_store.agent_notifications()[0].data
        assert root_wakes == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "urgent"), [("completed", False), ("canceled", False), ("error", True)])
async def test_direct_child_completion_wakes_root_only_for_failure(
    tmp_path: Path, status: str, urgent: bool,
) -> None:
    with ConversationStore(tmp_path, session_id="root") as root_store:
        owner = BackgroundAgentOwner(root_store)
        child_id = "root:1"
        watcher = asyncio.current_task()
        assert watcher is not None
        owner.register(child_id, lambda: None, watcher, parent_store=root_store)
        owner.conversation_channel.register_delivery_flow(
            None,
            StepDeliveryFlow(
                root_store,
                wake_sink=lambda _source: owner.conversation_channel.wake(None),
            ),
        )
        root_wakes: list[None] = []
        owner.set_wake_callback(lambda: root_wakes.append(None))

        await _publish_completion(owner, child_id, status)

        receipt, = root_store.agent_notifications(pending_only=False)
        assert "display_only" not in receipt.data
        assert receipt.data.get("child_disposition") == (None if urgent else "board_only")
        assert root_store.agent_notifications() == ([receipt] if urgent else [])
        assert root_wakes == ([None] if urgent else [])



class _Tree:
    """Root, two mid children, three leaves each; every node has a live delivery flow."""

    def __init__(self, tmp_path: Path, *, register: bool = True) -> None:
        self.root = ConversationStore(tmp_path, session_id="root")
        self.owner = BackgroundAgentOwner(self.root)
        self.stores: dict[str | None, ConversationStore] = {None: self.root}
        watcher = asyncio.current_task()
        assert watcher is not None
        for mid in ("1", "2"):
            mid_id = f"root:{mid}"
            self.stores[mid_id] = ConversationStore(self.root.session_dir / "agents", session_id=mid)
            self.owner.register(mid_id, lambda: None, watcher, parent_store=self.root)
            for leaf in ("1", "2", "3"):
                leaf_id = f"{mid_id}:{leaf}"
                self.stores[leaf_id] = ConversationStore(
                    self.stores[mid_id].session_dir / "agents", session_id=leaf
                )
                self.owner.register(
                    leaf_id, lambda: None, watcher,
                    parent_store=self.stores[mid_id], parent_instance_id=mid_id,
                )
        for instance_id, store in self.stores.items():
            if instance_id is not None:
                self.owner.track_store(store)
                self.owner.conversation_channel.register_loop(instance_id)
                bind_notice_owner(self.owner, store, instance_id)
        if register:
            self.register_flows()

    def register_flows(self) -> None:
        for instance_id, store in self.stores.items():
            self.owner.conversation_channel.register_delivery_flow(
                instance_id, StepDeliveryFlow(store, wake_sink=lambda _source: None)
            )

    @property
    def leaves(self) -> list[str]:
        return [i for i in self.stores if i is not None and i.count(":") == 2]

    def rows(self) -> dict[str | None, list[tuple[dict, bool]]]:
        """Each store's notifications in order, with whether each is still open."""
        result = {}
        for instance_id, store in self.stores.items():
            open_ids = {entry.id for entry in store.agent_notifications()}
            result[instance_id] = [
                (entry.data, entry.id in open_ids) for entry in store.agent_notifications(pending_only=False)
            ]
        return result

    def close(self) -> None:
        for store in self.stores.values():
            store.close()


def _count_produces(monkeypatch: pytest.MonkeyPatch, kind: str) -> list[ConversationStore]:
    """Every store a ``kind`` input was produced into: each is one store lock, reload, and commit."""
    seen: list[ConversationStore] = []
    produce = StepDeliveryFlow.produce

    async def counted(self, item, /):
        if getattr(item, "kind", None) == kind:
            seen.append(self.store)
        return await produce(self, item)

    # test-contract: seam count child_question_close commits per store.
    monkeypatch.setattr(StepDeliveryFlow, "produce", counted)
    return seen


async def _ask(tree: _Tree, child_id: str, question_id: str) -> ConversationStore:
    return await tree.owner.conversation_channel.publish_question(
        child_instance_id=child_id, question_id=question_id, question="continue?", options=None,
    )


@pytest.mark.asyncio
async def test_leaf_completions_without_questions_commit_no_question_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = _Tree(tmp_path)
    try:
        closes = _count_produces(monkeypatch, "child_question_close")
        before = tree.rows()
        for leaf in tree.leaves:
            assert await tree.owner.conversation_channel.close_questions(leaf, reason="finished") == 0
        assert len(closes) == 0, f"{len(closes)} no-op question-close commits across the tree"
        assert tree.rows() == before
    finally:
        tree.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["mid", "root", "asked_twice", "already_closed", "seeded_before_flow"])
async def test_question_close_writes_only_where_a_card_is_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    tree = _Tree(tmp_path, register=case != "seeded_before_flow")
    channel = tree.owner.conversation_channel
    leaf = "root:1:2"
    try:
        if case == "seeded_before_flow":
            # a card from an earlier process: in the store before its flow registers
            seed_child_question(tree.stores["root:1"], child_instance_id=leaf, question_id="q1", question="continue?")
            tree.register_flows()
            holders = ["root:1"]
        elif case == "root":
            # the mid is not live: the question lands at root
            tree.owner.conversation_channel._wakes.pop("root:1")
            assert await _ask(tree, leaf, "q1") is tree.root
            holders = [None]
        else:
            assert await _ask(tree, leaf, "q1") is tree.stores["root:1"]
            holders = ["root:1"]
            if case == "asked_twice":
                await _ask(tree, leaf, "q2")
            if case == "already_closed":
                assert await channel.close_questions(leaf, reason="finished") == 1
        closes = _count_produces(monkeypatch, "child_question_close")
        before = tree.rows()

        closed = await channel.close_questions(leaf, reason="finished")

        after = tree.rows()
        changed = sorted((i for i in tree.stores if after[i] != before[i]), key=str)
        if case == "already_closed":
            assert (closed, changed) == (0, [])
            return
        cards = 2 if case == "asked_twice" else 1
        assert closed == cards
        assert changed == sorted(holders, key=str)
        held_before, held_after = before[holders[0]], after[holders[0]]
        assert [(data, False) for data, _open in held_before] == held_after[:len(held_before)]
        # a withdrawal at root is board-only: it lands closed, with no wake
        assert [(data["kind"], data["status"], is_open) for data, is_open in held_after[len(held_before):]] == [
            ("child_question_withdrawn", "withdrawn", holders != [None])
        ] * cards
        assert closes == [tree.stores[holders[0]]]
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_grandchild_completion_reaches_parent_before_root_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = _Tree(tmp_path)
    order: list[tuple[str, bool]] = []
    produce = StepDeliveryFlow.produce

    async def ordered(self, item, /):
        result = await produce(self, item)
        if getattr(item, "kind", None) == "child_completion":
            order.append((self.store.session_id, bool(item.data.get("display_only"))))
        return result

    # test-contract: seam record the commit order of completion inputs.
    monkeypatch.setattr(StepDeliveryFlow, "produce", ordered)
    try:
        tree.stores["root:1"].register_agent_child(
            ToolCall(id="child-call", name="agent", arguments={}),
            child_session_path="/sessions/root:1:2", description="nested work", background=True,
        )
        await tree.owner.conversation_channel.publish_completion(
            child_instance_id="root:1:2",
            marker_key="child-call",
            child_session_path="/sessions/root:1:2",
            description="nested work",
            status="completed",
            text="nested work complete",
            stats=None,
            killed_task_ids=None,
            killed_task_count=None,
            killed_task_ids_truncated=False,
        )
        assert order == [("1", False), ("root", True)]
        (parent_row,) = tree.stores["root:1"].agent_notifications(pending_only=False)
        (mirror_row,) = tree.root.agent_notifications(pending_only=False)
        assert parent_row.data["child_category"] == "completed"
        # the root stores a compact mirror that points at the receipt it follows
        assert mirror_row.data["mirror_of"] == {"session": "agents/1", "id": parent_row.id, "seq": parent_row.seq}
        assert "text" not in mirror_row.data
        assert tree.root.completion_mirror_payload(mirror_row.data) == {
            **parent_row.data, "display_only": True, "child_disposition": "board_only",
        }
        assert tree.stores["root:1"].agent_children() == {}
    finally:
        tree.close()


class _ProcessDied(Exception):
    pass


@pytest.mark.asyncio
async def test_parent_receipt_first_keeps_marker_open_until_root_mirror_is_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = _Tree(tmp_path)
    mid = tree.stores["root:1"]
    produce = StepDeliveryFlow.produce

    async def die_at_mirror(self, item, /):
        if self.store is tree.root and item.data.get("display_only"):
            raise _ProcessDied
        return await produce(self, item)

    # test-contract: seam the process dies after the parent receipt, before the root mirror commits.
    monkeypatch.setattr(StepDeliveryFlow, "produce", die_at_mirror)
    try:
        mid.register_agent_child(
            ToolCall(id="child-call", name="agent", arguments={}),
            child_session_path="/sessions/root:1:2", description="nested work",
            background=True, child_instance_id="root:1:2",
        )
        with pytest.raises(_ProcessDied):
            await tree.owner.conversation_channel.publish_completion(
                child_instance_id="root:1:2",
                marker_key="root:1:2",
                child_session_path="/sessions/root:1:2",
                description="nested work",
                status="completed",
                text="nested work complete",
                stats=None,
                killed_task_ids=None,
                killed_task_count=None,
                killed_task_ids_truncated=False,
            )
        assert len(mid.agent_notifications(pending_only=False)) == 1
        assert tree.root.agent_notifications(pending_only=False) == []
        # restart recovery walks open markers; this one must survive the crash
        assert list(mid.agent_children()) == ["root:1:2"]
        for _restart in range(2):
            recover_completion_mirrors(tree.root, mid, "root:1:2")
        (receipt,) = mid.agent_notifications(pending_only=False)
        (mirror,) = tree.root.agent_notifications(pending_only=False)
        # the recovered mirror carries the completion category, admitted as at a live root
        assert receipt.data["child_category"] == "completed"
        # recovery writes the receipt's compact mirror, read back as the full one
        assert mirror.data["mirror_of"] == {"session": "agents/1", "id": receipt.id, "seq": receipt.seq}
        assert tree.root.completion_mirror_payload(mirror.data) == {
            **receipt.data, "display_only": True, "child_disposition": "board_only",
        }
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_sealed_parent_completion_upgrades_the_root_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = _Tree(tmp_path)
    produce = StepDeliveryFlow.produce

    async def seal_first(self, item, /):
        if self.store is tree.stores["root:1"] and not self.store.pending_prompt_queue.seal.drained:
            await self.store.drain_step_delivery_terminal()
        return await produce(self, item)

    # test-contract: seam the parent settles after the completion resolved it as the live parent.
    monkeypatch.setattr(StepDeliveryFlow, "produce", seal_first)
    try:
        await tree.owner.conversation_channel.publish_completion(
            child_instance_id="root:1:2",
            marker_key="child-call",
            child_session_path="/sessions/root:1:2",
            description="nested work",
            status="completed",
            text="nested work complete",
            stats=None,
            killed_task_ids=None,
            killed_task_count=None,
            killed_task_ids_truncated=False,
        )
        rows = [
            (data.get("display_only"), data.get("child_disposition"), is_open)
            for data, is_open in tree.rows()[None]
        ]
        # the mirror lands first and the rerouted completion replaces it; a
        # completed child is board-only at root, so neither row wakes it
        assert rows == [(True, "board_only", False), (None, "board_only", False)]
        assert tree.stores["root:1"].agent_notifications(pending_only=False) == []
    finally:
        tree.close()


async def _finalize_mid(tree: _Tree) -> tuple[str, ...]:
    """Mid ends: its open child markers move to root (the transfer), not yet adopted."""
    mid = tree.stores["root:1"]
    mid.mark_agent_parent("mid-call")
    mid.start_agent_lifecycle(
        model="offline", handle="root:1", started_at="2026-01-01T00:00:00+00:00",
        depth=1, agent_type="worker", description="mid",
    )
    return await mid.finalize_background_agent(
        parent_store=tree.root, terminal_state="completed", final_result="mid done",
        turns_used=1, killed_task_ids=None, killed_task_count=None, killed_task_ids_truncated=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("adopt_before_finish", [True, False])
async def test_parent_ending_during_root_mirror_leaves_no_open_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_before_finish: bool,
) -> None:
    tree = _Tree(tmp_path)
    mid = tree.stores["root:1"]
    produce = StepDeliveryFlow.produce
    transferred: list[str] = []

    async def mid_ends_at_mirror(self, item, /):
        if self.store is tree.root and item.data.get("display_only") and not transferred:
            transferred.extend(await _finalize_mid(tree))
            if adopt_before_finish:
                for child_id in transferred:
                    tree.owner.adopt(child_id, tree.root, None)
        return await produce(self, item)

    # test-contract: seam the parent ends (and its marker moves to root) while the child waits on the root mirror.
    monkeypatch.setattr(StepDeliveryFlow, "produce", mid_ends_at_mirror)
    try:
        mid.register_agent_child(
            ToolCall(id="child-call", name="agent", arguments={}),
            child_session_path="/sessions/root:1:2", description="nested work",
            background=True, child_instance_id="root:1:2",
        )
        await tree.owner.conversation_channel.publish_completion(
            child_instance_id="root:1:2",
            marker_key="root:1:2",
            child_session_path="/sessions/root:1:2",
            description="nested work",
            status="completed",
            text="nested work complete",
            stats=None,
            killed_task_ids=None,
            killed_task_count=None,
            killed_task_ids_truncated=False,
        )
        assert transferred == ["root:1:2"]
        # adopted late: the child still named mid as its parent when it closed the marker
        for child_id in transferred:
            tree.owner.adopt(child_id, tree.root, None)
        assert tree.root.agent_children() == {}
        assert mid.agent_children() == {}
        assert len(mid.agent_notifications(pending_only=False)) == 1
        assert len(tree.root.agent_notifications(pending_only=False)) == 1
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_marker_closed_after_the_transfer_snapshot_is_closed_in_the_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.core.store._async_writes import _RegisterAgentChildCommand

    tree = _Tree(tmp_path)
    mid = tree.stores["root:1"]
    commit = tree.root._commit_storage_command

    async def child_finishes_first(command):
        if isinstance(command, _RegisterAgentChildCommand):
            # the child closes its marker in mid after the transfer read mid's markers
            mid.finish_agent_child("root:1:2")
        return await commit(command)

    # test-contract: seam the child's marker finish lands between the transfer snapshot and the ancestor copy.
    monkeypatch.setattr(tree.root, "_commit_storage_command", child_finishes_first)
    try:
        mid.register_agent_child(
            ToolCall(id="child-call", name="agent", arguments={}),
            child_session_path="/sessions/root:1:2", description="nested work",
            background=True, child_instance_id="root:1:2",
        )
        assert await _finalize_mid(tree) == ("root:1:2",)
        assert tree.root.agent_children() == {}
        assert mid.agent_children() == {}
    finally:
        tree.close()
