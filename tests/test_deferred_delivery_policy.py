from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

import pytest

from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail
from zeta.core.delivery_tool_policy import PolicyRequest, PolicyRevision
from zeta.core.delivery_tool_policy._deferred import DeferredPolicies
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageOrigin, MessageRole, TextContent


@pytest.mark.asyncio
@pytest.mark.platform
async def test_live_owner_does_not_authorize_unknown_historical_bound(tmp_path) -> None:
    with ConversationStore(tmp_path) as store:
        message = Message(MessageRole.USER, [TextContent("work")], metadata={"zeta.origin": MessageOrigin.USER.value})
        request = PolicyRequest.from_wire({"tools": ["read", "write"]})
        start = PolicyRevision("0" * 32, store.session_id, 1, 0, request.admit_send(), request.digest())
        store.append_client_delivery(
            "start", "send", "delivered",
            {"accepted": True, "session_id": store.session_id, "delivery_tool_policy": start.overlay.stored_outcome_summary()},
            message=message, policy_request_digest=start.policy_request_digest, delivery_tool_policy=start,
        )
        patch = PolicyRequest.from_wire({"tools": ["read"]})
        latest = replace(start, revision=2, previous_revision=1, overlay=start.overlay.narrow(patch), policy_request_digest=patch.digest())
        store.append_client_delivery(
            "narrow", "steer", "queued",
            {"accepted": True, "delivery_tool_policy": latest.overlay.stored_outcome_summary()},
            accepted_message=message, policy_request_digest=latest.policy_request_digest, delivery_tool_policy=latest,
        )
        policies = DeferredPolicies(store)
        live = (await policies.resolve((start,)))[start.causal_policy_id]
        assert live.current == latest
        invalid = replace(start, policy_request_digest="f" * 64)
        assert not await policies.resolve((invalid,)), "a live latest revision must not legitimize an uncommitted lower bound"
        assert (await policies.resolve((start,)))[start.causal_policy_id] is live


@pytest.mark.platform
@pytest.mark.parametrize("kind", notification_payloads())
def test_notification_policy_is_private_and_validated(tmp_path, kind) -> None:
    from zeta.agent.turn_limit import project_notification_data
    from zeta.core.checkpoints import ConversationIntegrityError

    with ConversationStore(tmp_path) as store:
        request = PolicyRequest.from_wire({"tools": ["private-only"]})
        bound = PolicyRevision("0" * 32, store.session_id, 1, 0, request.admit_send(), request.digest())
        payload = {**notification_payloads()[kind], "delivery_policy_bounds": [bound.to_stored()]}
        # test-contract: durability exercise each physical notification variant.
        entry = store._append_row("notification", payload)
        assert entry.data["delivery_policy_bounds"] == [bound.to_stored()]
        assert "delivery_policy_bounds" not in project_notification_data(entry.data)
        with pytest.raises(ConversationIntegrityError):
            # test-contract: durability malformed provenance cannot become unrestricted.
            store._append_row("notification", {**payload, "delivery_policy_bounds": []})


@pytest.mark.platform
def test_epoch_19_opens_old_root_but_refuses_advanced_home(tmp_path) -> None:
    from zeta.storage_format import StorageFormatError, open_writer

    sessions = tmp_path / "sessions"
    with open_writer(tmp_path):
        pass
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":19}\n')
    with ConversationStore(sessions) as old:
        root = old.session_id
        legacy, _ = old.append_agent_notification_if_absent(notification_payloads()["agent_completion"])
        with pytest.raises(StorageFormatError, match="advanced storage epoch"):
            old.append_agent_notification_if_absent({
                **legacy.data, "child_instance_id": "root:2",
                "delivery_policy_bounds": [PolicyRevision(
                    "0" * 32, root, 1, 0, PolicyRequest.from_wire({"tools": []}).admit_send(), "0" * 64,
                ).to_stored()],
            })
    with ConversationStore(sessions, session_id=root) as reopened:
        assert [entry.data for entry in reopened.agent_notifications()] == [legacy.data]
    advanced = tmp_path / "advanced"
    with open_writer(advanced):
        pass
    with pytest.raises(StorageFormatError, match="newer than writer capability 19"):
        open_writer(advanced, capability=19)


@pytest.mark.asyncio
@pytest.mark.platform
async def test_background_exit_keeps_the_starting_cause(tmp_path) -> None:
    from tests.support.fake_backend import FakeBackend
    from zeta.protocol.types import ToolCall
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tools.registry import ToolRegistry

    with ConversationStore(tmp_path / "sessions") as store:
        registry = ToolRegistry(tmp_path, session_store=store, skill_catalog=SkillCatalog.empty())
        loop = AgentLoop(FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty())
        request = PolicyRequest.from_wire({"tools": ["run_background"]})
        bound = PolicyRevision("0" * 32, store.session_id, 1, 0, request.admit_send(), request.digest())
        owner = DeferredPolicies(store).register(bound)
        try:
            with registry.delivery_turn(owner):
                result = await await_or_fail(
                    registry.execute(ToolCall("start", "run_background", {"command": "true"})),
                    what="start policy-bound task",
                )
            task_id = result["structuredContent"]["task_id"]
            await await_or_fail(registry.background_tasks.wait(task_id), what="persist task exit")
            [notice] = store.agent_notifications()
            assert notice.data.get("delivery_policy_bounds") == [bound.to_stored()], (
                "a task exit must retain the starting turn cause outside that turn"
            )
        finally:
            await await_or_fail(loop.close(), what="close policy test runtime")


@pytest.mark.asyncio
@pytest.mark.platform
async def test_recovered_notification_policy_spans_tool_continuations(tmp_path) -> None:
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import StreamEventType, ToolCall
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tools.registry import ToolRegistry

    message = Message(MessageRole.USER, [TextContent("original work")], metadata={"zeta.origin": "user"})
    with ConversationStore(tmp_path) as store:
        root = store.session_id
        bounds = []
        for idx, tools in enumerate((("probe", "later"), ("probe", "later", "other")), 1):
            request = PolicyRequest.from_wire({"tools": list(tools)})
            bound = PolicyRevision(f"{idx:032x}", root, 1, 0, request.admit_send(), request.digest())
            store.append_client_delivery(
                f"send-{idx}", "send", "delivered",
                {"accepted": True, "session_id": root, "delivery_tool_policy": bound.overlay.stored_outcome_summary()},
                message=message, policy_request_digest=bound.policy_request_digest, delivery_tool_policy=bound,
            )
            bounds.append(bound)
        store.append_agent_notification_if_absent({
            **notification_payloads()["agent_completion"],
            "delivery_policy_bounds": [bound.to_stored() for bound in bounds],
        })

    with ConversationStore(tmp_path, session_id=root) as store:
        skills = SkillCatalog.empty()
        checks = []
        invoked = []

        class Registry(ToolRegistry):
            def tool_is_allowed(self, name):
                if name in {"later", "other"}:
                    checks.append((name, self.delivery_policy))
                return super().tool_is_allowed(name)

            def _allows_call(self, capability):
                if capability.tool in {"probe", "later", "other"}:
                    checks.append((capability.tool, self.delivery_policy))
                return super()._allows_call(capability)

        registry = Registry(tmp_path, session_store=store, skill_catalog=skills)
        def handler(name):
            return lambda args: invoked.append(name) or "ok"

        for name in ("probe", "later", "other"):
            registry.register(name, handler(name))
        backend = FakeBackend([
            ScriptedTurn(tool_calls=[ToolCall("first", "probe", {}), ToolCall("denied", "other", {})]),
            ScriptedTurn(tool_calls=[ToolCall("second", "later", {}), ToolCall("allowed", "probe", {})]),
            ScriptedTurn(content=[TextContent("done")]),
            ScriptedTurn(content=[TextContent("independent")]),
        ])
        loop = AgentLoop(backend, store, registry=registry, skill_catalog=skills)
        try:
            async for event in loop.run_notification_turn():
                if event.type is StreamEventType.TURN_START and event.data["turn"] == 2:
                    # Publish after the first request has claimed and used both owners.
                    _, binding = next(check for check in checks if check[0] == "probe")
                    owner = next(owner for owner in binding.owners if owner.current == bounds[1])
                    patch = PolicyRequest.from_wire({"tools": ["probe"]})
                    latest = replace(bounds[1], revision=2, previous_revision=1,
                                     overlay=bounds[1].overlay.narrow(patch), policy_request_digest=patch.digest())
                    store.append_client_delivery(
                        "narrow", "steer", "queued",
                        {"accepted": True, "delivery_tool_policy": latest.overlay.stored_outcome_summary()},
                        accepted_message=message, policy_request_digest=latest.policy_request_digest, delivery_tool_policy=latest,
                    )
                    owner.publish(latest)
                    live_binding = binding
            schemas = [{schema["name"] for schema in request_tools} for _, request_tools in backend.calls]
            assert schemas == [{"probe", "later"}, {"probe"}, {"probe"}], (
                "after-tools requests must retain the recovered delivery restriction"
            )
            assert store.tool_result("first") is not None
            for call_id in ("denied", "second"):
                result = store.tool_result(call_id)
                assert result is not None and result.is_error
            assert invoked == ["probe", "probe"]
            assert {name for name, _ in checks} == {"probe", "later", "other"}
            assert len(live_binding.owners) == 2
            claimed = next(idx for idx, (_, binding) in enumerate(checks) if binding is not None)
            assert all(binding is live_binding for _, binding in checks[claimed:]), (
                "from the claim until settlement every schema and call check must use the same live composite"
            )
            assert registry.delivery_policy is None
            async for _ in loop.run_turn("independent", origin=MessageOrigin.USER):
                pass
            assert {schema["name"] for schema in backend.calls[-1][1]} >= {"probe", "later", "other"}
        finally:
            await await_or_fail(loop.close(), what="close continuation policy runtime")


_WORK = Message(MessageRole.USER, [TextContent("work")], metadata={"zeta.origin": MessageOrigin.USER.value})


def _send(store, cause: str, wire: dict) -> PolicyRevision:
    request = PolicyRequest.from_wire(wire)
    bound = PolicyRevision(cause, store.session_id, 1, 0, request.admit_send(), request.digest())
    store.append_client_delivery(
        f"send-{cause}", "send", "delivered",
        {"accepted": True, "session_id": store.session_id, "delivery_tool_policy": bound.overlay.stored_outcome_summary()},
        message=_WORK, policy_request_digest=bound.policy_request_digest, delivery_tool_policy=bound,
    )
    return bound


def _steer(store, bound: PolicyRevision, wire: dict) -> PolicyRevision:
    patch = PolicyRequest.from_wire(wire)
    latest = replace(bound, revision=bound.revision + 1, previous_revision=bound.revision,
                     overlay=bound.overlay.narrow(patch), policy_request_digest=patch.digest())
    store.append_client_delivery(
        f"steer-{bound.causal_policy_id}-{latest.revision}", "steer", "queued",
        {"accepted": True, "delivery_tool_policy": latest.overlay.stored_outcome_summary()},
        accepted_message=_WORK, policy_request_digest=latest.policy_request_digest, delivery_tool_policy=latest,
    )
    return latest


def _notify(store, *bounds: PolicyRevision, text: str = "child finished") -> None:
    store.append_agent_notification_if_absent({
        **notification_payloads()["agent_completion"],
        "child_instance_id": f"child-{text.replace(' ', '-')}",
        "text": text,
        "delivery_policy_bounds": [bound.to_stored() for bound in bounds],
    })


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("order", ["steer_before_claim", "claim_before_steer", "cold_restart"])
async def test_notification_batch_uses_newest_root_revisions(tmp_path, order) -> None:
    from zeta.agent.pending_delivery import StepDeliveryFlow
    from zeta.skills import SkillCatalog
    from zeta.tools.registry import ToolRegistry

    with ConversationStore(tmp_path) as store:
        # Only the newest send's cause can be steered.
        second = _send(store, "b" * 32, {"tools": ["probe", "later", "other"], "approval_mode": "deny"})
        _notify(store, second, text="second finished")
        first = _send(store, "a" * 32, {"tools": ["probe", "later"], "approval_mode": "ask"})
        _notify(store, first, text="first finished")
        policies = DeferredPolicies(store)
        live = policies.register(first)
        if order != "claim_before_steer":
            async with policies.publication_lock:
                live.publish(_steer(store, first, {"tools": ["probe"]}))
    with ConversationStore(tmp_path, session_id=store.session_id) as reopened:
        flow = StepDeliveryFlow(reopened, deferred_policies=None if order == "cold_restart" else policies)
        registry = ToolRegistry(tmp_path, session_store=reopened, skill_catalog=SkillCatalog.empty())
        for name in ("probe", "later", "other"):
            registry.register(name, lambda args: "ok")
        try:
            claim = await flow.claim_request("idle_start")
            assert len(claim.staged.notification_ids) == 2
            binding = claim.binding
            assert binding is not None and len(binding.owners) == 2
            with registry.delivery_turn(binding):
                if order == "claim_before_steer":
                    assert registry.tool_is_allowed("later")
                    async with policies.publication_lock:
                        live.publish(_steer(reopened, first, {"tools": ["probe"]}))
                assert {bound.revision for bound in binding.current.bounds} == {2, 1}, (
                    "a deferred row at N must be consumed at the newest committed revision"
                )
                assert not registry.tool_is_allowed("later"), "not-yet-started work must observe the newest revision"
                assert not registry.tool_is_allowed("other"), "a batch must intersect every selected cause"
                assert registry.tool_is_allowed("probe")
                assert binding.current.overlay.approval_mode == "deny", "a batch takes the strictest approval"
        finally:
            flow.release_active()
            await await_or_fail(registry.close(), what="close policy registry")


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("defect", ["absent_root_row", "other_root"])
async def test_unprovable_cause_fails_the_whole_notification_turn_closed(tmp_path, defect) -> None:
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import StreamEventType
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tools.registry import ToolRegistry

    with ConversationStore(tmp_path) as store:
        known = _send(store, "a" * 32, {"tools": ["read"]})
        bad = replace(known, causal_policy_id="c" * 32) if defect == "absent_root_row" else replace(
            known, root_session_id="d" * 32,
        )
        _notify(store, known, text="known finished")
        _notify(store, bad, text="unprovable finished")
        pending = [entry.id for entry in store.agent_notifications()]
        skills = SkillCatalog.empty()
        registry = ToolRegistry(tmp_path, session_store=store, skill_catalog=skills)
        backend = FakeBackend([ScriptedTurn(content=[TextContent("must not run")])])
        loop = AgentLoop(backend, store, registry=registry, skill_catalog=skills)
        try:
            errors = [
                event.error async for event in loop.run_notification_turn()
                if event.type is StreamEventType.ERROR
            ]
            assert backend.calls == [], "an unprovable cause must stop schema and provider work"
            assert [error.message for error in errors] == ["delivery tool policy is invalid or not a narrowing"]
            assert len(pending) == 2 and all(store.is_agent_notification_active(entry) for entry in pending), (
                "a closed failure must leave every selected notification undelivered"
            )
        finally:
            await await_or_fail(loop.close(), what="close fail-closed policy runtime")


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("damage", ["whole_row_tail", "torn_tail", "out_of_order", "widened", "corrupt_middle"])
async def test_root_log_is_the_only_policy_truth(tmp_path, damage) -> None:
    from zeta.agent.pending_delivery import StepDeliveryFlow
    from zeta.core.store import TranscriptLoadError

    with ConversationStore(tmp_path) as store:
        root, path = store.session_id, store.path
        initial = _send(store, "a" * 32, {"tools": ["read", "write"]})
        _notify(store, initial)
        prefix = path.read_bytes()
        _steer(store, initial, {"tools": ["read"]})
        steered = path.read_bytes()
        if damage == "corrupt_middle":
            _notify(store, initial, text="later finished")
    data = path.read_bytes()
    # test-contract: durability damage an isolated synthetic root log.
    if damage == "whole_row_tail":
        data = prefix
    elif damage == "torn_tail":
        data = steered[: len(prefix) + (len(steered) - len(prefix)) // 2]
    elif damage == "out_of_order":
        data = data.replace(b'"previous_revision":1,"revision":2', b'"previous_revision":2,"revision":3')
    elif damage == "widened":
        row = data.index(b'"method":"steer"')
        data = data[:row].replace(b'"tools":["read"]', b'"tools":["read","write","bash"]') + data[row:]
    else:
        row = data.index(b'"method":"steer"')
        data = data[:row] + b'"method":"stxer"' + data[row + len(b'"method":"steer"'):]
    path.write_bytes(data)

    scanned = await DeferredPolicies(store).resolve((initial,))
    if damage == "whole_row_tail":
        # Stated limit: the valid whole-row prefix is the apparent head.
        assert scanned[initial.causal_policy_id].current == initial
    else:
        assert scanned == {}, "a damaged root log must not prove any revision"
    if damage in {"out_of_order", "widened", "corrupt_middle"}:
        with pytest.raises(TranscriptLoadError):
            ConversationStore(tmp_path, session_id=root)
        return
    # A torn final row never committed; the writer drops it on open.
    repair = pytest.warns(RuntimeWarning, match="dropped torn final") if damage == "torn_tail" else nullcontext()
    with repair, ConversationStore(tmp_path, session_id=root) as reopened:
        flow = StepDeliveryFlow(reopened)
        try:
            claim = await flow.claim_request("idle_start")
            assert claim.binding is not None and claim.binding.current == initial
        finally:
            flow.release_active()


@pytest.mark.platform
def test_closing_a_child_question_keeps_its_cause(tmp_path) -> None:
    from zeta.core.delivery_tool_policy import read_policy_bounds

    with ConversationStore(tmp_path) as store:
        bound = _send(store, "a" * 32, {"tools": ["read"]})
        store._append_row("notification", {
            **notification_payloads()["child_question"], "child_instance_id": "child-q",
            "delivery_policy_bounds": [bound.to_stored()],
        })
        assert store.close_child_questions("child-q", reason="finished") == 1
        (withdrawn,) = store.agent_notifications()
        assert withdrawn.data["kind"] == "child_question_withdrawn"
        assert read_policy_bounds(withdrawn.data) == (bound,), "a withdrawal must keep the question's cause"


@pytest.mark.asyncio
@pytest.mark.platform
async def test_notification_appended_after_claim_waits_for_the_next_request(tmp_path) -> None:
    from zeta.agent.pending_delivery import StepDeliveryFlow

    with ConversationStore(tmp_path) as store:
        early = _send(store, "a" * 32, {"tools": ["read", "write"]})
        _notify(store, early, text="early finished")
        late = _send(store, "b" * 32, {"tools": ["read"]})
        flow = StepDeliveryFlow(store)
        try:
            claim = await flow.claim_request("idle_start")
            _notify(store, late, text="late finished")
            request = await flow.materialize_claim(claim, ())
            rendered = repr(request.messages)
            assert "early finished" in rendered and "late finished" not in rendered
            assert claim.binding is not None and claim.binding.current == early, (
                "a claim's authority covers exactly its selected notifications"
            )
            await flow.acknowledge_active()
            (pending,) = store.agent_notifications()
            assert pending.data["text"] == "late finished"
            following = await flow.claim_request("after_tools")
            assert following.binding is not None and following.binding.current == late
        finally:
            flow.release_active()
