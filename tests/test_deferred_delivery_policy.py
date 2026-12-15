from __future__ import annotations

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
            {"accepted": True, "session_id": store.session_id, "delivery_tool_policy": start.overlay.summary(inherited=False)},
            message=message, policy_request_digest=start.policy_request_digest, delivery_tool_policy=start,
        )
        patch = PolicyRequest.from_wire({"tools": ["read"]})
        latest = replace(start, revision=2, previous_revision=1, overlay=start.overlay.narrow(patch), policy_request_digest=patch.digest())
        store.append_client_delivery(
            "narrow", "steer", "queued",
            {"accepted": True, "delivery_tool_policy": latest.overlay.summary(inherited=False)},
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
                {"accepted": True, "session_id": root, "delivery_tool_policy": bound.overlay.summary(inherited=False)},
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
                        {"accepted": True, "delivery_tool_policy": latest.overlay.summary(inherited=False)},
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
