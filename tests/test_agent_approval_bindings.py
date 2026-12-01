import asyncio
import inspect
from io import StringIO
from pathlib import Path
from threading import get_ident

import pytest
from rich.console import Console

from tests.support.branch_reads import resident_entries
from zeta.core.abort import AbortSignal
from zeta.core.approval import (
    ApprovalAbortPolicy,
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, ToolCall, ToolUseContent
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools._action_metadata import ResolvedCapability
from zeta.tools._shared.sandbox import open_target
from zeta.tools.agent.approval import ChildApprovalPolicy
from zeta.tools.registry import ApprovalBinding, ToolAction
from zeta.tui.cards.approval_card import render_approval_card


def _capability(call: ToolCall) -> ResolvedCapability:
    subject = "path" if call.name in {"read", "write", "edit"} else "command"
    binding = ApprovalBinding.PATH if subject == "path" else ApprovalBinding.CWD
    return ResolvedCapability(
        call.name,
        None,
        True,
        subject,
        call.arguments.get(subject),
        binding,
        None,
        call.arguments,
    )


async def _persist_prepared_request(
    registry: ToolRegistry,
    child_store: ConversationStore,
    call: ToolCall,
) -> None:
    request = await registry.prepare_approval(call)
    assert request is not None
    child_store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(request.request_id, request.tool_call)],
    )


async def _approve_after_registration(
    parent_policy: ApprovalPolicy,
    registered: asyncio.Event,
    child_instance_id: str,
    request_id: str,
    *,
    waiting: asyncio.Event | None = None,
) -> None:
    if waiting is not None:
        waiting.set()
    await asyncio.wait_for(registered.wait(), timeout=10)
    key = (child_instance_id, request_id)
    assert key in {request.key for request in (await asyncio.wait_for(parent_policy.pending_requests(), 10))}, (
        "delegated approval was not published"
    )
    assert parent_policy.approve(key)


def _observe_delegated_registration(
    parent_policy: ApprovalPolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> asyncio.Event:
    registered = asyncio.Event()
    register_delegated = parent_policy.register_delegated

    def publish(*args: object, **kwargs: object) -> None:
        register_delegated(*args, **kwargs)  # type: ignore[arg-type]
        registered.set()

    # test-contract: seam no public post-registration readiness event
    monkeypatch.setattr(parent_policy, "register_delegated", publish)
    return registered


def _child_policy_for_display(
    tmp_path: Path,
    subjects: dict[str, str],
) -> tuple[ApprovalPolicy, ChildApprovalPolicy]:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    del subjects
    return parent_policy, ChildApprovalPolicy(
        parent_policy,
        child_store,
        "child",
        "display-binding",
        child_cwd=tmp_path,
    )


@pytest.mark.parametrize("tool_name", ["read", "write", "edit"])
@pytest.mark.parametrize("alias_kind", ["parent", "target"])
def test_path_approval_display_is_canonical_binding_target(
    tmp_path: Path,
    tool_name: str,
    alias_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensitive = tmp_path / "sensitive"
    sensitive.mkdir()
    canonical = sensitive / "credentials"
    canonical.write_text("secret", encoding="utf-8")
    if alias_kind == "parent":
        alias_parent = tmp_path / "innocent"
        alias_parent.symlink_to(sensitive, target_is_directory=True)
        requested = alias_parent / canonical.name
    else:
        requested = tmp_path / "innocent-credentials"
        requested.symlink_to(canonical)

    parent, child = _child_policy_for_display(tmp_path, {tool_name: "path"})
    loop_thread = get_ident()
    threads: dict[str, int] = {}
    decide = parent.decide_for_child_with_binding
    capture = parent.capture_child_binding

    def observe_decision(*args, **kwargs):
        threads["decision"] = get_ident()
        return decide(*args, **kwargs)

    def observe_capture(*args, **kwargs):
        threads["capture"] = get_ident()
        return capture(*args, **kwargs)

    monkeypatch.setattr(parent, "decide_for_child_with_binding", observe_decision)
    monkeypatch.setattr(parent, "capture_child_binding", observe_capture)
    call = ToolCall(
        f"{tool_name}-{alias_kind}",
        tool_name,
        {"path": str(requested)},
    )
    request = asyncio.run(child.prepare(call, capability=_capability(call)))

    assert request is not None
    binding = child._pending_bindings[call.id]
    assert binding is not None
    assert request.resolved_path == binding.target == str(canonical)
    output = StringIO()
    Console(file=output, force_terminal=False, width=300).print(
        render_approval_card(
            tool_name,
            call.arguments,
            execution_display=(request.effective_cwd, request.resolved_path),
        )
    )
    assert f"resolved_path={canonical}" in output.getvalue()
    assert threads["decision"] != loop_thread
    assert threads["capture"] != loop_thread


@pytest.mark.parametrize("tool_name", ["bash", "run_background"])
def test_shell_approval_display_is_canonical_binding_cwd(
    tmp_path: Path,
    tool_name: str,
) -> None:
    sensitive = tmp_path / "sensitive"
    sensitive.mkdir()
    alias = tmp_path / "innocent"
    alias.symlink_to(sensitive, target_is_directory=True)
    _parent, child = _child_policy_for_display(tmp_path, {tool_name: "command"})
    call = ToolCall(
        f"{tool_name}-cwd",
        tool_name,
        {"command": "pwd", "cwd": str(alias)},
    )

    request = asyncio.run(child.prepare(call, capability=_capability(call)))

    assert request is not None
    binding = child._pending_bindings[call.id]
    assert binding is not None
    assert request.effective_cwd == binding.cwd == str(sensitive)


def test_parent_and_child_abort_interfaces_match_protocol() -> None:
    expected = inspect.signature(ApprovalAbortPolicy.abort_or_winner)
    assert inspect.signature(ApprovalPolicy.abort_or_winner) == expected
    assert inspect.signature(ChildApprovalPolicy.abort_or_winner) == expected


class _RecordingServeApprovalControl:
    def __init__(self) -> None:
        self.aborts: list[tuple[str, str | None, str]] = []
        self.cleanups: list[str] = []

    async def request_approval_abort_gate(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> dict[str, str]:
        self.aborts.append((request_id, child_instance_id, reason))
        return {"decision": "abort", "reason": reason}

    def register_delegated(self, *args: object) -> None:
        pass

    async def cleanup_delegated(self, child_instance_id: str) -> None:
        self.cleanups.append(child_instance_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [2, 3])
async def test_nested_child_abort_reaches_serve_with_innermost_identity(
    tmp_path: Path,
    depth: int,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    control = _RecordingServeApprovalControl()
    parent_policy.bind_serve_control(control)
    policy: ApprovalPolicy | ChildApprovalPolicy = parent_policy
    child_stores: list[ConversationStore] = []
    for level in range(1, depth + 1):
        child_store = ConversationStore(
            tmp_path / f"child-{level}-sessions", cwd=tmp_path
        )
        child_stores.append(child_store)
        policy = ChildApprovalPolicy(
            policy,
            child_store,
            f"child {level}",
            f"child-{level}",
            child_cwd=tmp_path,
        )

    assert isinstance(policy, ChildApprovalPolicy)
    assert await policy._resolve_abort_or_winner(
        "nested-request",
        execution_token=None,
        capability=object(),  # type: ignore[arg-type]
    ) is None
    await policy.cleanup()

    assert control.aborts == [
        ("nested-request", f"child-{depth}", "child_cleanup")
    ]
    assert control.cleanups == [f"child-{depth}"]
    for store in reversed(child_stores):
        store.close()
    parent_store.close()


@pytest.mark.asyncio
async def test_tui_child_cleanup_settles_nested_approval_only(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent")
    policy = ApprovalPolicy(store=parent_store)
    stores: dict[str, ConversationStore] = {}
    requests: dict[str, ApprovalRequest] = {}
    try:
        for index, child_id in enumerate(("session:1:1", "session:10", "session:1x")):
            store = ConversationStore(tmp_path / f"child-{index}")
            call = ToolCall(f"call-{index}", "read", {"path": "input"})
            store.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call)],
            )
            request = ApprovalRequest(call.id, call, child_instance_id=child_id)
            policy.register_delegated(request, store, child_instance_id=child_id)
            stores[child_id] = store
            requests[child_id] = request

        assert policy.cleanup_delegated("session:1") is None

        nested = requests["session:1:1"]
        assert (await stores["session:1:1"].approval_resolution(nested.request_id))[
            "decision"
        ] == "deny"
        pending = {request.key for request in await policy.pending_requests()}
        assert pending == {
            requests["session:10"].key,
            requests["session:1x"].key,
        }
    finally:
        for store in stores.values():
            store.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_pre_aborted_child_task_output_fails_closed(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    child_policy = ChildApprovalPolicy(
        parent_policy,
        child_store,
        "child",
        "aborted-child",
        child_cwd=tmp_path,
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.set_approval_policy(child_policy)
    call = ToolCall(
        "aborted-child-task-output",
        "task_output",
        {"task_id": "task-never-started"},
    )
    registry.abort()

    result = await registry.execute(call)

    assert result["isError"] is True
    assert result["isCanceled"] is True
    assert result["content"][0]["text"] == "tool execution canceled"
    await registry.close()


def test_child_abort_fails_closed_when_capability_cannot_be_resolved(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    child_policy = ChildApprovalPolicy(
        ApprovalPolicy(store=parent_store),
        child_store,
        "child",
        "unresolved-child",
        child_cwd=tmp_path,
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register("echo", lambda arguments: "must not run")
    registry.set_approval_policy(child_policy)
    call = ToolCall("unresolved-child-call", "echo", {})
    asyncio.run(_persist_prepared_request(registry, child_store, call))
    registry._tools.pop(call.name)

    assert asyncio.run(registry.abort_approval(call)) is None
    assert asyncio.run(child_store.approval_state(call.id))[1] == "abort"


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_kind", ["parent", "child"])
@pytest.mark.parametrize("outcome", ["allow", "deny", "abort", "winner", "cancel"])
async def test_parent_and_child_approval_decision_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy_kind: str,
    outcome: str,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    decision_store = parent_store
    policy: ApprovalPolicy | ChildApprovalPolicy = parent_policy
    registry_kwargs: dict[str, object] = {
        "approval_policy": parent_policy,
        "approval_store": parent_store,
    }
    if policy_kind == "child":
        child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
        policy = ChildApprovalPolicy(
            parent_policy,
            child_store,
            "child",
            f"{outcome}-child",
            child_cwd=tmp_path,
        )
        decision_store = child_store
        registry_kwargs = {"session_store": child_store}

    executed: list[str] = []
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        **registry_kwargs,
    )
    registry.register("echo", lambda arguments: executed.append("ran") or "ran")
    registry.set_approval_policy(policy)
    call = ToolCall(f"{outcome}-{policy_kind}", "echo", {})
    request = await registry.prepare_approval(call)
    assert request is not None
    decision_store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(request.request_id, request.tool_call)],
    )

    if outcome in {"allow", "deny"}:
        assert decision_store.resolve_approval(call.id, outcome)
    elif outcome == "abort":
        assert await registry.abort_approval(call) is None
    elif outcome == "winner":
        original_resolve = decision_store.resolve_approval

        def allow_when_abort_resolves(
            request_id: str, decision: str, **kwargs: object
        ) -> bool:
            if decision == "abort":
                assert original_resolve(request_id, "allow")
                return False
            return original_resolve(request_id, decision, **kwargs)

        monkeypatch.setattr(decision_store, "resolve_approval", allow_when_abort_resolves)
        registry.abort()
    else:
        approval_started = asyncio.Event()

        def publish_approval_state(state: str) -> None:
            if state == "approval_start":
                approval_started.set()

        # test-contract: seam no public approval-start readiness event
        execution = asyncio.create_task(
            registry.execute(call, _lifecycle_sink=publish_approval_state)
        )
        await asyncio.wait_for(approval_started.wait(), timeout=10)
        assert (await asyncio.wait_for(decision_store.pending_approval_page(), 10)).items
        assert not execution.done()
        registry.abort()
        result = await asyncio.wait_for(execution, 10)

    if outcome != "cancel":
        result = await registry.execute(call)

    if outcome in {"allow", "winner"}:
        assert result["isError"] is False
        assert executed == ["ran"]
    elif outcome == "deny":
        assert result["isError"] is True
        assert result.get("isCanceled", False) is False
        assert executed == []
    else:
        assert result["isError"] is True
        assert result["isCanceled"] is True
        assert executed == []
    await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_winner", ["allow", "abort"])
async def test_bound_edit_abort_arbitration_preserves_winner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    abort_winner: str,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    child_policy = ChildApprovalPolicy(
        ApprovalPolicy(store=parent_store),
        child_store,
        "child",
        f"edit-{abort_winner}",
        child_cwd=tmp_path,
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.set_approval_policy(child_policy)
    target = tmp_path / "target.txt"
    target.write_text("before", encoding="utf-8")
    call = ToolCall(
        f"edit-{abort_winner}",
        "edit",
        {"path": str(target), "old_string": "before", "new_string": "after"},
    )
    await asyncio.wait_for(_persist_prepared_request(registry, child_store, call), 10)

    if abort_winner == "allow":
        original_resolve = child_store.resolve_approval

        def allow_when_abort_resolves(
            request_id: str, decision: str, **kwargs: object
        ) -> bool:
            if decision == "abort":
                assert original_resolve(request_id, "allow")
                return False
            return original_resolve(request_id, decision, **kwargs)

        monkeypatch.setattr(child_store, "resolve_approval", allow_when_abort_resolves)

    registry.abort()
    result = await registry.execute(call)

    if abort_winner == "allow":
        assert result["isError"] is False
        assert target.read_text(encoding="utf-8") == "after"
    else:
        assert result["isError"] is True
        assert result["isCanceled"] is True
        assert target.read_text(encoding="utf-8") == "before"
    await registry.close()


@pytest.mark.asyncio
async def test_failed_binding_capture_is_not_approvable_and_denies_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent, child = _child_policy_for_display(tmp_path, {"write": "path"})
    monkeypatch.setattr(
        parent,
        "capture_child_binding",
        lambda *args, **kwargs: (None, True),
    )
    call = ToolCall("capture-failed", "write", {"path": "credentials"})

    assert await child.prepare(call, capability=_capability(call)) is None
    decision = await child.authorize(call, AbortSignal(), capability=_capability(call))

    assert decision is ApprovalDecision.DENY
    assert (await asyncio.wait_for(parent.pending_requests(), 10)) == []
    assert child.denial_reason(call.id) == (
        "approval binding unavailable; submit a new tool request"
    )


@pytest.mark.asyncio
async def test_write_uses_binding_captured_before_persisted_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    safe = tmp_path / "safe"
    evil = tmp_path / "evil"
    safe.mkdir()
    evil.mkdir()
    (safe / "victim.txt").write_text("SAFE", encoding="utf-8")
    (evil / "victim.txt").write_text("EVIL", encoding="utf-8")
    alias = tmp_path / "alias"
    alias.symlink_to(safe, target_is_directory=True)

    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    child_policy = ChildApprovalPolicy(
        parent_policy,
        child_store,
        "child",
        "write-swap",
        child_cwd=tmp_path,
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.set_approval_policy(child_policy)
    call = ToolCall(
        "write-swap",
        "write",
        {"path": str(alias / "victim.txt"), "content": "PWN"},
    )

    await asyncio.wait_for(_persist_prepared_request(registry, child_store, call), 10)
    alias.unlink()
    alias.symlink_to(evil, target_is_directory=True)
    publication_attempted = asyncio.Event()
    release_publication = asyncio.Event()
    registered = asyncio.Event()
    register_delegated = parent_policy.register_delegated

    def publish_after_release(*args: object, **kwargs: object) -> None:
        publication_attempted.set()

        async def publish() -> None:
            await asyncio.wait_for(release_publication.wait(), 10)
            register_delegated(*args, **kwargs)  # type: ignore[arg-type]
            registered.set()

        asyncio.create_task(publish())

    # test-contract: seam no public registration-publication gate
    monkeypatch.setattr(parent_policy, "register_delegated", publish_after_release)
    execution = asyncio.create_task(registry.execute(call))
    waiting = asyncio.Event()
    approval = asyncio.create_task(
        _approve_after_registration(
            parent_policy,
            registered,
            "write-swap",
            call.id,
            waiting=waiting,
        )
    )
    try:
        await asyncio.wait_for(publication_attempted.wait(), timeout=10)
        await asyncio.wait_for(waiting.wait(), timeout=10)
        assert not approval.done()
        release_publication.set()
        await asyncio.wait_for(approval, 10)
        result = await asyncio.wait_for(execution, 10)
    finally:
        release_publication.set()
        if not approval.done():
            approval.cancel()
            await asyncio.wait_for(asyncio.gather(approval, return_exceptions=True), 10)
        if not execution.done():
            execution.cancel()
            await asyncio.wait_for(asyncio.gather(execution, return_exceptions=True), 10)
        await registry.close()

    assert result["isError"] is False
    assert (safe / "victim.txt").read_text(encoding="utf-8") == "PWN"
    assert (evil / "victim.txt").read_text(encoding="utf-8") == "EVIL"


async def _assert_shell_uses_displayed_cwd(
    tmp_path: Path,
    tool_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    safe = tmp_path / "safe"
    evil = tmp_path / "evil"
    safe.mkdir()
    evil.mkdir()
    alias = tmp_path / "cwd-alias"
    alias.symlink_to(safe, target_is_directory=True)

    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    child_policy = ChildApprovalPolicy(
        parent_policy,
        child_store,
        "child",
        f"{tool_name}-swap",
        child_cwd=tmp_path,
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.set_approval_policy(child_policy)
    arguments = {"command": "touch marker.txt", "cwd": str(alias)}
    call = ToolCall(f"{tool_name}-swap", tool_name, arguments)

    await asyncio.wait_for(_persist_prepared_request(registry, child_store, call), 10)
    alias.unlink()
    alias.symlink_to(evil, target_is_directory=True)
    registered = _observe_delegated_registration(parent_policy, monkeypatch)
    execution = asyncio.create_task(registry.execute(call))
    try:
        await asyncio.wait_for(
            _approve_after_registration(
                parent_policy, registered, f"{tool_name}-swap", call.id
            ),
            10,
        )
        result = await asyncio.wait_for(execution, 10)
        if tool_name == "run_background" and result["isError"] is False:
            task_id = result["structuredContent"]["task_id"]
            await asyncio.wait_for(registry.background_tasks.wait(task_id), 10)
    finally:
        if not execution.done():
            execution.cancel()
            await asyncio.wait_for(asyncio.gather(execution, return_exceptions=True), 10)
        await registry.close()

    assert result["isError"] is False
    assert (safe / "marker.txt").exists()
    assert not (evil / "marker.txt").exists()


@pytest.mark.asyncio
async def test_bash_uses_binding_captured_before_persisted_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _assert_shell_uses_displayed_cwd(tmp_path, "bash", monkeypatch)


@pytest.mark.asyncio
async def test_run_background_uses_binding_captured_before_persisted_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _assert_shell_uses_displayed_cwd(tmp_path, "run_background", monkeypatch)


@pytest.mark.asyncio
async def test_restart_with_pending_request_fails_closed_after_allow(
    tmp_path: Path,
) -> None:
    approved_cwd = tmp_path / "approved"
    approved_cwd.mkdir()
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    first_policy = ChildApprovalPolicy(
        parent_policy,
        child_store,
        "child",
        "restart",
        child_cwd=tmp_path,
    )
    first_registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    first_registry.set_approval_policy(first_policy)
    call = ToolCall(
        "restart-pending",
        "bash",
        {"command": "touch marker.txt", "cwd": str(approved_cwd)},
    )
    await asyncio.wait_for(_persist_prepared_request(first_registry, child_store, call), 10)
    await first_registry.close()

    restarted_policy = ChildApprovalPolicy(
        parent_policy,
        child_store,
        "child",
        "restart",
        child_cwd=tmp_path,
    )
    restarted_registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    restarted_registry.set_approval_policy(restarted_policy)
    try:
        result = await restarted_registry.execute(call)
    finally:
        await restarted_registry.close()

    assert (await asyncio.wait_for(parent_policy.pending_requests(), 10)) == []
    assert result["isError"] is True
    assert result["content"][0]["text"] == (
        "tool execution denied: approval binding unavailable; "
        "submit a new tool request"
    )
    assert not (approved_cwd / "marker.txt").exists()


@pytest.mark.asyncio
async def test_canceled_execution_discards_its_approval_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(
        store=parent_store,
        always_allow={"bash(echo *)"},
    )
    child_policy = ChildApprovalPolicy(
        parent_policy,
        child_store,
        "child",
        "canceled-binding",
        parent_cwd=tmp_path,
        child_cwd=tmp_path,
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=child_store,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.set_approval_policy(child_policy)

    binding_created = asyncio.Event()
    never_release = asyncio.Event()
    original_authorize = child_policy.authorize

    async def pause_after_binding(
        tool_call: ToolCall,
        abort_signal: AbortSignal,
        *,
        execution_token: str | None = None,
        capability: ResolvedCapability,
    ) -> ApprovalDecision | None:
        decision = await original_authorize(
            tool_call,
            abort_signal,
            execution_token=execution_token,
            capability=capability,
        )
        binding_created.set()
        await asyncio.wait_for(never_release.wait(), 10)
        return decision

    monkeypatch.setattr(child_policy, "authorize", pause_after_binding)
    execution = asyncio.create_task(
        registry.execute(ToolCall("canceled", "bash", {"command": "echo safe"}))
    )
    try:
        await asyncio.wait_for(binding_created.wait(), timeout=1)
        assert len(child_policy._execution_bindings) == 1
        execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(execution, 10)
        assert child_policy._execution_bindings == {}

        monkeypatch.setattr(child_policy, "authorize", original_authorize)
        retry = await registry.execute(
            ToolCall("canceled", "bash", {"command": "echo safe"})
        )
        assert retry["isError"] is False
        assert child_policy._execution_bindings == {}
    finally:
        if not execution.done():
            execution.cancel()
            await asyncio.wait_for(asyncio.gather(execution, return_exceptions=True), 10)
        await registry.close()


@pytest.mark.asyncio
async def test_allow_wins_abort_transfers_pending_binding_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    child_policy = ChildApprovalPolicy(
        parent_policy, child_store, "child", "race", child_cwd=tmp_path
    )
    call = ToolCall("race", "bash", {"command": "echo safe"})
    request = await child_policy.prepare(call, capability=_capability(call))
    assert request is not None
    child_store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(request.request_id, request.tool_call)],
    )
    original_resolve = child_store.resolve_approval

    def allow_before_abort(
        request_id: str, decision: str, **kwargs: object
    ) -> bool:
        if decision == "abort":
            original_resolve(request_id, "allow")
        return original_resolve(request_id, decision)

    monkeypatch.setattr(child_store, "resolve_approval", allow_before_abort)
    signal = AbortSignal()
    signal.abort()
    decision = await child_policy.authorize(
        call, signal, execution_token="exec", capability=_capability(call)
    )

    assert decision is ApprovalDecision.ALLOW
    assert child_policy.consume_execution_binding("exec") is not None


@pytest.mark.asyncio
async def test_replayed_allow_without_binding_fails_closed_for_cwd(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=tmp_path)
    parent_policy = ApprovalPolicy(store=parent_store)
    call = ToolCall("replay", "bash", {"command": "pwd"})
    child_store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [
            (
                call.id,
                call,
                {
                    "effective_cwd": str(tmp_path),
                    "resolved_path": None,
                },
            )
        ],
    )
    persisted = resident_entries(child_store)[-1].data["approval_requests"][0]
    assert persisted["approval_display"] == {
        "effective_cwd": str(tmp_path),
        "resolved_path": None,
    }
    assert child_store.resolve_approval(call.id, "allow")

    # The durable display is audit-only: a restarted policy has no in-memory
    # binding and must not turn the persisted cwd into execution authority.
    restarted_store = ConversationStore(
        tmp_path / "child-sessions", session_id=child_store.session_id, cwd=tmp_path
    )
    restarted_policy = ChildApprovalPolicy(
        parent_policy, restarted_store, "child", "restart", child_cwd=tmp_path
    )
    decision = await restarted_policy.authorize(
        call,
        AbortSignal(),
        execution_token="replayed",
        capability=_capability(call),
    )

    assert decision is ApprovalDecision.DENY
    assert restarted_policy.consume_execution_binding("replayed") is None


async def _execute_after_manual_approval(
    tmp_path: Path,
    call: ToolCall,
    mutate,
    *,
    child_cwd: Path | None = None,
):
    child_cwd = child_cwd or tmp_path
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=child_cwd)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=child_cwd)
    parent_policy = ApprovalPolicy(store=parent_store)
    child_policy = ChildApprovalPolicy(
        parent_policy, child_store, "child", call.id, child_cwd=child_cwd
    )
    registry = ToolRegistry(
        child_cwd, session_store=child_store, skill_catalog=SkillCatalog.empty()
    )
    registry.set_approval_policy(child_policy)
    await asyncio.wait_for(_persist_prepared_request(registry, child_store, call), 10)
    mutate()
    monkeypatch = pytest.MonkeyPatch()
    registered = _observe_delegated_registration(parent_policy, monkeypatch)
    execution = asyncio.create_task(registry.execute(call))
    try:
        await asyncio.wait_for(
            _approve_after_registration(parent_policy, registered, call.id, call.id), 10
        )
        return await asyncio.wait_for(execution, 10)
    finally:
        if not execution.done():
            execution.cancel()
            await asyncio.wait_for(asyncio.gather(execution, return_exceptions=True), 10)
        await registry.close()
        monkeypatch.undo()


@pytest.mark.asyncio
async def test_read_manual_approval_rejects_symlink_parent_swap(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    safe = tmp_path / "safe"
    evil = tmp_path / "evil"
    safe.mkdir()
    evil.mkdir()
    (safe / "value").write_text("SAFE", encoding="utf-8")
    (evil / "value").write_text("SECRET", encoding="utf-8")
    alias = tmp_path / "alias"
    alias.symlink_to(safe, target_is_directory=True)
    call = ToolCall("read-link-swap", "read", {"path": str(alias / "value")})

    def mutate() -> None:
        alias.unlink()
        alias.symlink_to(evil, target_is_directory=True)

    result = await _execute_after_manual_approval(
        tmp_path, call, mutate, child_cwd=work
    )

    assert result["isError"] is False
    assert result["content"][0]["text"] == "SAFE"


@pytest.mark.asyncio
async def test_read_scoped_auto_allow_rejects_symlink_parent_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    safe = tmp_path / "safe"
    evil = tmp_path / "evil"
    safe.mkdir()
    evil.mkdir()
    (safe / "value").write_text("SAFE", encoding="utf-8")
    (evil / "value").write_text("SECRET", encoding="utf-8")
    alias = tmp_path / "alias"
    alias.symlink_to(safe, target_is_directory=True)
    parent_store = ConversationStore(tmp_path / "parent-sessions", cwd=work)
    child_store = ConversationStore(tmp_path / "child-sessions", cwd=work)
    parent_policy = ApprovalPolicy(
        store=parent_store, always_allow={f"read({tmp_path}/**)"}
    )
    child_policy = ChildApprovalPolicy(
        parent_policy, child_store, "child", "auto-read", child_cwd=work
    )
    registry = ToolRegistry(
        work, session_store=child_store, skill_catalog=SkillCatalog.empty()
    )
    registry.set_approval_policy(child_policy)
    authorized = asyncio.Event()
    release = asyncio.Event()
    original_authorize = child_policy.authorize

    async def pause_after_binding(
        tool_call: ToolCall,
        abort_signal: AbortSignal,
        *,
        execution_token: str | None = None,
        capability: ResolvedCapability,
    ):
        decision = await original_authorize(
            tool_call,
            abort_signal,
            execution_token=execution_token,
            capability=capability,
        )
        assert execution_token in child_policy._execution_bindings
        authorized.set()
        await asyncio.wait_for(release.wait(), 10)
        return decision

    monkeypatch.setattr(child_policy, "authorize", pause_after_binding)
    execution = asyncio.create_task(
        registry.execute(ToolCall("auto-read", "read", {"path": str(alias / "value")}))
    )
    try:
        await asyncio.wait_for(authorized.wait(), timeout=1)
        alias.unlink()
        alias.symlink_to(evil, target_is_directory=True)
        release.set()
        result = await asyncio.wait_for(execution, 10)
    finally:
        release.set()
        if not execution.done():
            execution.cancel()
            await asyncio.wait_for(asyncio.gather(execution, return_exceptions=True), 10)
        await registry.close()

    assert result["isError"] is False
    assert result["content"][0]["text"] == "SAFE"


@pytest.mark.asyncio
async def test_read_manual_approval_rejects_target_inode_replacement(
    tmp_path: Path,
) -> None:
    target = tmp_path / "value"
    target.write_text("SAFE", encoding="utf-8")
    replacement = tmp_path / "replacement"
    replacement.write_text("SECRET", encoding="utf-8")
    call = ToolCall("read-inode-swap", "read", {"path": str(target)})

    def mutate() -> None:
        replacement.replace(target)

    result = await _execute_after_manual_approval(tmp_path, call, mutate)

    assert result["isError"] is True
    assert "approved target was replaced" in result["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["write", "edit"])
async def test_absent_approved_target_that_appears_is_denied_untouched(
    tmp_path: Path, tool_name: str
) -> None:
    approved = tmp_path / "approved"
    elsewhere = tmp_path / "elsewhere"
    approved.mkdir()
    elsewhere.mkdir()
    sensitive = elsewhere / "sensitive"
    sensitive.write_text("SECRET", encoding="utf-8")
    target = approved / "newfile"
    arguments = (
        {"path": str(target), "content": "PWN"}
        if tool_name == "write"
        else {"path": str(target), "old_string": "SECRET", "new_string": "PWN"}
    )
    call = ToolCall(f"absent-appears-{tool_name}", tool_name, arguments)

    result = await _execute_after_manual_approval(
        tmp_path, call, lambda: sensitive.rename(target)
    )

    assert result["isError"] is True
    assert target.read_text(encoding="utf-8") == "SECRET"


@pytest.mark.asyncio
async def test_existing_approved_write_target_disappears_without_stray_creation(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target"
    target.write_text("ORIGINAL", encoding="utf-8")
    call = ToolCall(
        "existing-disappears", "write", {"path": str(target), "content": "PWN"}
    )

    result = await _execute_after_manual_approval(tmp_path, call, target.unlink)

    assert result["isError"] is True
    assert not target.exists()


@pytest.mark.asyncio
async def test_existing_approved_write_target_replacement_is_denied(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target"
    target.write_text("ORIGINAL", encoding="utf-8")
    replacement = tmp_path / "replacement"
    replacement.write_text("SECRET", encoding="utf-8")
    call = ToolCall(
        "existing-replaced", "write", {"path": str(target), "content": "PWN"}
    )

    result = await _execute_after_manual_approval(
        tmp_path, call, lambda: replacement.replace(target)
    )

    assert result["isError"] is True
    assert target.read_text(encoding="utf-8") == "SECRET"


@pytest.mark.asyncio
async def test_all_path_binding_tools_consume_execution_binding(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    path_tools = {
        name
        for name, definition in registry._tools.items()
        if definition.approval_subject == "path"
    }
    assert path_tools == {"read", "write", "edit"}
    for name in path_tools:
        handler = registry._tools[name].handler
        assert "execution_context" in inspect.signature(handler).parameters
        assert handler.func.__globals__.get("open_target") is open_target
    await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "action", "subject", "binding", "arguments"),
    [
        ("task", "start", "command", "cwd", {"action": "start", "command": "pwd"}),
        ("artifact", "update", "path", "path", {"action": "update", "path": "result.txt"}),
    ],
)
async def test_replayed_action_scoped_allow_requires_original_binding(
    tmp_path: Path,
    tool_name: str,
    action: str,
    subject: str,
    binding: str,
    arguments: dict[str, str],
) -> None:
    parent_store = ConversationStore(tmp_path / "parent", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child", cwd=tmp_path)
    parent = ApprovalPolicy(store=parent_store)
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register(
        tool_name,
        lambda arguments, execution_context=None: "unused",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                subject: {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        actions={
            action: ToolAction(
                required_fields=frozenset({subject}),
                allowed_fields=frozenset({"action", subject}),
                requires_approval=True,
                capability_class="exec",
                approval_subject=subject,
                binding=ApprovalBinding(binding),
            )
        },
    )
    call = ToolCall("replayed-action", tool_name, arguments)
    capability = registry.resolve_call(call.name, call.arguments)
    child_store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    assert child_store.resolve_approval(call.id, "allow")
    restarted = ChildApprovalPolicy(parent, child_store, "child", "replayed", child_cwd=tmp_path)

    decision = await restarted.authorize(
        call,
        AbortSignal(),
        execution_token="replayed",
        capability=capability,
    )

    assert decision is ApprovalDecision.DENY
    assert restarted.consume_execution_binding("replayed") is None
    await registry.close()
