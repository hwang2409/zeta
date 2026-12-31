import asyncio
import inspect
import os
from io import StringIO
from pathlib import Path
from threading import Event, get_ident

import pytest
from rich.console import Console

from tests.support.branch_reads import resident_entries
from zeta.core import approval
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
from zeta.tools._shared.sandbox import open_search_root, open_target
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


@pytest.mark.parametrize("top_level", [True, False])
@pytest.mark.parametrize("tool_name", ["read", "write", "edit"])
@pytest.mark.parametrize("alias_kind", ["parent", "target"])
def test_path_approval_display_is_canonical_binding_target(
    tmp_path: Path,
    tool_name: str,
    top_level: bool,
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
    decide = parent._decide_path
    capture = approval._bind_approved_path

    def observe_decision(*args, **kwargs):
        threads["decision"] = get_ident()
        return decide(*args, **kwargs)

    def observe_capture(*args, **kwargs):
        threads["capture"] = get_ident()
        return capture(*args, **kwargs)

    # test-contract: seam compare filesystem decision and capture worker threads
    monkeypatch.setattr(parent, "_decide_path", observe_decision)
    # test-contract: seam verify capture happens off the event loop
    monkeypatch.setattr(approval, "_bind_approved_path", observe_capture)
    call = ToolCall(
        f"{tool_name}-{alias_kind}",
        tool_name,
        {"path": str(requested)},
    )
    policy = parent if top_level else child
    try:
        request = asyncio.run(policy.prepare(call, capability=_capability(call)))
    finally:
        child.child_store.close()
        parent.store.close()

    assert request is not None
    assert request.resolved_path == str(canonical)
    output = StringIO()
    Console(file=output, force_terminal=False, width=300).print(
        render_approval_card(
            tool_name,
            call.arguments,
            execution_display=(request.effective_cwd, request.resolved_path),
            session_cwd=str(tmp_path),
        )
    )
    assert f"resolved_path={canonical}" in output.getvalue()
    assert threads["decision"] != loop_thread
    assert threads["capture"] != loop_thread


_LONG_PATH = "src/app/services/billing/invoices/2026/december/reconciliation/report_generator.py"


@pytest.mark.parametrize(
    ("tool", "arguments", "execution", "shown"),
    [
        ("read", {"path": "notes.txt"}, (None, "/work/notes.txt"), ["path=notes.txt"]),
        ("read", {"path": "/work/src/a.py"}, (None, "/work/src/a.py"), ["path=/work/src/a.py"]),
        (
            "write",
            {"content": "x = 1\n" * 200, "path": _LONG_PATH},
            (None, f"/work/{_LONG_PATH}"),
            [f"path={_LONG_PATH}"],
        ),
        ("read", {"path": "notes.txt"}, (None, "/private/work/notes.txt"), ["path=notes.txt", "resolved_path=/private/work/notes.txt"]),
        ("read", {"path": "link/a.py"}, (None, "/work/real/a.py"), ["path=link/a.py", "resolved_path=/work/real/a.py"]),
        ("read", {"path": "src/../a.py"}, (None, "/work/a.py"), ["path=src/../a.py", "resolved_path=/work/a.py"]),
        ("read", {"path": "../other/a.py"}, (None, "/other/a.py"), ["path=../other/a.py", "resolved_path=/other/a.py"]),
        ("read", {"path": "/etc/hosts"}, (None, "/etc/hosts"), ["path=/etc/hosts", "resolved_path=/etc/hosts"]),
        ("read", {"path": "/workshop/a.py"}, (None, "/workshop/a.py"), ["path=/workshop/a.py", "resolved_path=/workshop/a.py"]),
        (
            "read",
            {"path": "ok.txt\nresolved_path=/etc/passwd"},
            (None, "/work/ok.txt\nresolved_path=/etc/passwd"),
            ["path=ok.txt\\nresolved_path=/etc/passwd"],
        ),
        (
            "read",
            {"path": "a\r\nresolved_path=/etc/passwd"},
            (None, "/private/work/a\r\nresolved_path=/etc/passwd"),
            ["path=a resolved_path=/etc/passwd", "resolved_path=/private/work/a\\r\\nresolved_path=/etc/passwd"],
        ),
        ("bash", {"command": "pwd"}, ("/work", None), []),
        ("bash", {"command": "pwd"}, ("/work/nested", None), ["cwd=/work/nested"]),
    ],
)
def test_approval_card_hides_execution_lines_only_when_they_repeat_the_request(
    tool: str,
    arguments: dict[str, object],
    execution: tuple[str | None, str | None],
    shown: list[str],
) -> None:
    output = StringIO()
    Console(file=output, force_terminal=False, width=100).print(
        render_approval_card(
            tool,
            arguments,
            key="approval-1",
            execution_display=execution,
            session_cwd="/work",
        )
    )
    lines = [line.strip("│ ") for line in output.getvalue().splitlines()]
    assert [
        line for line in lines if line.startswith(("path=", "cwd=", "resolved_path="))
    ] == shown, "the card must show the full target, and the resolved path or cwd when they differ"
    assert "y approve · n deny · /always (this tool, any arguments, this session) · /permissions" in lines


def test_edit_approval_shows_the_change_as_a_diff_old_before_new() -> None:
    arguments = {"path": "notes.txt", "old_string": "line 1\nline 2\n", "new_string": "LINE 1\nLINE 2\n"}
    output = StringIO()
    Console(file=output, force_terminal=False, width=100).print(
        render_approval_card(
            "edit", arguments, key="approval-1", execution_display=(None, None), session_cwd="/work"
        )
    )
    lines = [line.strip("│ ") for line in output.getvalue().splitlines()]
    change = ["-line 1", "-line 2", "+LINE 1", "+LINE 2"]
    assert [line for line in lines if line in change] == change, "the user approves the change: old, then new"
    assert not any("old_string=" in line or "new_string=" in line for line in lines)


def test_edit_approval_of_a_long_replace_still_shows_the_new_text() -> None:
    old = "".join(f"def f{n}(): pass\n" for n in range(20))
    new = "".join(f"import os  # {n}\n" for n in range(20))
    arguments = {"path": "a.py", "old_string": old, "new_string": new}
    output = StringIO()
    Console(file=output, force_terminal=False, width=100).print(
        render_approval_card("edit", arguments, key="approval-1", execution_display=(None, None))
    )
    lines = [line.strip("│ ") for line in output.getvalue().splitlines()]
    assert "-def f0(): pass" in lines
    assert "+import os  # 0" in lines, "the user approves text that the card must show"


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
    assert request.effective_cwd == str(sensitive)


def test_parent_and_child_abort_interfaces_match_protocol() -> None:
    expected = inspect.signature(ApprovalAbortPolicy.abort_or_winner)
    assert inspect.signature(ApprovalPolicy.abort_or_winner) == expected
    assert inspect.signature(ChildApprovalPolicy.abort_or_winner) == expected


class _RecordingServeApprovalControl:
    def __init__(self) -> None:
        self.aborts: list[tuple[str, str | None, str]] = []
        self.cleanups: list[str] = []

    def request_approval_abort_gate(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> asyncio.Future[dict[str, str]]:
        self.aborts.append((request_id, child_instance_id, reason))
        future = asyncio.get_running_loop().create_future()
        future.set_result({"decision": "abort", "reason": reason})
        return future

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
        **kwargs,
    ):
        decision = await original_authorize(
            tool_call,
            abort_signal,
            execution_token=execution_token,
            capability=capability,
            **kwargs,
        )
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
async def test_all_path_binding_tools_consume_execution_binding(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    path_tools = {
        name
        for name, definition in registry._tools.items()
        if definition.approval_subject == "path"
    }
    assert path_tools == {"read", "write", "edit", "search"}
    for name in path_tools:
        handler = registry._tools[name].handler
        assert "execution_context" in inspect.signature(handler).parameters
        opener = open_search_root if name == "search" else open_target
        assert handler.func.__globals__.get(opener.__name__) is opener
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


@pytest.mark.asyncio
async def test_top_level_scoped_write_refuses_replaced_directory(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    safe = tmp_path / "proj" / "safe"
    safe.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = safe / "victim"
    victim.write_text("approved", encoding="utf-8")
    outside_victim = outside / "victim"
    outside_victim.write_text("untouched", encoding="utf-8")

    def before_execution(_name: str, _arguments: dict[str, object]) -> bool:
        safe.rename(safe.with_name("original"))
        safe.symlink_to(outside, target_is_directory=True)
        return True

    with ConversationStore(tmp_path / "sessions", cwd=work) as store:
        policy = ApprovalPolicy(store=store, always_allow={f"write({victim})"})
        registry = ToolRegistry(
            work, session_store=store, approval_policy=policy,
            pre_execute_hook=before_execution, skill_catalog=SkillCatalog.empty(),
        )
        try:
            result = await registry.execute(ToolCall(
                "write", "write", {"path": str(victim), "content": "new content"},
            ))
            assert result["isError"] is True, "execution must refuse the replaced directory"
            assert "approved canonical root was replaced" in result["content"][0]["text"]
            assert outside_victim.read_text(encoding="utf-8") == "untouched"
            assert (safe.with_name("original") / "victim").read_text(encoding="utf-8") == "approved"
        finally:
            await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True], ids=["foreground", "delegated"])
@pytest.mark.parametrize(
    "case", [
        "manual", "scoped", "cancel_prepare_read", "cancel_execute_read", "cancel_worker",
        "cancel_slot", "cancel_wait", "persist_failure", "register_failure", "publish_failure",
        "restart", "duplicate_same", "duplicate_different", "capture_failure",
    ],
)
async def test_approval_binding_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delegated: bool, case: str,
) -> None:
    if case == "register_failure" and not delegated:
        pytest.skip("foreground approvals do not register with a parent")
    original, alternate, alias = (tmp_path / name for name in ("original", "alternate", "alias"))
    original.write_text("first", encoding="utf-8")
    alternate.write_text("second", encoding="utf-8")
    alias.symlink_to(original)
    call = ToolCall("same-id", "write", {"path": str(alias), "content": "written"})
    changed_call = ToolCall(call.id, "write", {"path": str(alternate), "content": "unexpected"})
    key = ("child", call.id) if delegated else call.id
    started = asyncio.Event()
    events: list[str] = []

    def lifecycle(event: str) -> None:
        if not event.startswith("approval_"):
            return
        events.append(event)
        if event == "approval_start":
            started.set()
            if case == "publish_failure":
                raise RuntimeError("publish fault")

    with (
        ConversationStore(tmp_path / "parent", session_id="parent", cwd=tmp_path) as parent_store,
        ConversationStore(tmp_path / "child", session_id="child", cwd=tmp_path) as child_store,
    ):
        store = child_store if delegated else parent_store

        def make_registry() -> tuple[ApprovalPolicy, ToolRegistry]:
            root = ApprovalPolicy(
                store=parent_store, always_allow={f"write({original})"} if case == "scoped" else (),
            )
            policy = ChildApprovalPolicy(root, store, "child", "child") if delegated else root
            registry = ToolRegistry(tmp_path, session_store=store, skill_catalog=SkillCatalog.empty())
            registry.set_approval_policy(policy)
            return root, registry

        root, registry = make_registry()
        task: asyncio.Task | None = None
        worker_release = Event()
        try:
            if case == "restart":
                await _persist_prepared_request(registry, store, call)
                await registry.close()
                root, registry = make_registry()
                assert store.resolve_approval(call.id, "allow")
                result = await registry.execute(call, _lifecycle_sink=lifecycle)
                assert result["isError"] is True
                assert "submit a new tool request" in result["content"][0]["text"]
                assert not events
            elif case in {"cancel_prepare_read", "cancel_execute_read", "cancel_worker", "cancel_slot"}:
                entered = asyncio.Event()
                loop = asyncio.get_running_loop()
                capture = approval._bind_approved_path

                async def pause(*_args, **_kwargs):
                    entered.set()
                    await asyncio.wait_for(asyncio.Event().wait(), 10)

                def pause_capture(target: str):
                    loop.call_soon_threadsafe(entered.set)
                    assert worker_release.wait(10)
                    return capture(target)

                # test-contract: fault injection at the store, worker, and slot awaits
                with monkeypatch.context() as patch:
                    if case in {"cancel_prepare_read", "cancel_execute_read"}:
                        patch.setattr(store, "approval_state", pause)
                        patch.setattr(store, "approval_state_fresh", pause)
                    elif case == "cancel_worker":
                        # test-contract: seam hold the filesystem worker to cancel its caller
                        patch.setattr(approval, "_bind_approved_path", pause_capture)
                    else:
                        root.bind_serve_control(_RecordingServeApprovalControl())
                        patch.setattr(root._approval_slots, "acquire", pause)
                    operation = (registry.execute(call, _lifecycle_sink=lifecycle)
                                 if case in {"cancel_execute_read", "cancel_slot"}
                                 else registry.prepare_approval(call))
                    task = asyncio.create_task(operation)
                    await asyncio.wait_for(entered.wait(), 10)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 10)
                    worker_release.set()
                assert not events
                assert await root.pending_requests() == []
                alias.unlink()
                alias.symlink_to(alternate)
                retry = await registry.prepare_approval(call)
                assert retry is not None and retry.resolved_path == str(alternate)
                await registry.abort_approval(call)
            elif case in {"persist_failure", "register_failure", "publish_failure", "capture_failure"}:
                def fail(*_args, **_kwargs):
                    raise RuntimeError("publish fault")

                # test-contract: fail a publication adapter without changing the caller
                with monkeypatch.context() as patch:
                    if case == "persist_failure":
                        patch.setattr(store, "append_message_with_approval_requests_async", fail)
                    elif case == "register_failure":
                        register = root.register_delegated

                        def fail_after_registration(*args, **kwargs):
                            register(*args, **kwargs)
                            fail()

                        patch.setattr(root, "register_delegated", fail_after_registration)
                    elif case == "capture_failure":
                        # test-contract: seam fail capture without varying pathname behavior by platform
                        patch.setattr(approval, "_bind_approved_path", lambda _path: None)
                        assert await registry.prepare_approval(call) is None
                    result = await registry.execute(call, _lifecycle_sink=lifecycle)
                assert result["isError"] is True
                assert ("path cannot be resolved" if case == "capture_failure" else "publish fault"
                        ) in result["content"][0]["text"]
                assert events == (["approval_start", "approval_end"] if case == "publish_failure" else [])
                assert await root.pending_requests() == []
                assert not store.resolve_approval(call.id, "allow")
            elif case == "scoped":
                assert await registry.prepare_approval(call) is None
                alias.unlink()
                alias.symlink_to(alternate)
                assert not (await registry.execute(call, _lifecycle_sink=lifecycle))["isError"]
                assert not events
            else:
                prepared = await registry.prepare_approval(call)
                assert prepared is not None and prepared.resolved_path == str(original)
                alias.unlink()
                alias.symlink_to(alternate)
                if case == "duplicate_same":
                    assert await registry.prepare_approval(call) == prepared
                elif case == "duplicate_different":
                    with pytest.raises(ValueError, match="tool call mismatch"):
                        await registry.prepare_approval(changed_call)
                task = asyncio.create_task(registry.execute(call, _lifecycle_sink=lifecycle))
                await asyncio.wait_for(started.wait(), 10)
                assert [request.key for request in await root.pending_requests()] == [key]
                if case == "duplicate_same":
                    duplicate = await registry.execute(call)
                    assert "already claimed" in duplicate["content"][0]["text"]
                elif case == "duplicate_different":
                    duplicate = await registry.execute(changed_call)
                    assert "tool call mismatch" in duplicate["content"][0]["text"]
                if case == "cancel_wait":
                    await registry.abort_approval(call)
                else:
                    assert root.approve(key)
                result = await asyncio.wait_for(task, 10)
                assert result["isError"] is (case == "cancel_wait")
                assert events == ["approval_start", "approval_end"]
                assert await root.pending_requests() == []
                assert (await asyncio.wait_for(registry.execute(call), 10))["isError"] is True
            assert alternate.read_text(encoding="utf-8") == "second"
            expected = "written" if case in {"manual", "scoped", "duplicate_same", "duplicate_different"} else "first"
            assert original.read_text(encoding="utf-8") == expected
        finally:
            worker_release.set()
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
            await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True], ids=["foreground", "delegated"])
@pytest.mark.parametrize("case", [
    "two_edits", "write_then_edit", "two_writes", "final_symlink", "final_hardlink",
    "hardlink_read", "parent_symlink", "restricted_scoped", "restricted_manual",
    "restricted_spill", "restricted_spill_symlink_home",
])
async def test_approved_file_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delegated: bool, case: str,
) -> None:
    cwd = tmp_path / "cwd"
    safe = cwd / "safe"
    safe.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_target = outside / "target"
    outside_target.write_text("outside", encoding="utf-8")
    restricted = case.startswith("restricted_")
    target = outside_target if case == "restricted_scoped" else (
        outside / "new" if restricted else safe / "target"
    )
    path = str(target)

    if case == "two_edits":
        target.write_text("first second", encoding="utf-8")
        calls = [
            ToolCall(str(i), "edit", {"path": path, "old_string": text, "new_string": text.upper()})
            for i, text in enumerate(("first", "second"))
        ]
        expected = "FIRST SECOND"
    elif case in {"write_then_edit", "two_writes"}:
        calls = [ToolCall("write", "write", {"path": path, "content": "first"})]
        if case == "write_then_edit":
            calls.append(ToolCall("edit", "edit", {
                "path": path, "old_string": "first", "new_string": "second",
            }))
        else:
            calls.append(ToolCall("overwrite", "write", {"path": path, "content": "second"}))
        expected = "second"
    elif case in {"restricted_manual", "final_hardlink"}:
        if case == "final_hardlink":
            target.write_text("inside", encoding="utf-8")
        calls = [ToolCall("write", "write", {"path": path, "content": "new"})]
        expected = None
    else:
        if not restricted:
            target.write_text("inside", encoding="utf-8")
        if case == "hardlink_read":
            os.link(target, cwd / "same-inode")
        calls = [ToolCall("read", "read", {"path": path})]
        expected = None

    store_home = tmp_path
    if case == "restricted_spill_symlink_home":
        real_home = tmp_path / "home"
        real_home.mkdir(mode=0o700)
        linked_home = tmp_path / "linked-home"
        linked_home.symlink_to(real_home, target_is_directory=True)
        monkeypatch.setenv("ZETA_HOME", str(linked_home))
        store_home = real_home / "sessions"

    with (
        ConversationStore(store_home / "parent", cwd=cwd) as parent_store,
        ConversationStore(store_home / "child", cwd=cwd) as child_store,
    ):
        store = child_store if delegated else parent_store
        root = ApprovalPolicy(
            store=parent_store, always_allow={f"read({path})"} if case == "restricted_scoped" else (),
        )
        policy = ChildApprovalPolicy(root, store, "child", "child") if delegated else root
        registry = ToolRegistry(
            cwd, session_store=store, skill_catalog=SkillCatalog.empty(),
            tool_deny=("bash",) if restricted else (),
        )
        registry.set_approval_policy(policy)
        try:
            if case in {"restricted_spill", "restricted_spill_symlink_home"}:
                spill = registry.spills.write_text("read", "large-output", 0, "spilled output")
                assert not spill.is_relative_to(cwd)
                calls = [
                    ToolCall("spill", "read", {"path": str(spill)}),
                    ToolCall("outside", "read", {"path": str(outside_target)}),
                ]
            requests = []
            for call in calls:
                request = await asyncio.wait_for(registry.prepare_approval(call), 10)
                if case == "restricted_scoped":
                    assert request is None
                else:
                    assert request is not None
                    requests.append(request.audit_record())
            if requests:
                store.append_message_with_approval_requests(
                    Message(MessageRole.ASSISTANT, [ToolUseContent(call) for call in calls]),
                    requests,
                )
                for call in calls:
                    assert store.resolve_approval(call.id, "allow")

            if case == "final_symlink":
                target.unlink()
                target.symlink_to(outside_target)
            elif case == "final_hardlink":
                target.unlink()
                os.link(outside_target, target)
            elif case == "parent_symlink":
                safe.rename(cwd / "original")
                safe.symlink_to(outside, target_is_directory=True)

            refusal = {
                "final_symlink": "without following symlinks",
                "final_hardlink": "multiple hard links",
                "parent_symlink": "canonical root was replaced",
                "restricted_scoped": "path escaped session cwd",
                "restricted_manual": "path escaped session cwd",
            }.get(case)
            for call in calls:
                result = await asyncio.wait_for(registry.execute(call), 10)
                error = "path escaped session cwd" if call.id == "outside" else refusal
                assert result["isError"] is (error is not None), result
                if error is not None:
                    assert error in result["content"][0]["text"]
                elif call.id == "spill":
                    assert result["content"][0]["text"] == "spilled output"
                elif case == "hardlink_read":
                    assert result["content"][0]["text"] == "inside"
            if expected is not None:
                assert target.read_text(encoding="utf-8") == expected
            elif case == "restricted_manual":
                assert not target.exists()
            assert outside_target.read_text(encoding="utf-8") == "outside"
        finally:
            await registry.close()


def test_named_approval_card_keeps_any_arguments_warning_on_one_line() -> None:
    output = StringIO()
    Console(file=output, force_terminal=False, width=200).print(
        render_approval_card(
            "read", {"path": "a"}, key="approval-2", shortcut=False, execution_display=(None, None)
        )
    )
    lines = [line.strip("│ ") for line in output.getvalue().splitlines()]
    assert (
        "/approve approval-2 · /always approval-2 (this tool, any arguments, this session)"
        " · /deny approval-2 · /permissions"
    ) in lines
