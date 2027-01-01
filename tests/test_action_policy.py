from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.branch_reads import resident_entries
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.config.settings import load_settings
from zeta.config.tool_policy import ToolPolicy, parse_tool_selector
from zeta.core.approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalRule,
    ApprovedCwdExecution,
    parse_approval_rule,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.providers.anthropic import build_request_payload
from zeta.providers.codex import build_responses_payload
from zeta.providers.ollama import _tools as ollama_tools
from zeta.runtime.loop import AgentLoop
from zeta.server.approval_lifecycle import approval_display_fields
from zeta.skills import SkillCatalog
from zeta.tools._action_metadata import ResolvedCapability
from zeta.tools.agent.approval import ChildApprovalPolicy
from zeta.tools.registry import ApprovalBinding, ToolAction, ToolRegistry


def _actions() -> dict[str, ToolAction]:
    return {
        "start": ToolAction(
            required_fields=frozenset({"command"}),
            allowed_fields=frozenset({"action", "command"}),
            requires_approval=True,
            capability_class="exec",
            approval_subject="command",
            binding=ApprovalBinding.CWD,
        ),
        "output": ToolAction(
            required_fields=frozenset({"task_id"}),
            allowed_fields=frozenset({"action", "task_id"}),
            requires_approval=False,
            capability_class="read",
        ),
        "kill": ToolAction(
            required_fields=frozenset({"task_id"}),
            allowed_fields=frozenset({"action", "task_id"}),
            requires_approval=False,
            capability_class="exec",
        ),
    }


def _capability(
    tool: str,
    action: str | None = None,
    subject_value: object = None,
    *,
    subject_field: str | None = None,
    binding: ApprovalBinding = ApprovalBinding.NONE,
) -> ResolvedCapability:
    return ResolvedCapability(
        tool, action, True, subject_field, subject_value, binding, None
    )


def _registry(tmp_path: Path, **kwargs: object) -> ToolRegistry:
    tmp_path.mkdir(parents=True, exist_ok=True)
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        **kwargs,
    )
    registry.register(
        "task",
        lambda arguments, execution_context=None: arguments["action"],
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "command": {"type": "string"},
                "task_id": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        actions=_actions(),
    )
    return registry


@pytest.mark.parametrize(
    "rule",
    ["task(start )", "task()", "task(bogus x)", "task(output x)"],
)
def test_malformed_action_rule_rejected(tmp_path: Path, rule: str) -> None:
    try:
        policy = ApprovalPolicy(always_allow=(rule,), default="deny")
    except ValueError:
        return
    _registry(tmp_path, approval_policy=policy)
    assert policy.always_allow == frozenset()
    assert any("dropped rule" in notice for notice in policy.notices)


@pytest.mark.parametrize(
    "rule",
    ["task(start )", "task()", "task(bogus x)", "task(output x)"],
)
def test_malformed_action_rule_rejected_from_settings(
    tmp_path: Path, rule: str
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text(
        f'[approval]\nallow = ["{rule}"]\n', encoding="utf-8"
    )
    loaded = load_settings(home=home, project_dir=None)
    policy = ApprovalPolicy(always_allow=loaded.settings.approval_allow, default="deny")
    _registry(tmp_path / "registry", approval_policy=policy)

    assert policy.always_allow == frozenset()


def test_persisted_malformed_action_rule_is_rejected(tmp_path: Path) -> None:
    policy = ApprovalPolicy(default="deny")
    _registry(tmp_path, approval_policy=policy)

    with pytest.raises(ValueError, match="empty subject pattern"):
        policy.always_allow = ("task(start )",)

    assert policy.always_allow == frozenset()


@pytest.mark.asyncio
async def test_policy_authorizes_resolved_capability_only(tmp_path: Path) -> None:
    class SpyPolicy:
        restricted = True

        def allows_tool(self, name: str, actions=None) -> bool:
            return True

        def allows_call(self, capability: ResolvedCapability) -> bool:
            assert capability.tool == "task"
            assert capability.action == "output"
            assert capability.arguments == {"action": "output", "task_id": "1"}
            return True

    registry = _registry(tmp_path)
    registry.tool_policy = SpyPolicy()  # type: ignore[assignment]

    result = await registry.execute(
        ToolCall("call", "task", {"action": "output", "task_id": "1"})
    )

    assert not result["isError"]


_SCHEMA_DOCUMENTATION_KEYS = frozenset(
    {"$comment", "description", "example", "examples", "title"}
)
_SCHEMA_STRUCTURE_KEYS = frozenset({"items", "properties", "required", "type"})


def _without_schema_documentation(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: _without_schema_documentation(child)
            for key, child in value.items()
            if key not in _SCHEMA_DOCUMENTATION_KEYS
        }
    if isinstance(value, list):
        return [_without_schema_documentation(child) for child in value]
    return value


def _provider_schema_contract(schema: dict[str, object]) -> dict[str, object]:
    types: dict[str, object] = {}
    required: list[str] = []
    constraints: dict[str, object] = {}

    def visit(value: object, path: str) -> None:
        assert isinstance(value, dict), path
        types[path] = value.get("type", "unconstrained")
        for field in value.get("required", []):
            required.append(f"{path}.{field}" if path else field)
        for key, child in value.items():
            if key in _SCHEMA_DOCUMENTATION_KEYS | _SCHEMA_STRUCTURE_KEYS:
                continue
            constraint_path = f"{path}.{key}" if path else key
            constraints[constraint_path] = _without_schema_documentation(child)
        properties = value.get("properties", {})
        assert isinstance(properties, dict), path
        for field, child in properties.items():
            child_path = f"{path}.{field}" if path else field
            visit(child, child_path)
        if "items" in value:
            visit(value["items"], f"{path}[]")

    visit(schema, "")
    del types[""]
    return {
        "types": types,
        "required": sorted(required),
        "constraints": constraints,
    }


def _expected_provider_contract(
    types: str,
    required: str = "",
    constraints: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "types": dict(item.split("=", 1) for item in types.split()),
        "required": sorted(required.split()),
        "constraints": {"additionalProperties": False, **(constraints or {})},
    }


_EXPECTED_PROVIDER_TOOL_CONTRACTS = {
    name: _expected_provider_contract(*contract)
    for name, contract in {
        "agent": (
            (
                "agent_type=string background=boolean cwd=string description=string "
                "max_turns=integer model=string pin_provider=boolean preset=string prompt=string worktree=object "
                "worktree.base=string worktree.branch=string worktree.name=string"
            ),
            "description prompt worktree.base worktree.name",
            {
                "agent_type.enum": ["general", "explore", "plan", "run"],
                "worktree.additionalProperties": False,
                "preset.enum": ["general", "explore", "plan", "run"],
                "max_turns.minimum": 1,
                "model.minLength": 1,
                "model.maxLength": 256,
            },
        ),
        "agent_cancel": (
            "handle=string reason=string",
            "handle",
            {
                "handle.minLength": 1,
                "reason.enum": ["blocked", "no_longer_needed", "other", "superseded", "unspecified", "wrong_scope"],
            },
        ),
        "agent_output": (
            "handle=string limit=integer offset=integer",
            "handle",
            {"handle.minLength": 1, "limit.minimum": 1, "offset.minimum": 0},
        ),
        "agent_send": (
            "child_instance_id=string message=string",
            "child_instance_id message",
            {"child_instance_id.minLength": 1, "message.minLength": 1},
        ),
        "agent_status": (
            "handle=string limit=integer offset=integer",
            "",
            {"limit.minimum": 1, "offset.minimum": 0},
        ),
        "bash": (
            (
                "cmd=string command=string cwd=unconstrained max_output=integer "
                "timeout=number"
            ),
            "",
            {
                "cmd.minLength": 1,
                "command.minLength": 1,
                "max_output.maximum": 1048576,
                "max_output.minimum": 1,
                "timeout.exclusiveMinimum": 0,
                "timeout.maximum": 3600.0,
            },
        ),
        "edit": (
            (
                "edits=array edits[]=object edits[].new_string=string "
                "edits[].old_string=string files=array files[]=object "
                "files[].edits=array files[].edits[]=object "
                "files[].edits[].new_string=string files[].edits[].old_string=string "
                "files[].path=string new_string=string old_string=string "
                "path=string"
            ),
            (
                "edits[].new_string edits[].old_string files[].edits "
                "files[].edits[].new_string files[].edits[].old_string files[].path"
            ),
            {
                "edits.maxItems": 50,
                "edits.minItems": 1,
                "edits[].additionalProperties": False,
                "edits[].old_string.minLength": 1,
                "files.maxItems": 16,
                "files.minItems": 1,
                "files[].additionalProperties": False,
                "files[].edits.maxItems": 50,
                "files[].edits.minItems": 1,
                "files[].edits[].additionalProperties": False,
                "files[].edits[].old_string.minLength": 1,
                "files[].path.maxLength": 4096,
                "files[].path.minLength": 1,
                "path.maxLength": 4096,
                "path.minLength": 1,
            },
        ),
        "fetch": (
            "max_bytes=integer offset=integer url=string",
            "url",
            {
                "max_bytes.maximum": 104857600,
                "max_bytes.minimum": 1,
                "offset.minimum": 0,
                "url.minLength": 1,
            },
        ),
        "list_attention": (
            "list=string offset=integer",
            "",
            {"list.enum": ["action", "fyi"], "offset.minimum": 0},
        ),
        "generate_image": (
            "image=string prompt=string quality=string size=string",
            "prompt",
            {
                "additionalProperties": False,
                "image.minLength": 1,
                "prompt.minLength": 1,
                "quality.enum": ["auto", "low", "medium", "high"],
                "size.enum": ["auto", "1024x1024", "1536x1024", "1024x1536"],
            },
        ),
        "mcp_discover": (
            "action=string names=array names[]=string query=string server=string uri=string",
            "",
            {"action.enum": ["search", "activate", "resources", "read_resource"]},
        ),
        "project": (
            "action=string kind=string offset=integer",
            "",
            {"action.enum": ["inspect", "sessions"], "offset.minimum": 0},
        ),
        "read": (
            (
                "files=array files[]=object files[].path=string "
                "files[].ranges=array files[].ranges[]=array "
                "files[].ranges[][]=integer limit=integer numbered=boolean "
                "offset=integer path=string"
            ),
            "files[].path",
            {
                "files.maxItems": 16,
                "files.minItems": 1,
                "files[].additionalProperties": False,
                "files[].path.maxLength": 4096,
                "files[].path.minLength": 1,
                "files[].ranges.maxItems": 32,
                "files[].ranges.minItems": 1,
                "files[].ranges[].maxItems": 2,
                "files[].ranges[].minItems": 2,
                "files[].ranges[][].minimum": 1,
                "limit.minimum": 1,
                "offset.minimum": 0,
                "path.maxLength": 4096,
                "path.minLength": 1,
            },
        ),
        "recall_history": (
            (
                "max_chars=integer offset=integer query=string seq_end=integer "
                "seq_start=integer"
            ),
            "",
            {
                "max_chars.maximum": 20000,
                "max_chars.minimum": 1,
                "offset.minimum": 0,
                "seq_end.minimum": 1,
                "seq_start.minimum": 1,
            },
        ),
        "resolve_attention": (
            "attention_id=string decision=string",
            "attention_id decision",
        ),
        "run_background": (
            "command=string cwd=unconstrained max_output=integer timeout=number",
            "command",
            {
                "command.minLength": 1,
                "max_output.maximum": 1048576,
                "max_output.minimum": 4,
                "timeout.exclusiveMinimum": 0,
                "timeout.maximum": 3600,
            },
        ),
        "search": (
            "context=integer max=integer paths=array paths[]=string pattern=string",
            "pattern",
            {
                "context.maximum": 10,
                "context.minimum": 0,
                "max.maximum": 1000,
                "max.minimum": 1,
                "paths.maxItems": 16,
                "paths.minItems": 1,
                "paths[].maxLength": 4096,
                "paths[].minLength": 1,
                "pattern.maxLength": 4096,
                "pattern.minLength": 1,
            },
        ),
        "session_push": ("host=string", "host", {"host.minLength": 1}),
        "skill": ("name=string", "name", {"name.minLength": 1}),
        "task_input": (
            "data=string eof=boolean task_id=string",
            "task_id",
            {"task_id.minLength": 1},
        ),
        "task_kill": (
            "task_id=string",
            "task_id",
            {"task_id.minLength": 1},
        ),
        "task_output": (
            "since=integer task_id=string",
            "task_id",
            {"since.minimum": 0, "task_id.minLength": 1},
        ),
        "todo": (
            "items=array items[]=object items[].content=string items[].status=string",
            "items[].content items[].status",
            {
                "items[].additionalProperties": False,
                "items[].status.enum": [
                    "pending",
                    "in_progress",
                    "completed",
                    "canceled",
                ],
            },
        ),
        "websearch": (
            "max_results=integer query=string",
            "query",
            {"max_results.minimum": 1, "query.minLength": 1},
        ),
        "write": (
            "content=string create_parents=boolean path=string",
            "content path",
            {"path.minLength": 1},
        ),
    }.items()
}


def test_existing_tool_payloads_keep_semantic_provider_contracts(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    messages = [Message(MessageRole.USER, [TextContent("go")])]
    existing_schemas = [
        schema for schema in registry.schemas if schema["name"] != "request_attention"
    ]
    anthropic_payload = build_request_payload(
        messages,
        existing_schemas,
        model="claude-test",
        max_tokens=2048,
        thinking_budget=1024,
    )
    codex_payload = build_responses_payload(
        messages, existing_schemas, model="codex-test"
    )
    anthropic = anthropic_payload["tools"]
    codex = codex_payload["tools"]
    ollama = ollama_tools(existing_schemas)

    assert "tool_choice" not in anthropic_payload
    assert "parallel_tool_calls" not in anthropic_payload
    assert codex_payload["tool_choice"] == "auto"
    assert codex_payload["parallel_tool_calls"] is True

    assert all(
        set(tool) == {"name", "input_schema", "description"} for tool in anthropic[:-1]
    )
    assert set(anthropic[-1]) == {
        "name",
        "input_schema",
        "description",
        "cache_control",
    }
    assert anthropic[-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert all(isinstance(tool["description"], str) for tool in anthropic)
    assert all(
        tool["type"] == "function"
        and tool["strict"] is False
        and set(tool) == {"type", "name", "parameters", "strict", "description"}
        and isinstance(tool["description"], str)
        for tool in codex
    )
    assert all(
        tool["type"] == "function"
        and set(tool) == {"type", "function"}
        and set(tool["function"]) == {"name", "description", "parameters"}
        and isinstance(tool["function"]["description"], str)
        for tool in ollama
    )

    provider_contracts = {
        "anthropic": {
            tool["name"]: _provider_schema_contract(tool["input_schema"])
            for tool in anthropic
        },
        "codex": {
            tool["name"]: _provider_schema_contract(tool["parameters"])
            for tool in codex
        },
        "ollama": {
            tool["function"]["name"]: _provider_schema_contract(
                tool["function"]["parameters"]
            )
            for tool in ollama
        },
    }
    for provider, contract in provider_contracts.items():
        assert contract == _EXPECTED_PROVIDER_TOOL_CONTRACTS, provider


def test_capability_selector_parser_normalizes_bare_action_and_mcp_names() -> None:
    assert str(parse_tool_selector("agent")) == "agent"
    assert str(parse_tool_selector("agent(status)")) == "agent(status)"
    assert str(parse_tool_selector("remote__click")) == "remote__click"
    assert str(parse_tool_selector("remote__*")) == "remote__*"


@pytest.mark.parametrize(
    "selector", ["agent()", "agent(status|output)", "agent(status *)"]
)
def test_capability_selector_parser_rejects_invalid_action_forms(selector: str) -> None:
    with pytest.raises(ValueError, match="tool selector"):
        parse_tool_selector(selector)


def test_layered_allowlists_intersect_and_deny_wins_per_action() -> None:
    policy = ToolPolicy.create(
        ("task(start)", "task(output)"),
        ("task(kill)", "task(output)"),
        allow_layers=(("task",), ("task(output)", "task(kill)")),
    )

    assert not policy.allows_call(_capability("task", "start"))
    assert not policy.allows_call(_capability("task", "output"))
    assert not policy.allows_call(_capability("task", "kill"))

    allowed = ToolPolicy.create(
        allow_layers=(("task",), ("task(output)", "task(kill)")),
        deny=("task(kill)",),
    )
    assert allowed.allows_call(_capability("task", "output"))
    assert not allowed.allows_call(_capability("task", "start"))
    assert not allowed.allows_call(_capability("task", "kill"))


def test_schema_action_enum_is_filtered_and_tool_hidden_when_none_remain(
    tmp_path: Path,
) -> None:
    registry = _registry(tmp_path, tool_allow=("task(output)",))

    assert registry.schemas[0]["parameters"]["properties"]["action"]["enum"] == [
        "output"
    ]
    unrestricted_schema = _registry(tmp_path / "source").schemas[0]
    assert registry.allowed_schemas([unrestricted_schema])[0]["parameters"][
        "properties"
    ]["action"]["enum"] == ["output"]

    hidden = _registry(tmp_path / "hidden", tool_deny=("task",))
    assert hidden.schemas == []


@pytest.mark.asyncio
async def test_disallowed_and_hallucinated_actions_are_rejected_before_execution(
    tmp_path: Path,
) -> None:
    registry = _registry(tmp_path, tool_allow=("task(output)",))

    disallowed = await registry.execute(
        ToolCall("call-1", "task", {"action": "start", "command": "pytest"})
    )
    hallucinated = await registry.execute(
        ToolCall("call-2", "task", {"action": "dance", "task_id": "1"})
    )

    assert disallowed["structuredContent"]["error"]["kind"] == "tool_action_not_allowed"
    assert "task(start)" in disallowed["content"][0]["text"]
    assert hallucinated["structuredContent"]["error"]["kind"] == "invalid_tool_action"
    assert "unknown action 'dance'" in hallucinated["content"][0]["text"]


@pytest.mark.asyncio
async def test_per_action_fields_are_validated_before_handler(tmp_path: Path) -> None:
    registry = _registry(tmp_path)

    missing = await registry.execute(ToolCall("call-1", "task", {"action": "start"}))
    foreign = await registry.execute(
        ToolCall("call-2", "task", {"action": "output", "task_id": "1", "command": "x"})
    )

    assert "action=start requires command" in missing["content"][0]["text"]
    assert "action=output does not allow command" in foreign["content"][0]["text"]


def test_required_exact_capabilities_are_checked_by_action(tmp_path: Path) -> None:
    registry = _registry(
        tmp_path,
        tool_allow=("task(output)", "task(missing)"),
        required_tool_names=("task(output)", "task(missing)"),
    )

    assert registry.missing_required_tools == ("task(missing)",)


def test_approval_rule_is_resolved_against_action_metadata(tmp_path: Path) -> None:
    policy = ApprovalPolicy(
        always_allow={"task(start pytest*)", "task(output)"},
        always_ask={"task(start pytest -k slow*)"},
        always_deny={"task(start pytest --pdb*)"},
    )
    _registry(tmp_path, approval_policy=policy)

    assert (
        ApprovalRule("task", subject_pattern="pytest*", action="start")
        in policy.always_allow
    )
    assert ApprovalRule("task", action="output") in policy.always_allow
    assert (
        policy.decide(
            _capability(
                "task",
                "start",
                "pytest -q",
                subject_field="command",
                binding=ApprovalBinding.CWD,
            )
        )
        is ApprovalDecision.ALLOW
    )
    assert (
        policy.decide(
            _capability(
                "task",
                "start",
                "pytest -k slow_case",
                subject_field="command",
                binding=ApprovalBinding.CWD,
            )
        )
        is ApprovalDecision.ASK
    )
    assert (
        policy.decide(
            _capability(
                "task",
                "start",
                "pytest --pdb",
                subject_field="command",
                binding=ApprovalBinding.CWD,
            )
        )
        is ApprovalDecision.DENY
    )
    assert policy.decide(_capability("task", "output")) is ApprovalDecision.ALLOW


def test_old_no_action_approval_syntax_keeps_its_meaning() -> None:
    assert parse_approval_rule("bash(git status*)") == ApprovalRule(
        "bash", subject_pattern="git status*"
    )
    policy = ApprovalPolicy(always_allow={"bash(git status*)"})
    assert (
        policy.decide(
            _capability(
                "bash", subject_value="git status --short", subject_field="command"
            )
        )
        is ApprovalDecision.ALLOW
    )


def test_action_scoped_unreadable_subject_fails_closed(tmp_path: Path) -> None:
    deny = ApprovalPolicy(always_deny={"task(start rm *)"}, default="allow")
    ask = ApprovalPolicy(
        always_ask={"task(start git push*)"}, always_allow={"task(start)"}
    )
    _registry(tmp_path / "deny", approval_policy=deny)
    _registry(tmp_path / "ask", approval_policy=ask)
    unreadable = _capability(
        "task", "start", subject_field="command", binding=ApprovalBinding.CWD
    )

    assert deny.decide(unreadable) is ApprovalDecision.DENY
    assert ask.decide(unreadable) is ApprovalDecision.ASK


def test_approval_request_carries_resolved_action(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    policy = ApprovalPolicy(default="ask", store=store)
    registry = _registry(tmp_path, approval_policy=policy)

    request = asyncio.run(
        registry.prepare_approval(
            ToolCall("call-1", "task", {"action": "start", "command": "pytest"})
        )
    )

    assert request is not None
    assert (
        asyncio.run(
            registry.prepare_approval(
                ToolCall("call-2", "task", {"action": "output", "task_id": "1"})
            )
        )
        is None
    )
    assert request.action == "start"
    assert request.audit_facts() == {"action": "start"}
    assert request.audit_display() == {}
    assert request.always_allow_rule() == ApprovalRule("task", action="start")
    assert approval_display_fields(request) == {"approval_action": "start"}


@pytest.mark.asyncio
async def test_provider_turn_persists_approves_and_executes_action_call(
    tmp_path: Path,
) -> None:
    call = ToolCall("call-1", "task", {"action": "start", "command": "pytest"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    policy = ApprovalPolicy(default="ask")
    registry = _registry(tmp_path / "registry")
    executed: list[str] = []
    registry.register(
        "task",
        lambda arguments, execution_context=None: (
            executed.append(str(arguments["command"])) or "started"
        ),
        parameters=registry.definitions_by_name["task"].parameters,
        actions=_actions(),
    )
    loop = AgentLoop(
        backend,
        store,
        registry=registry,
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True,
    )
    events_task = asyncio.create_task(
        _collect_events(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    pending: list[ApprovalRequest] = []
    for _ in range(100):
        pending = (await asyncio.wait_for(policy.pending_requests(), 10))
        if pending:
            break
        await asyncio.sleep(0.01)
    assert pending == [ApprovalRequest(call.id, call, action="start")]
    approval_record = next(
        request
        for entry in resident_entries(store)
        for request in entry.data.get("approval_requests", [])
    )
    assert approval_record["approval_facts"] == {"action": "start"}
    assert policy.approve(call.id)
    await asyncio.wait_for(events_task, 10)
    assert executed == ["pytest"]


async def _collect_events(events):
    return [event async for event in events]


def test_resumed_subjectless_action_argument_uses_registry_capability(
    tmp_path: Path,
) -> None:
    call = ToolCall("call-1", "inbox", {"action": "send"})
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy = ApprovalPolicy(default="ask", store=store)
    registry_cwd = tmp_path / "registry"
    registry_cwd.mkdir()
    registry = ToolRegistry(
        registry_cwd,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        approval_policy=policy,
    )
    registry.register(
        "inbox",
        lambda arguments: "sent",
        parameters={
            "type": "object",
            "properties": {"action": {"type": "string"}},
            "required": ["action"],
        },
    )

    pending = asyncio.run(policy.pending_requests())
    assert pending == [ApprovalRequest(call.id, call, action=None)]
    assert policy.remember_allow(pending[0]) == ApprovalRule("inbox")
    assert policy.always_allow == {ApprovalRule("inbox")}
    assert policy.notices == ()


def test_child_action_approval_uses_resolved_capability(tmp_path: Path) -> None:
    parent = ApprovalPolicy(default="ask")
    _registry(tmp_path / "registry", approval_policy=parent)
    child_store = ConversationStore(tmp_path / "child", cwd=tmp_path)
    child = ChildApprovalPolicy(
        parent,
        child_store,
        "worker",
        "child-1",
        parent_cwd=tmp_path,
        child_cwd=tmp_path,
    )
    call = ToolCall("call-1", "task", {"command": "pytest"})
    capability = _capability(
        "task",
        "start",
        "pytest",
        subject_field="command",
        binding=ApprovalBinding.CWD,
    )

    request = asyncio.run(child.prepare(call, capability=capability))

    assert request is not None
    assert request.action == capability.action


@pytest.mark.asyncio
async def test_action_subject_child_cwd_binding_is_preserved(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    child = tmp_path / "child"
    parent.mkdir()
    child.mkdir()
    policy = ApprovalPolicy(always_allow={"task(start pytest*)"})
    _registry(tmp_path / "registry", approval_policy=policy)
    capability = _capability(
        "task",
        "start",
        "pytest -q",
        subject_field="command",
        binding=ApprovalBinding.CWD,
    )

    same = await policy.authorize_capability(
        ToolCall("same", "task", {}), capability,
        request_key=("child", "same"), rule_cwd=str(parent), target_cwd=lambda: str(parent),
    )
    other = await policy.authorize_capability(
        ToolCall("other", "task", {}), capability,
        request_key=("child", "other"), rule_cwd=str(parent), target_cwd=lambda: str(child),
    )

    assert same.decision is ApprovalDecision.ALLOW
    assert isinstance(same.execution, ApprovedCwdExecution)
    assert other.decision is ApprovalDecision.ASK
    assert isinstance(other.execution, ApprovedCwdExecution)


@pytest.mark.asyncio
async def test_action_path_subject_binds_child_target(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    child = tmp_path / "child"
    allowed = child / "allowed"
    parent.mkdir()
    allowed.mkdir(parents=True)
    policy = ApprovalPolicy(
        always_allow={ApprovalRule("artifact", f"{allowed}/*", "update")}
    )
    capability = _capability(
        "artifact",
        "update",
        "allowed/result.txt",
        subject_field="path",
        binding=ApprovalBinding.PATH,
    )

    authorization = await policy.authorize_capability(
        ToolCall("path", "artifact", {}), capability,
        request_key=("child", "path"), rule_cwd=str(parent), target_cwd=lambda: str(child),
    )

    assert authorization.decision is ApprovalDecision.ALLOW
    assert authorization.execution is not None
    assert authorization.execution.target == str(allowed / "result.txt")


def test_always_allow_scope_round_trips_to_current_action() -> None:
    request = ApprovalRequest(
        "call-1",
        ToolCall("call-1", "task", {"action": "start", "command": "pytest"}),
        action="start",
    )
    policy = ApprovalPolicy()
    policy.always_allow = policy.always_allow | {request.always_allow_rule()}

    assert policy.always_allow == {ApprovalRule("task", action="start")}


def test_registry_resolves_action_and_no_action_capabilities(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    action = registry.resolve_call("task", {"action": "start", "command": "pytest -q"})
    registry.register(
        "plain",
        lambda arguments: "ok",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
        },
        requires_approval=False,
        approval_subject="value",
    )
    plain = registry.resolve_call("plain", {"value": "item"})

    assert (
        action.tool,
        action.action,
        action.requires_approval,
        action.subject_field,
        action.subject_value,
        action.binding,
        action.capability_class,
    ) == (
        "task",
        "start",
        True,
        "command",
        "pytest -q",
        ApprovalBinding.CWD,
        "exec",
    )
    assert (
        plain.tool,
        plain.action,
        plain.requires_approval,
        plain.subject_field,
        plain.subject_value,
        plain.binding,
        plain.capability_class,
    ) == ("plain", None, False, "value", "item", ApprovalBinding.NONE, None)


def test_action_path_binding_requires_execution_context_handler(tmp_path: Path) -> None:
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    actions = {
        "update": ToolAction(
            required_fields=frozenset({"path"}),
            allowed_fields=frozenset({"action", "path"}),
            requires_approval=True,
            capability_class="write",
            approval_subject="path",
            binding=ApprovalBinding.PATH,
        )
    }
    with pytest.raises(ValueError, match="must accept execution_context"):
        registry.register(
            "artifact",
            lambda arguments: "side effect",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            actions=actions,
        )
