"""Guard direct key-set checks that can bypass the stored-format registry.

This heuristic detects common set comparisons, subtraction, and ``issubset`` calls.
It does not detect loops over keys, length checks, strict constructor arguments,
Pydantic ``extra=forbid``, or other spellings of unknown-key validation.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

_ALLOWED_REASONS = {
    "tool arguments",
    "settings",
    "rpc params",
    "model output",
    "in-memory value",
    "upgrade receipt",
}

# Each row is (module, function, reason). Persisted payloads must not be allowlisted.
_KEY_SET_CHECK_ALLOWLIST: tuple[tuple[str, str, str], ...] = (
    ("zeta.accounts.registry", "_registry_reference_index", "in-memory value"),
    ("zeta.acp.client", "_valid_envelope", "rpc params"),
    ("zeta.config.settings", "_strip_unsafe_project_keys", "settings"),
    ("zeta.config.settings", "_merge_tool_policy", "settings"),
    ("zeta.config.settings", "_validate", "settings"),
    ("zeta.config.settings", "_validated_inbox", "settings"),
    ("zeta.config.settings", "_validated_anthropic", "settings"),
    ("zeta.config.settings", "_validated_approval", "settings"),
    ("zeta.config.settings", "_validated_voice", "settings"),
    ("zeta.config.settings", "_validated_web", "settings"),
    ("zeta.config.settings", "_validated_sandbox", "settings"),
    ("zeta.config.settings", "_openai_endpoints", "settings"),
    ("zeta.config.settings", "_openai_endpoint", "settings"),
    ("zeta.config.settings", "_openai_model_override", "settings"),
    ("zeta.core.checkpoints.workspace", "_prune_stale_entries", "in-memory value"),
    ("zeta.core.delivery_tool_policy.__init__", "from_wire", "rpc params"),
    # operator-owned ~/.zeta/project-hooks.toml pins; zeta never writes it
    # hook stdout feedback: checked in memory, then stored only as harness_notice text
    ("zeta.core.hooks", "_feedback", "in-memory value"),
    ("zeta.core.hooks", "_trust_pins", "settings"),
    ("zeta.core.session_files", "copy_session_tree", "in-memory value"),
    ("zeta.core.transcript_recovery.__init__", "reconcile_pending", "in-memory value"),
    # The one decoder of the fleet.list address that fleet.send and fleet.brief params carry.
    ("zeta.fleet.provenance", "address_from_wire", "rpc params"),
    ("zeta.mcp.forms.__init__", "dispatch", "rpc params"),
    ("zeta.mcp.forms.schema", "form_answer", "in-memory value"),
    ("zeta.memory.entry_history", "set_memory_profile", "in-memory value"),
    ("zeta.memory.entry_reconciler", "_exact", "model output"),
    ("zeta.memory.entry_reconciler", "_parse", "model output"),
    ("zeta.memory.entry_sync", "merge_entry_states", "in-memory value"),
    ("zeta.memory.migration", "migrate_format_one", "in-memory value"),
    ("zeta.memory_migration_plan", "build_migration_plan", "in-memory value"),
    ("zeta.project_memory_history", "_validate_updates", "in-memory value"),
    ("zeta.project_memory_history", "_import_memory_locked", "in-memory value"),
    ("zeta.project_registry", "update_memory", "in-memory value"),
    ("zeta.core.store.notification_context.__init__", "parse", "rpc params"),
    ("zeta.protocol.host_context", "validate", "rpc params"),
    ("zeta.protocol.tool_batches", "repair_tool_batches", "in-memory value"),
    ("zeta.server.attention_forms", "attention_form", "rpc params"),
    ("zeta.server.connections", "read_child_run_history", "rpc params"),
    ("zeta.server.connections", "read_content", "rpc params"),
    ("zeta.server.handlers.resources.session_grants", "revoke", "rpc params"),
    ("zeta.server.handlers.history", "_validate_history_params", "rpc params"),
    ("zeta.server.handlers.projects", "_only", "rpc params"),
    ("zeta.server.handlers.resources.project_writes", "_memory_write", "rpc params"),
    ("zeta.server.handlers.registry", "child_run_events", "rpc params"),
    ("zeta.server.handlers.registry", "mcp_refresh_tools", "rpc params"),
    # The participant request is not persisted; the transaction derives metadata from it.
    ("zeta.server.handlers.registry", "set_settings", "rpc params"),
    ("zeta.server.host_commands.__init__", "parse", "rpc params"),
    ("zeta.server.handlers.project_state", "request", "rpc params"),
    ("zeta.server.read_catalog", "catalog", "rpc params"),
    ("zeta.server.read_home_state", "_page", "rpc params"),
    ("zeta.server.read_sessions", "_parse", "rpc params"),
    ("zeta.server.read_sessions", "read_session_groups", "rpc params"),
    ("zeta.server.resource_protocol", "require_params", "rpc params"),

    ("zeta.server.session_replay.__init__", "join_history_and_subscribe", "rpc params"),
    # Private run/upgrade receipts sit outside the stored home format and are read by
    # the stdlib-only upgrade waiter, which cannot import the storage registry. Each
    # check is an exact key set; the manifest read matches the storage_manifest shape.
    ("zeta.upgrade._receipt", "epoch", "upgrade receipt"),
    ("zeta.upgrade.lifecycle", "_decode_finish", "upgrade receipt"),
    ("zeta.upgrade.lifecycle", "_terminal_outcome", "upgrade receipt"),
    ("zeta.subscription_proxy.anthropic", "_object", "rpc params"),
    # The byte keys are inbound HTTP headers; they are never persisted.
    ("zeta.subscription_proxy.request", "_responses_length", "rpc params"),
    ("zeta.telemetry.capture_client", "from_safe_dict", "rpc params"),
    ("zeta.telemetry.receiver._capture_child", "_pass", "rpc params"),
    ("zeta.telemetry.receiver.reader", "_only", "rpc params"),
    ("zeta.telemetry.viewer.__init__", "_parse", "rpc params"),
    ("zeta.telemetry.viewer.evidence", "parse_content", "rpc params"),
    ("zeta.telemetry.viewer.evidence", "parse_evidence", "rpc params"),
    ("zeta.tools.code._guest", "_nested_call", "in-memory value"),
    ("zeta.tools.code._guest", "frame", "in-memory value"),
    ("zeta.tools._validation", "_validate_schema", "tool arguments"),
    ("zeta.tools._validation", "_schema_equal", "tool arguments"),
    ("zeta.tools._validation", "_validate_schema_definition", "tool arguments"),
    ("zeta.tools._validation", "_eviction_placeholder_error", "tool arguments"),
    ("zeta.tools.inbox.__init__", "_validate_action", "tool arguments"),
    ("zeta.project_inbox", "_directory_handles", "in-memory value"),
    ("zeta.project_inbox_replies.__init__", "_cached_reply_candidates", "in-memory value"),
    ("zeta.tools.todo.__init__", "_todo", "tool arguments"),
    # watch tool and serve watch actions: request arguments, never persisted as given
    ("zeta.agent.notifications", "watch_action", "tool arguments"),
    ("zeta.watch.runtime", "action", "tool arguments"),
    ("zeta.watch.service", "register", "tool arguments"),
    # GitHub REST ruleset parameters; only the derived evidence is stored.
    ("zeta.watch.github", "_policy", "rpc params"),
)


@dataclass(frozen=True)
class _KeySetCheck:
    module: str
    function: str
    line: int


def _module_name(path: Path) -> str:
    return ".".join(path.with_suffix("").parts[1:])


def _is_set_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "set"
    )


def _is_keys_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "keys"
    )


def _is_key_set_check(node: ast.AST) -> bool:
    if isinstance(node, ast.Compare) and _is_set_call(node.left):
        return any(
            isinstance(operator, (ast.Eq, ast.NotEq, ast.LtE, ast.GtE))
            for operator in node.ops
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return _is_set_call(node.left) or _is_keys_call(node.left)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr == "issubset" and (
            _is_set_call(node.func.value) or isinstance(node.func.value, ast.Set)
        )
    return False


def _function_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef):
    """Yield one function's nodes without borrowing a nested function's checks."""

    pending: list[ast.AST] = list(function.body)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        pending.extend(ast.iter_child_nodes(node))


def _uses_registry(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in _function_nodes(function):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "reject_unknown_keys"
        ) or (
            isinstance(node, ast.Name)
            and node.id == "ACCEPTED_KEY_SETS"
            and isinstance(node.ctx, ast.Load)
        ):
            return True
    return False


def _source_checks() -> tuple[set[tuple[str, str]], list[_KeySetCheck]]:
    functions: set[tuple[str, str]] = set()
    checks: list[_KeySetCheck] = []
    for path in sorted(Path("src/zeta").rglob("*.py")):
        module = _module_name(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        class Functions(ast.NodeVisitor):
            def __init__(self, module: str) -> None:
                self.module = module
                self.parents: list[str] = []

            def _visit_function(
                self, node: ast.FunctionDef | ast.AsyncFunctionDef
            ) -> None:
                name = ".".join((*self.parents, node.name))
                functions.add((self.module, name))
                if not _uses_registry(node):
                    checks.extend(
                        _KeySetCheck(self.module, name, candidate.lineno)
                        for candidate in _function_nodes(node)
                        if _is_key_set_check(candidate)
                    )
                self.parents.append(node.name)
                self.generic_visit(node)
                self.parents.pop()

            visit_FunctionDef = _visit_function
            visit_AsyncFunctionDef = _visit_function

        Functions(module).visit(tree)
    return functions, checks


def test_key_set_checks_use_stored_format_registry_or_explicit_allowlist() -> None:
    functions, checks = _source_checks()
    allowlist = {
        (module, function): reason
        for module, function, reason in _KEY_SET_CHECK_ALLOWLIST
    }
    assert len(allowlist) == len(_KEY_SET_CHECK_ALLOWLIST), "duplicate allowlist row"
    assert set(allowlist.values()) <= _ALLOWED_REASONS

    matching = {(check.module, check.function) for check in checks}
    stale = sorted(set(allowlist) - matching)
    assert not stale, f"stale key-set-check allowlist rows: {stale!r}"
    assert set(allowlist) <= functions

    unclassified = [
        check for check in checks if (check.module, check.function) not in allowlist
    ]
    if unclassified:
        pytest.fail(
            "\n".join(
                f"{check.module}:{check.function}:{check.line} checks a key set without "
                "reject_unknown_keys: route it through "
                "reject_unknown_keys(payload, '<shape>') or add an allowlist row "
                "(module, function, reason) with a non-persisted reason"
                for check in unclassified
            )
        )
