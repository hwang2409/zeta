"""Tool registration and MCP-compatible execution results.
Text blocks always include ``truncated`` and ``full_size``. ``full_size`` is
the original UTF-8 byte length before a character cap is applied. Fetch pages
also include ``full_size_chars`` for their readable-text character length.
"""
from __future__ import annotations

import asyncio
import copy
import importlib
import inspect
import os
import pkgutil
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..agent.receipt import MIN_AGENT_RECEIPT_BYTES
from ..config.tool_policy import (
    MCP_TOOL_SEPARATOR,
    ToolPolicy,
    filter_tool_schema,
    parse_tool_selector,
)
from ..core.abort import AbortGenerationRegistry
from ..core.abort import AbortSignal as ToolAbortSignal
from ..core.approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalRule,
    ApprovedExecution,
    ApprovedPathExecution,
    BashApprovalBatch,
    parse_approval_rule,
)
from ..core.approval import canceled_result as _canceled_result
from ..core.delivery_tool_policy import CausalToolPolicyOwner
from ..core.store import ConversationStore
from ..media.image_policy import ANTHROPIC_IMAGE_POLICY, ImagePolicy
from ..protocol.types import StructuredToolResult, ToolCall, ToolResult, ToolSchema
from ..runtime.cleanup import DeferredCancellation
from ..runtime.execution import (
    NestedToolExecutor,
    ToolExecutionContext,
    ToolHandler,
    ToolHandlerResult,
    ToolLifecycleSink,
    ToolStream,  # noqa: F401 - preserve the public registry import
    ToolStreamPublisher,  # noqa: F401 - preserve the public registry import
    ToolStreamSink,
    _signal_is_set,
    _ToolCallStreamPublisher,
    _ToolCanceled,  # noqa: F401 - preserve the shell tool's import
    _yield_for_abort,  # noqa: F401 - preserve the read tool's import
    bind_execution_context,
    build_execution_arguments,
    run_handler_with_abort,
)
from ..skills import SkillCatalog
from ._action_metadata import (
    ApprovalBinding,
    InvalidActionArguments,
    ResolvedCapability,
    ToolAction,
    UnknownToolAction,
    normalize_actions,
    resolve_capability,
)
from ._action_metadata import (
    resolve_approval_rule as resolve_registered_approval_rule,
)
from ._call_preparation import _CallPreparationMixin
from ._live_config import _LiveConfigRegistryMixin
from ._results import (
    _apply_error_governance,
    _BoundedText,  # noqa: F401 - preserve the registry import
    _error_result,
    _legacy_result,
    _normalize_result_async,
    _success_result,
    text_block,
)
from ._shared.cwd_state import (
    SessionCwdRemoved,
    open_session_cwd,
    open_verified_directory,
)
from ._shared.process import (
    background_tasks_for_session,
    bind_background_tasks_to_session,
)
from ._shared.sandbox import SandboxPolicy
from ._spill import SpillByteBudget, SpillStore
from ._validation import (
    MAX_STRUCTURED_CONTENT_DEPTH,  # noqa: F401 - preserve the registry import
    _coerce_arguments,
    _normalize_schema,
    _validate_arguments,
    validate_tool_result,
)
from ._web_clients import SessionWebClients
from .approval_gate import ApprovalGate
from .code import inner_text_limit
from .wire_schema import wire_parameters

if TYPE_CHECKING:
    from ..runtime.project_registry_state import ProjectRegistryState
    from ..skills.agent_catalog import AgentCatalog
    from ..telemetry import SpanHandle
AbortSignal = ToolAbortSignal
ToolHook = Callable[[str, dict[str, Any]], bool | str | Awaitable[bool | str] | None]
ToolHandlerFactory = Callable[["ToolRegistry"], ToolHandler]
HandlerBinding = Literal["loop", "shared"]
_turn_policy: ContextVar[tuple[ToolRegistry, CausalToolPolicyOwner] | None] = ContextVar(
    "turn_delivery_tool_policy", default=None,
)


def _bind_handler(handler: ToolHandler, registry: ToolRegistry) -> ToolHandler:
    return partial(handler, registry)
def _discover_tool_modules() -> list[str]:
    package = importlib.import_module(__package__)  # import-boundary: load the package being scanned  # fmt: skip
    modules = (
        f"{package.__name__}.{module_info.name}"
        for module_info in pkgutil.iter_modules(package.__path__)
        if not module_info.name.startswith("_")
    )
    return sorted(modules, key=lambda name: (name.endswith(".agent"), name))
def _register_discovered_tools(registry: ToolRegistry) -> None:
    """Load modules with ``register(registry)``; underscore modules are helpers."""
    for module_name in _discover_tool_modules():
        try:
            module = importlib.import_module(module_name)  # import-boundary: load a discovered tool module  # fmt: skip
        except Exception as exc:
            raise RuntimeError(
                f"failed to load tool module {module_name}: {exc}"
            ) from exc
        if not hasattr(module, "register"):
            continue
        register = module.register
        if not callable(register):
            raise TypeError(
                f"tool module {module_name} has a non-callable register contract"
            )
        try:
            registry._discovery_register = getattr(register, "__code__", None)
            try:
                result = register(registry)
            finally:
                registry._discovery_register = None
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError("register must be synchronous")
        except Exception as exc:
            raise RuntimeError(
                f"failed to register tool module {module_name}: {exc}"
            ) from exc
def _validate_unique_tool_call_ids(tool_calls: Sequence[ToolCall]) -> None:
    call_ids = [tool_call.id for tool_call in tool_calls]
    if len(call_ids) != len(set(call_ids)):
        raise ValueError("duplicate tool call id in one execution batch")
class ToolOrigin(Enum):
    PACKAGED_BUILTIN = auto()
    USER = auto()
    MCP = auto()
    DYNAMIC = auto()


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    binding: HandlerBinding
    binding_owner: object | None
    handler_factory: ToolHandlerFactory | None = None
    origin: ToolOrigin = ToolOrigin.DYNAMIC
    parallel_safe: bool = False
    validate_arguments: bool = True
    requires_approval: bool = True
    # Argument that ``tool(pattern)`` approval rules match against (ZETA-86).
    approval_subject: str | None = None
    approval_subject_resolver: Callable[[Mapping[str, object]], str | None] | None = None
    call_preparer: Callable[[ToolCall], Awaitable[ToolCall]] | None = None
    actions: Mapping[str, ToolAction] | None = None
    code_only: bool = False  # callable only inside `code`; never in the top-level tool list
    def schema(self) -> ToolSchema:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
        }
def _copy_definition(
    definition: ToolDefinition, registry: ToolRegistry | None = None
) -> ToolDefinition:
    handler = (
        definition.handler_factory(registry)
        if registry is not None and definition.handler_factory is not None
        else definition.handler
    )
    return replace(
        definition, parameters=copy.deepcopy(definition.parameters), handler=handler
    )
def _open_directory_fd(path: Path) -> tuple[int, tuple[int, int]]:
    """Open a directory descriptor for a session cwd, rejecting symlinks."""
    cwd_fd = -1
    try:
        cwd_fd = os.open(
            path,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        cwd_stat = os.fstat(cwd_fd)
    except OSError as exc:
        if cwd_fd >= 0:
            os.close(cwd_fd)
        raise ValueError(
            f"tool cwd is not a directory or is a symlink: {path}"
        ) from exc
    return cwd_fd, (cwd_stat.st_dev, cwd_stat.st_ino)


class ToolRegistry(_CallPreparationMixin, _LiveConfigRegistryMixin):
    """One provider-neutral registry for built-in and custom tools."""
    def __init__(
        self,
        cwd: str | Path,
        *,
        pre_execute_hook: ToolHook | None = None,
        hook: ToolHook | None = None,
        abort_signal: ToolAbortSignal | None = None,
        approval_policy: ApprovalPolicy | None = None,
        approval_store: ConversationStore | None = None,
        session_store: ConversationStore | None = None,
        max_output_chars: int = 10_000,
        command_niceness: int = 10,
        register_builtin: bool = True,
        enforce_approvals: bool = False,
        skill_catalog: SkillCatalog,
        agent_catalog: AgentCatalog | None = None,
        project_id: str | None = None,
        project_registry: Any = None,
        inbox_enabled: bool = True,
        code_mode_enabled: bool = False,
        tool_allow: Sequence[str] | None = None,
        tool_deny: Sequence[str] = (),
        tool_allow_layers: Sequence[Sequence[str]] = (),
        required_tool_names: Sequence[str] | None = None,
        image_policy: ImagePolicy = ANTHROPIC_IMAGE_POLICY,
        account_context: Any = None,
        mcp_limits: Any = None,
    ) -> None:
        """Create a registry with a shared tool-output limit.
        ``max_output_chars`` bounds ordinary tool results. Terminal agent
        receipts require room for their persisted envelope and therefore use
        ``max(max_output_chars, 1000)`` instead.
        """
        if enforce_approvals and approval_policy is None:
            raise ValueError("enforced approvals require a policy")
        self.image_policy = image_policy
        self.account_context = account_context
        self.mcp_limits = mcp_limits
        self._delivery_policy: CausalToolPolicyOwner | None = None
        self.tool_policy = ToolPolicy.create(
            tool_allow, tool_deny, allow_layers=tool_allow_layers
        )
        self._profile_tool_allow: frozenset[str] | None = None
        self._required_tool_names = (
            self.tool_policy.required_exact_names
            if required_tool_names is None
            else tuple(dict.fromkeys(required_tool_names))
        )
        self.enforce_approvals = enforce_approvals
        self.cwd = Path(os.path.abspath(os.fspath(Path(cwd).expanduser())))
        self.project_id = project_id
        # Concrete capability captured at composition time; tools must never
        # rediscover it through ambient ZETA_HOME.
        self.project_registry = project_registry
        self.project_registry_state: ProjectRegistryState | None = None
        self.inbox_enabled = inbox_enabled
        self.code_mode_enabled = code_mode_enabled
        self.inbox_target_ids: frozenset[str] | None = None
        cwd_fd, self._cwd_identity = _open_directory_fd(self.cwd)
        self._cwd_fd = cwd_fd
        self._cwd_finalizer = weakref.finalize(self, os.close, cwd_fd)
        if type(max_output_chars) is not int or max_output_chars < 1:
            raise ValueError("max_output_chars must be a positive integer")
        if type(command_niceness) is not int or not 0 <= command_niceness <= 19:
            raise ValueError("command_niceness must be an integer from 0 to 19")
        self.command_niceness = command_niceness
        if pre_execute_hook is not None and hook is not None:
            raise ValueError("pass only one pre-execution hook")
        self.pre_execute_hook = pre_execute_hook or hook
        if abort_signal is None:
            self._abort_registry = AbortGenerationRegistry()
            self.abort_signal = self._abort_registry.new_generation()
        else:
            self.abort_signal = abort_signal
            self._abort_registry = abort_signal.registry
        self.approval_policy = approval_policy
        self._owns_approval_policy = True
        self._approval_origins: dict[str, str] = {}
        self._approval_gate = ApprovalGate(self.approval_policy, self.pre_execute_hook)
        if self.approval_policy is not None and approval_store is not None:
            self.approval_policy.bind_store(approval_store)
        self.max_output_chars = max_output_chars
        self._session_store = session_store
        self._todo_store = session_store
        self.sent_message_tracker: Any = None
        self._agent_runner: Callable[..., Awaitable[ToolHandlerResult]] | None = None
        self.delivery_flow: Callable[[], Awaitable[Any]] | None = None  # set by AgentLoop: its StepDeliveryFlow
        self._agent_output_cache: OrderedDict[Path, tuple[tuple[int, bytes], str]] = OrderedDict()
        self._agent_output_cache_chars = 0
        self._execution_guard: Callable[[str], str | None] | None = None
        session_dir = session_store.session_dir if session_store is not None else None
        directory_fd = (
            session_store.directory_fd if session_store is not None else None
        )
        self._owns_spill_budget = True
        self._spill_byte_budget = SpillByteBudget(
            session_dir=session_dir, directory_fd=directory_fd
        )
        self.spills = SpillStore(
            session_dir=session_dir,
            directory_fd=directory_fd,
            byte_budget=self._spill_byte_budget,
        )
        if mcp_limits is not None:
            self.spills.configure_transient_limit(mcp_limits.max_wire_bytes)
        self.policy = SandboxPolicy(
            self.cwd,
            allow_outside=not self.tool_policy.restricted,
        )
        # Set by AgentLoop; copied into child session clones.  Kept optional so
        # registries used by standalone tool tests remain valid.
        self._agent_owner: Any = None
        self.background_tasks = background_tasks_for_session(
            session_store, command_niceness=command_niceness
        )
        self.bash_cwd = (
            session_store.bash_cwd if session_store is not None else str(self.cwd)
        )
        self._cwd_recovery_notices: list[tuple[str, str]] = []
        self._tools: dict[str, ToolDefinition] = {}
        self._discovery_register = None
        # Set by MCPMount.  It is deliberately copied by clone_for_session so
        # discovery remains available in child sessions without sharing tools.
        self._mcp_mount: Any = None
        self._mcp_excluded_names: frozenset[str] = frozenset()
        self._mcp_excluded_servers: frozenset[str] = frozenset()
        # MCP definitions are owned per registry so reconnects cannot remove
        # unrelated custom tools or stale definitions in another session.
        self._mcp_owned: dict[str, tuple[object, int]] = {}
        self._mcp_hidden: set[str] = set()
        self._closed = False
        self._close_task: asyncio.Task[tuple[str, ...]] | None = None
        self.web_clients = SessionWebClients()
        self.skill_catalog = skill_catalog
        self._live_config_refresher: Callable[[bool], Awaitable[None]] | None = None
        if agent_catalog is None:
            from ..skills.agent_catalog import discover_packaged_agents
            agent_catalog = discover_packaged_agents()
        self.agent_catalog = agent_catalog
        self._register_builtin = register_builtin
        if register_builtin:
            _register_discovered_tools(self)
    @property
    def tool_allow(self) -> tuple[str, ...] | None:
        return self.tool_policy.allow
    @property
    def tool_deny(self) -> tuple[str, ...]:
        return self.tool_policy.deny
    @property
    def delivery_policy(self) -> CausalToolPolicyOwner | None:
        scoped = _turn_policy.get()
        return scoped[1] if scoped is not None and scoped[0] is self else self._delivery_policy

    @contextmanager
    def delivery_turn(self, binding: CausalToolPolicyOwner | None):
        token = _turn_policy.set((self, binding) if binding is not None else None)
        try:
            yield
        finally:
            _turn_policy.reset(token)

    def _allows_call(self, capability: ResolvedCapability) -> bool:
        binding = self.delivery_policy
        return self.tool_policy.allows_call(capability) and (
            binding is None or binding.current.overlay.contains(capability.tool, capability.action)
        )

    def _filter_delivery_schema(self, schema: ToolSchema) -> ToolSchema | None:
        binding = self.delivery_policy
        return schema if binding is None else filter_tool_schema(schema, binding.current.overlay.contains)

    def tool_is_allowed_by_policy(self, name: str) -> bool:
        definition = self._tools.get(name)
        actions = (
            tuple(definition.actions) if definition and definition.actions else None
        )
        if not self.tool_policy.allows_tool(name, actions):
            return False
        binding = self.delivery_policy
        return binding is None or any(
            self.tool_policy.allows_tool(name, None if action is None else (action,))
            and binding.current.overlay.contains(name, action)
            for action in ((None,) if actions is None else actions)
        )
    def tool_is_allowed(self, name: str) -> bool:
        if (
            self._profile_tool_allow is not None
            and name not in self._profile_tool_allow
        ):
            return False
        return self.tool_is_allowed_by_policy(name)
    @property
    def missing_required_tools(self) -> tuple[str, ...]:
        registered = self.registered_names
        missing: list[str] = []
        for selector_text in self._required_tool_names:
            selector = parse_tool_selector(selector_text)
            definition = self._tools.get(selector.name)
            if definition is None or selector.name not in registered:
                missing.append(selector_text)
                continue
            if selector.action is not None and (
                definition.actions is None
                or selector.action not in definition.actions
                or not self.tool_policy.allows_call(
                    ResolvedCapability(
                        selector.name,
                        selector.action,
                        False,
                        None,
                        None,
                        ApprovalBinding.NONE,
                        None,
                    )
                )
            ):
                missing.append(selector_text)
        return tuple(missing)
    @property
    def schemas(self) -> list[ToolSchema]:
        schemas: list[ToolSchema] = []
        for name, definition in self._tools.items():
            if name in self._mcp_hidden or definition.code_only or not self.tool_is_allowed(name):
                continue
            schema = definition.schema()
            if definition.actions is not None:
                filtered = self.tool_policy.filter_schema(schema)
                if filtered is None:
                    continue
                schema = filtered
            if (filtered := self._filter_delivery_schema(schema)) is not None:
                schemas.append(filtered)
        if self.is_code_mode_call():
            from ..runtime.loop.nested_tools import describe_code

            schemas = describe_code(self, schemas)
        return schemas
    @property
    def tool_schemas(self) -> list[ToolSchema]:
        return self.schemas
    def allowed_schemas(
        self, schemas: Sequence[ToolSchema]
    ) -> list[ToolSchema]:
        """Filter an external schema snapshot through this registry's policy."""
        allowed: list[ToolSchema] = []
        for schema in schemas:
            name = schema.get("name")
            if not isinstance(name, str) or not self.tool_is_allowed(name):
                continue
            definition = self._tools.get(name)
            if definition is not None and definition.actions is not None:
                filtered = self.tool_policy.filter_schema(schema)
            else:
                filtered = copy.deepcopy(schema)
            if filtered is not None and (filtered := self._filter_delivery_schema(filtered)) is not None:
                allowed.append(filtered)
        return allowed
    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(
            _copy_definition(definition)
            for name, definition in self._tools.items()
            if self.tool_is_allowed(name)
        )
    @property
    def definitions_by_name(self) -> Mapping[str, ToolDefinition]:
        return {
            name: _copy_definition(definition)
            for name, definition in self._tools.items()
            if self.tool_is_allowed(name)
        }
    @property
    def registered_names(self) -> frozenset[str]:
        """Return the current tool names without copying definitions."""
        return frozenset(
            name for name in self._tools if self.tool_is_allowed(name)
        )
    @property
    def policy_allowed_registered_names(self) -> frozenset[str]:
        """Return registered names allowed before applying a profile layer."""

        return frozenset(
            name for name in self._tools if self.tool_is_allowed_by_policy(name)
        )

    def is_code_mode_call(self, name: str = "code") -> bool:
        """Whether this name resolves to the enabled packaged code tool."""
        if not self.code_mode_enabled:
            return False
        definition = self._tools.get(name)
        if definition is None or definition.origin is not ToolOrigin.PACKAGED_BUILTIN:
            return False
        from .code import _code

        return definition.handler is _code

    def _registration_origin(self) -> ToolOrigin:
        frame = inspect.currentframe()
        caller = None if frame is None else frame.f_back
        del frame  # Do not keep a self-referencing frame alive with GC disabled.
        caller = None if caller is None else caller.f_back
        if caller is not None and caller.f_code is ToolRegistry.register_session_tool.__code__:
            caller = caller.f_back
        return (
            ToolOrigin.PACKAGED_BUILTIN
            if caller is not None and caller.f_code is self._discovery_register
            else ToolOrigin.DYNAMIC
        )

    def register(
        self,
        name: str,
        handler: ToolHandler,
        *,
        description: str = "",
        parameters: Mapping[str, Any] | None = None,
        input_schema: Mapping[str, Any] | None = None,
        schema: Mapping[str, Any] | None = None,
        parallel_safe: bool = False,
        validate_arguments: bool = True,
        requires_approval: bool = True,
        actions: Mapping[str, ToolAction] | None = None,
        handler_factory: ToolHandlerFactory | None = None,
        binding: HandlerBinding = "loop",
        approval_subject: str | None = None,
        approval_subject_resolver: Callable[[Mapping[str, object]], str | None] | None = None,
        call_preparer: Callable[[ToolCall], Awaitable[ToolCall]] | None = None,
        code_only: bool = False,
    ) -> ToolDefinition:
        if type(name) is not str or not name:
            raise ValueError("tool name must be a nonempty string")
        if MCP_TOOL_SEPARATOR in name and name in self._tools:
            raise ValueError(f"tool {name!r} is already registered")
        if binding not in {"loop", "shared"}:
            raise ValueError("tool binding must be 'loop' or 'shared'")
        if not callable(handler):
            raise TypeError("tool handler must be callable")
        supplied_schemas = [
            candidate
            for candidate in (parameters, input_schema, schema)
            if candidate is not None
        ]
        if len(supplied_schemas) > 1:
            raise ValueError("pass only one tool parameter schema")
        normalized = wire_parameters(_normalize_schema(
            supplied_schemas[0] if supplied_schemas else None,
            validate_definition=validate_arguments,
        ))
        properties = normalized.get("properties")
        normalized_actions = normalize_actions(name, normalized, actions)
        if normalized_actions is not None and approval_subject is not None:
            raise ValueError(
                "action tools declare approval subjects in their action metadata"
            )
        if approval_subject is not None and (
            type(approval_subject) is not str
            or not approval_subject
            or (
                isinstance(properties, Mapping)
                and properties
                and approval_subject not in properties
            )
        ):
            raise ValueError(
                f"approval_subject {approval_subject!r} must name a parameter of tool {name!r}"
            )
        binding_actions = (
            ()
            if normalized_actions is None
            else tuple(
                action
                for action, metadata in normalized_actions.items()
                if metadata.binding is not ApprovalBinding.NONE
            )
        )
        if approval_subject == "path" or binding_actions:
            try:
                accepts_execution_context = (
                    "execution_context" in inspect.signature(handler).parameters
                )
            except (TypeError, ValueError):
                accepts_execution_context = False
            if not accepts_execution_context:
                capability = (
                    f"path approval tool {name!r}"
                    if not binding_actions
                    else f"bound approval action {name}({binding_actions[0]})"
                )
                raise ValueError(f"{capability} must accept execution_context")
        definition = ToolDefinition(
            name=name,
            origin=self._registration_origin(),
            description=description,
            parameters=normalized,
            handler=handler,
            binding=binding,
            binding_owner=self if binding == "loop" else None,
            handler_factory=handler_factory,
            parallel_safe=parallel_safe,
            validate_arguments=validate_arguments,
            requires_approval=requires_approval,
            approval_subject=approval_subject,
            approval_subject_resolver=approval_subject_resolver,
            call_preparer=call_preparer,
            actions=normalized_actions,
            code_only=code_only,
        )
        self._tools[name] = definition
        self._mcp_owned.pop(name, None)
        self._mcp_hidden.discard(name)
        if self.approval_policy is not None:
            self.approval_policy.bind_rule_resolver(self.resolve_approval_rule)
            self.approval_policy.bind_capability_resolver(
                self.resolve_tool_call_capability
            )
        return _copy_definition(definition)

    register_tool = register

    def resolve_call(
        self, name: str, arguments: Mapping[str, object]
    ) -> ResolvedCapability:
        """Validate one call and resolve all registry-owned authorization facts."""

        definition = self._tools.get(name)
        if definition is None:
            raise KeyError(name)
        capability = resolve_capability(definition, arguments)
        if capability.binding is not ApprovalBinding.NONE:
            capability = replace(capability, path_cwd=self.bash_cwd)
        return capability

    def resolve_tool_call_capability(
        self, tool_call: ToolCall
    ) -> ResolvedCapability:
        """Resolve one persisted or live call through the registry seam."""

        return self.resolve_call(tool_call.name, tool_call.arguments)

    def call_allowed_by(self, tool_call: ToolCall, policy: ToolPolicy) -> bool:
        """Resolve and authorize one call through the supplied policy layer."""

        try:
            capability = self.resolve_tool_call_capability(tool_call)
        except (KeyError, TypeError, ValueError):
            return False
        return policy.allows_call(capability)

    def resolve_approval_rule(
        self, rule: str | ApprovalRule
    ) -> ApprovalRule:
        """Parse and validate one approval rule against registered metadata."""

        parsed = rule if isinstance(rule, ApprovalRule) else parse_approval_rule(rule)
        definition = self._tools.get(parsed.tool)
        if definition is None:
            return parsed
        return resolve_registered_approval_rule(definition, parsed)

    def register_session_tool(
        self,
        name: str,
        handler: ToolHandler,
        *,
        binding: HandlerBinding,
        **kwargs: Any,
    ) -> ToolDefinition:
        return self.register(
            name,
            _bind_handler(handler, self),
            handler_factory=partial(_bind_handler, handler),
            binding=binding,
            **kwargs,
        )

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)
        self._mcp_owned.pop(name, None)

    def register_mcp(
        self,
        name: str,
        handler: ToolHandler,
        *,
        owner: object,
        generation: int,
        **kwargs: Any,
    ) -> bool:
        """Register one actor-owned MCP definition without replacing collisions."""
        if not self.tool_is_allowed(name) or name in self._tools:
            return False
        self.register(name, handler, binding="shared", **kwargs)
        self._tools[name] = replace(self._tools[name], origin=ToolOrigin.MCP)
        self._mcp_hidden.discard(name)
        self._mcp_owned[name] = (owner, generation)
        return True

    def is_mcp_tool(self, name: str) -> bool:
        """Return whether ``name`` is a mounted MCP tool."""
        return name in self._mcp_owned

    def is_mcp_owned(self, name: str, owner: object, generation: int) -> bool:
        """Return whether an MCP definition has this exact owner and generation."""
        return self._mcp_owned.get(name) == (owner, generation)

    def mcp_owned_names(self, owner: object) -> set[str]:
        """Return every registered name currently owned by ``owner``."""
        return {
            name
            for name, (current_owner, _generation) in self._mcp_owned.items()
            if current_owner is owner
        }

    def unregister_mcp_owner(self, owner: object) -> None:
        """Remove only definitions currently owned by ``owner``."""
        for name, (current_owner, _generation) in tuple(self._mcp_owned.items()):
            if current_owner is owner:
                self._tools.pop(name, None)
                self._mcp_owned.pop(name, None)
                self._mcp_hidden.discard(name)

    def hide_mcp_owner(self, owner: object) -> None:
        for name, (current_owner, _generation) in self._mcp_owned.items():
            if current_owner is owner:
                self._mcp_hidden.add(name)

    @property
    def agent_runner(self) -> Callable[..., Awaitable[ToolHandlerResult]] | None:
        return self._agent_runner

    def set_agent_runner(
        self,
        runner: Callable[..., Awaitable[ToolHandlerResult]] | None,
    ) -> None:
        self._agent_runner = runner

    def set_execution_guard(
        self, guard: Callable[[str], str | None] | None
    ) -> None:
        """Reject tool calls after a session-level terminal transition."""

        self._execution_guard = guard

    def clone_for_session(
        self,
        store: ConversationStore,
        *,
        exclude_names: set[str] | frozenset[str] = frozenset(),
        exclude_mcp_servers: set[str] | frozenset[str] = frozenset(),
        profile_tool_allow: Sequence[str] | None = None,
        cwd: str | Path | None = None,
        image_policy: ImagePolicy | None = None,
    ) -> ToolRegistry:
        if self._closed or self._cwd_fd is None:
            raise RuntimeError("cannot clone a closed tool registry")
        clone = copy.copy(self)
        clone._delivery_policy = self.delivery_policy
        clone._owns_approval_policy = False
        # Descendant sessions charge the root session's spill budget.
        clone._owns_spill_budget = False
        clone._profile_tool_allow = (
            frozenset(profile_tool_allow)
            if profile_tool_allow is not None
            else None
        )
        if image_policy is not None:
            clone.image_policy = image_policy
        if cwd is not None:
            # Re-anchor file tools and sandbox resolution to the child's cwd.
            resolved = Path(os.path.abspath(os.fspath(Path(cwd).expanduser())))
            new_fd, clone._cwd_identity = _open_directory_fd(resolved)
            clone.cwd = resolved
            clone._cwd_fd = new_fd
            clone._cwd_finalizer = weakref.finalize(clone, os.close, new_fd)
        else:
            clone._cwd_fd = os.dup(self._cwd_fd)
            clone._cwd_finalizer = weakref.finalize(clone, os.close, clone._cwd_fd)
        # a child's cwd notice belongs in the child's transcript, not the parent's
        clone._cwd_recovery_notices = []
        clone.web_clients = SessionWebClients()
        clone._agent_output_cache = OrderedDict()
        clone._agent_output_cache_chars = 0
        clone._mcp_excluded_names = frozenset(exclude_names)
        clone._mcp_excluded_servers = (
            self._mcp_excluded_servers | frozenset(exclude_mcp_servers)
        )
        excluded_mcp_names = {
            name
            for name, (owner, _generation) in self._mcp_owned.items()
            if getattr(getattr(owner, "config", None), "name", None)
            in clone._mcp_excluded_servers
        }
        clone._tools = {
            name: _copy_definition(definition, clone)
            for name, definition in self._tools.items()
            if name not in exclude_names
            and name not in excluded_mcp_names
            and definition.binding == "shared"
        }
        clone._mcp_hidden = self._mcp_hidden.intersection(clone._tools)
        clone._mcp_owned = {
            name: ownership
            for name, ownership in self._mcp_owned.items()
            if name in clone._tools
        }
        for owner, _generation in clone._mcp_owned.values():
            register_registry = getattr(owner, "register_registry", None)
            if callable(register_registry):
                register_registry(clone)
        clone._session_store = store
        clone._execution_guard = None
        clone._todo_store = store
        clone.sent_message_tracker = None
        clone.spills = SpillStore(
            session_dir=store.session_dir,
            directory_fd=store.directory_fd,
            byte_budget=clone._spill_byte_budget,
        )
        clone.policy = SandboxPolicy(
            clone.cwd,
            allow_outside=not clone.tool_policy.restricted,
        )
        clone.background_tasks = background_tasks_for_session(
            store, command_niceness=clone.command_niceness
        )
        clone.bash_cwd = store.bash_cwd
        clone.abort_signal = clone._abort_registry.new_generation()
        clone._approval_gate = ApprovalGate(
            clone.approval_policy,
            clone.pre_execute_hook,
        )
        clone._agent_runner = None
        clone.delivery_flow = None
        clone.agent_catalog = self.agent_catalog
        clone.project_id = self.project_id
        clone.inbox_target_ids = self.inbox_target_ids
        clone.project_registry = self.project_registry
        clone.project_registry_state = self.project_registry_state
        return clone

    def abort(self) -> None:
        self.abort_signal.abort()

    def start_batch(self) -> None:
        """Rotate the active signal before a new tool batch."""
        self.abort_signal = self._abort_registry.new_generation()

    def bind_approval_store(self, store: ConversationStore) -> None:
        if self.approval_policy is not None:
            self.approval_policy.bind_store(store)
            self.approval_policy.bind_capability_resolver(
                self.resolve_tool_call_capability
            )

    def approval_display(self, tool_call: ToolCall) -> ApprovalRequest:
        """Resolve the harness-owned display facts for a tool call.

        This is the single trusted display used by every frontend: it derives
        project id, name, filename, byte size, and a bounded preview from the
        bound project registry, never from provider arguments a caller could
        spoof.  Callers must render these fields rather than the raw arguments.
        """
        definition = self._tools.get(tool_call.name)
        action = None
        if definition is not None:
            try:
                action = self.resolve_call(
                    tool_call.name, tool_call.arguments
                ).action
            except (KeyError, UnknownToolAction):
                pass
        return ApprovalRequest(tool_call.id, tool_call, action=action)

    def bind_session_store(self, store: ConversationStore) -> None:
        self._session_store = store
        if self._todo_store is None:
            self._todo_store = store
        self.spills.close()
        if self._owns_spill_budget:
            self._spill_byte_budget = SpillByteBudget(
                session_dir=store.session_dir, directory_fd=store.directory_fd
            )
        self.spills = SpillStore(
            session_dir=store.session_dir,
            directory_fd=store.directory_fd,
            byte_budget=self._spill_byte_budget,
        )
        self.policy = SandboxPolicy(
            self.cwd,
            allow_outside=not self.tool_policy.restricted,
        )
        bind_background_tasks_to_session(self.background_tasks, store)
        self.bash_cwd = store.bash_cwd

    @property
    def session_store(self) -> ConversationStore:
        if self._session_store is None:
            raise ValueError("tool requires a bound session store")
        return self._session_store

    @property
    def session_dir(self) -> Path | None:
        return None if self._session_store is None else self._session_store.session_dir

    @property
    def todo_store(self) -> ConversationStore:
        if self._todo_store is None:
            raise ValueError("todo tool requires a bound session store")
        return self._todo_store

    async def close(self, *, background_task_cause: str = "tool registry closed") -> tuple[str, ...]:
        """Stop session-owned resources and background processes.

        Returns the ids of background tasks killed by this close so callers can
        surface them (for example in a child agent's completion receipt).
        """
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close(background_task_cause))
        cancellation = DeferredCancellation()
        close_task = self._close_task
        try:
            killed = await cancellation.finish(close_task)
        except BaseException:
            if self._close_task is close_task:
                self._close_task = None
            raise
        if cancellation.cancelled:
            raise asyncio.CancelledError
        return killed

    async def _close(self, background_task_cause: str) -> tuple[str, ...]:
        if self._owns_approval_policy and self.approval_policy is not None:
            self.approval_policy.close_authorizations()
        try:
            await self.web_clients.close()
        finally:
            killed = await self._close_background_resources(background_task_cause)
        return killed

    async def _close_background_resources(self, cause: str) -> tuple[str, ...]:
        try:
            self.background_tasks.begin_shutdown(cause)
            killed = await self.background_tasks.close()
        finally:
            self.spills.close()
            cwd_fd, self._cwd_fd = self._cwd_fd, None
            if cwd_fd is not None:
                self._cwd_finalizer.detach()
                os.close(cwd_fd)
            # Closing is a lifecycle boundary: detach from every MCP owner and drop its definitions,
            # so a later reconnect cannot republish stale definitions into this closed registry.
            for owner in {owner for owner, _generation in self._mcp_owned.values()}:
                unregister = getattr(owner, "unregister_registry", None)
                if callable(unregister):
                    unregister(self)
            for name in self._mcp_owned:
                self._tools.pop(name, None)
            self._mcp_owned.clear()
            self._mcp_hidden.clear()
        return killed

    def set_pre_execute_hook(self, hook: ToolHook | None) -> None:
        self.pre_execute_hook = hook
        self._approval_gate.hook = hook

    async def update_bash_cwd(self, cwd: str) -> None:
        try:
            if (store := self._session_store) is not None:
                await store.set_bash_cwd_async(cwd)
        finally:  # a cancel can land after the commit: mirror what the store holds
            self.bash_cwd = cwd if self._session_store is None else self._session_store.bash_cwd

    async def commit_cwd_recovery(self, removed_cwd: str, fallback: str) -> None:
        try:
            await self.update_bash_cwd(fallback)
        finally:  # keep the notice when a cancel lands after the commit
            if self.bash_cwd == fallback:
                self._cwd_recovery_notices.append((removed_cwd, fallback))

    def take_cwd_recovery_notices(self) -> tuple[tuple[str, str], ...]:
        notices = tuple(self._cwd_recovery_notices)
        self._cwd_recovery_notices.clear()
        return notices

    def set_approval_policy(self, policy: ApprovalPolicy | None) -> None:
        if self.enforce_approvals and policy is None:
            raise ValueError("cannot remove an enforced approval policy")
        if policy is not self.approval_policy:
            self._owns_approval_policy = True
        self.approval_policy = policy
        self._approval_gate.policy = policy
        if policy is not None:
            policy.bind_rule_resolver(self.resolve_approval_rule)
            policy.bind_capability_resolver(self.resolve_tool_call_capability)
            policy.bind_label_resolver(self.approval_label)

    def discard_prepared_approval(self, request_id: str) -> None:
        if self.approval_policy is not None:
            self.approval_policy.discard_authorization(request_id)

    async def prepare_approval(self, tool_call: ToolCall) -> ApprovalRequest | None:
        if self.approval_policy is None:
            return None
        if not self.tool_is_allowed(tool_call.name):
            await self.abort_approval(tool_call)
            return None
        definition = self._tools.get(tool_call.name)
        if definition is None:
            await self.abort_approval(tool_call)
            return None
        try:
            capability = self.resolve_call(tool_call.name, tool_call.arguments)
        except (KeyError, UnknownToolAction, InvalidActionArguments, TypeError, ValueError):
            await self.abort_approval(tool_call)
            return None
        if not self._allows_call(capability):
            await self.abort_approval(tool_call)
            return None
        # Bound approvals publish from dispatch, where the revision is checked
        # after the durable request write and before notifying any approver.
        if self.delivery_policy is not None:
            return None
        if definition.validate_arguments:
            try:
                _validate_arguments(tool_call.arguments, definition.parameters)
            except (AttributeError, KeyError, TypeError, ValueError):
                await self.abort_approval(tool_call)
                return None
        if not self.enforce_approvals and (
            not capability.requires_approval or self.is_code_mode_call(tool_call.name)
        ):
            if await self.approval_policy.explicit_deny(capability) is not None:
                self.discard_prepared_approval(tool_call.id)
            return None
        return await self.approval_policy.prepare(
            tool_call,
            capability=capability,
        )

    def _current_execution(
        self, tool_call: ToolCall
    ) -> tuple[ToolDefinition, ResolvedCapability, dict[str, Any]] | StructuredToolResult:
        definition = self._tools.get(tool_call.name)
        if definition is None:
            return _error_result(f"unknown tool: {tool_call.name}", kind="unknown_tool")
        try:
            capability = self.resolve_call(tool_call.name, tool_call.arguments)
        except UnknownToolAction as exc:
            return _error_result(str(exc), kind="invalid_tool_action")
        except InvalidActionArguments as exc:
            return _error_result(str(exc), kind="invalid_arguments")
        except (KeyError, TypeError, ValueError) as exc:
            return _error_result(str(exc), kind="invalid_arguments")
        if not self._allows_call(capability):
            capability_name = (
                tool_call.name
                if capability.action is None
                else f"{tool_call.name}({capability.action})"
            )
            return _error_result(
                f"tool action not allowed by session tool policy: {capability_name}",
                kind="tool_action_not_allowed",
            )
        try:
            arguments = (
                _validate_arguments(dict(capability.arguments), definition.parameters)
                if definition.validate_arguments
                else _coerce_arguments(dict(capability.arguments))
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            return _error_result(f"invalid arguments: {exc}", kind="invalid_arguments")
        return definition, capability, arguments

    def _delivery_execution(self, call: ToolCall, definition: ToolDefinition, capability: ResolvedCapability):
        binding = self.delivery_policy
        if binding is None:
            return "allow", None
        revision = binding.current

        def check() -> bool:
            if self.delivery_policy is not binding or (
                capability.requires_approval and binding.current is not revision
            ) or not self.tool_is_allowed(call.name):
                return False
            current = self._current_execution(call)
            return not isinstance(current, dict) and current[0] is definition

        return revision.overlay.approval_mode if capability.requires_approval else "allow", check

    async def prepare_inline_shell_batch(
        self,
        commands: tuple[str, ...],
        *,
        timeout: float,
        output_limit: int,
        abort_signal: ToolAbortSignal,
        lifecycle: Callable[[str, ToolCall], None],
        host_environment: Mapping[str, str],
    ) -> StructuredToolResult | Callable[[float], Awaitable[StructuredToolResult]]:
        """Approve one batch, then hand out its exact spans in order."""
        batch = ToolCall(f"inline-{uuid.uuid4().hex}", "bash", {"command": "\n".join(commands)})
        if abort_signal.is_set():
            return _legacy_result(_canceled_result(batch.id))
        if self._execution_guard is not None:
            rejection = self._execution_guard(batch.name)
            if rejection is not None:
                return _error_result(rejection, kind="terminal_transition")
        if not self.tool_is_allowed(batch.name):
            return _error_result("tool not allowed by session tool policy: bash", kind="tool_not_allowed")
        if not commands:
            raise ValueError("inline shell batch is empty")
        spans: list[tuple[ToolCall, ResolvedCapability]] = []
        for command in commands:
            call = ToolCall(f"inline-{uuid.uuid4().hex}", "bash", {
                "command": command, "timeout": timeout, "max_output": output_limit,
            })
            current = self._current_execution(call)
            if isinstance(current, dict):
                return current
            definition, capability, _ = current
            spans.append((call, capability))
        capability = replace(
            capability, subject_value=BashApprovalBatch(tuple(
                resolved.subject_value if isinstance(resolved.subject_value, str) else None
                for _, resolved in spans
            )), arguments=batch.arguments,
        )
        floor, check = self._delivery_execution(batch, definition, capability)
        policy = self.approval_policy
        token = uuid.uuid4().hex
        try:
            outcome = await self._approval_gate.authorize(
                batch, abort_signal, lambda _: abort_signal,
                lambda kind: lifecycle(kind, batch),
                skip_approval=not self.enforce_approvals and not capability.requires_approval,
                persist_request=False, execution_token=token, capability=capability, floor=floor, check=check,
            )
            if outcome.result is not None:
                return _legacy_result(outcome.result)
            binding = policy.consume_execution_binding(token) if policy is not None else None
        finally:
            if policy is not None:
                policy.cleanup_execution_binding(token)
                policy.forget_ephemeral(batch.id)

        remaining = iter(spans)

        async def execute_next(span_timeout: float) -> StructuredToolResult:
            span = next(remaining, None)
            if span is None:
                raise ValueError("inline shell batch is exhausted")
            call, approved = span
            call = replace(call, arguments={**call.arguments, "timeout": min(timeout, span_timeout)})
            if self._execution_guard is not None:
                rejection = self._execution_guard(call.name)
                if rejection is not None:
                    return _error_result(rejection, kind="terminal_transition")
            if abort_signal.is_set():
                return _legacy_result(_canceled_result(call.id))
            current = self._current_execution(call)
            if isinstance(current, dict):
                return current
            current_definition, resolved, arguments = current

            def still_authorized() -> bool:
                return (
                    (check is None or check())
                    and self._tools.get(call.name) is current_definition is definition
                    and self.approval_policy is policy
                    and resolved.subject_value == approved.subject_value
                    and self.tool_is_allowed(call.name)
                    and self._allows_call(resolved)
                )

            if not still_authorized():
                return _error_result("tool execution denied: bash authorization changed", kind="denied")
            hook_error = await self._approval_gate.run_hook(call, dict(arguments), abort_signal)
            if hook_error is not None:
                return _legacy_result(hook_error)
            if not still_authorized():
                return _error_result("tool execution denied: bash authorization changed", kind="denied")
            lifecycle("execution_start", call)
            result = await self._run_tool_handler(
                call, definition, arguments, abort_signal, binding,
                _host_environment=host_environment, _capture_output=True,
                start_check=still_authorized if check is not None else None,
            )
            return await self._finalize_result(call, result)

        return execute_next

    async def execute(
        self,
        tool_call: ToolCall,
        *,
        abort_signal: ToolAbortSignal | None = None,
        _scope_signal: ToolAbortSignal | None = None,
        _boundary_signal: ToolAbortSignal | None = None,
        _stream_sink: ToolStreamSink | None = None,
        _lifecycle_sink: ToolLifecycleSink | None = None,
        _lifecycle_payload_sink: ToolLifecycleSink | None = None,
        _retain_approval_origin: bool = False,
        _persist_approval: bool = True,
        _log_path: str | Path | None = None,
        _background: bool = False,
        _capture_output: bool = False,
        _skip_approval: bool = False,
        _host_environment: Mapping[str, str] | None = None,
        _expected_definition: ToolDefinition | None = None,
        _nested_tool_executor: NestedToolExecutor | None = None,
        _code_frame: bool = False,
        _pending_execution_claimed: bool = False,
        _pending_execution_owner: asyncio.Task[object] | None = None,
        _span: SpanHandle | None = None,
    ) -> StructuredToolResult:
        signal_state = abort_signal or self.abort_signal

        def check_expected() -> None:
            if (_expected_definition is not None
                    and self.definition_reference(tool_call.name) is not _expected_definition):
                raise ValueError(f"tool {tool_call.name!r} is not exposed to code mode: definition changed")

        check_expected()

        async def finalize(result: StructuredToolResult) -> StructuredToolResult:
            return await self._finalize_result(
                tool_call, result, nested=_nested_tool_executor is not None, code_frame=_code_frame,
            )

        if self._execution_guard is not None:
            rejection = self._execution_guard(tool_call.name)
            if rejection is not None:
                return await finalize(_error_result(rejection, kind="terminal_transition"))
        if _boundary_signal is not None and _signal_is_set(_boundary_signal):
            signal_state, abort_result = await self._arbitrate_abort(
                tool_call, _boundary_signal, _scope_signal
            )
            if abort_result is not None:
                return await finalize(abort_result)
        if _signal_is_set(signal_state):
            signal_state, abort_result = await self._arbitrate_abort(
                tool_call, signal_state, _scope_signal
            )
            if abort_result is not None:
                return await finalize(abort_result)
        if not self.tool_is_allowed(tool_call.name):
            await self.abort_approval(tool_call)
            return await finalize(
                _error_result(
                    f"tool not allowed by session tool policy: {tool_call.name}",
                    kind="tool_not_allowed",
                )
            )
        try:
            tool_call = await self.prepare_tool_call(tool_call)
        except (KeyError, TypeError, ValueError) as exc:
            await self.abort_approval(tool_call)
            return await finalize(_error_result(str(exc), kind="invalid_arguments"))
        current = self._current_execution(tool_call)
        if isinstance(current, dict):
            await self.abort_approval(tool_call)
            return await finalize(current)
        definition, capability, arguments = current
        if _signal_is_set(signal_state):
            signal_state, abort_result = await self._arbitrate_abort(
                tool_call, signal_state, _scope_signal
            )
            if abort_result is not None:
                return await finalize(abort_result)
        check_expected()
        nested_code = _nested_tool_executor is not None and self.is_code_mode_call(tool_call.name)
        if not nested_code:
            _nested_tool_executor = None
        floor, check = self._delivery_execution(tool_call, definition, capability)
        store = self._session_store
        identity = self.approval_definition_identity(tool_call.name)
        remember_definition = (
            store is not None and _persist_approval
            and (self.enforce_approvals or not nested_code)
        )
        if remember_definition and store.approval_state_now(tool_call.id) is not None:
            store.remember_pending_approval_execution(tool_call.id, identity)

        def approval_lifecycle(event: str) -> None:
            if event == "approval_start" and remember_definition:
                store.remember_pending_approval_execution(tool_call.id, identity)
            if _lifecycle_sink is not None:
                _lifecycle_sink(event)
        execution_token = uuid.uuid4().hex
        cleanup_binding = (
            self.approval_policy.cleanup_execution_binding
            if self.approval_policy is not None
            else None
        )
        try:
            gate_outcome = await self._approval_gate.run(
                tool_call,
                arguments,
                signal_state,
                lambda current: self._next_abort_generation(current, _scope_signal),
                approval_lifecycle,
                execution_token=execution_token,
                skip_approval=not self.enforce_approvals and (
                    nested_code or _skip_approval or not capability.requires_approval
                ),
                persist_request=_persist_approval,
                capability=capability,
                span=_span, floor=floor, check=check,
            )
            gate_result = gate_outcome.result
            execution_signal = gate_outcome.signal
            approval_origin = gate_outcome.origin
            approved_execution = None
            if self.approval_policy is not None:
                approved_execution = self.approval_policy.consume_execution_binding(
                    execution_token
                )
            if gate_result is not None:
                return await finalize(_legacy_result(gate_result))
        finally:
            if cleanup_binding is not None:
                cleanup_binding(execution_token)
        if check is not None and not check():
            return await finalize(self._delivery_execution_denied())
        check_expected()
        claim_error = self.approval_execution_error(
            tool_call,
            prepared=_pending_execution_claimed,
            owner=_pending_execution_owner,
        )
        if claim_error is not None:
            if claim_error[1] == "duplicate_tool_execution":
                await self._session_store.wait_pending_approval_execution(tool_call.id)
                if (result := self._session_store.tool_result(tool_call.id)) is not None:
                    return await finalize(_legacy_result(result))
            return await finalize(_error_result(claim_error[0], kind=claim_error[1]))
        current = self._current_execution(tool_call)
        if isinstance(current, dict):
            return await finalize(current)
        definition, capability, arguments = current
        if nested_code and not self.is_code_mode_call(tool_call.name):
            return await finalize(_error_result("code tool definition changed", kind="tool_not_allowed"))
        if _scope_signal is not None:
            execution_signal = _scope_signal
            if execution_signal.is_set():
                return await finalize(_legacy_result(_canceled_result(tool_call.id)))
        if _retain_approval_origin:
            self._approval_origins[tool_call.id] = approval_origin
        if _lifecycle_payload_sink is not None:
            _lifecycle_payload_sink(
                "execution_start", {"approval_origin": approval_origin}
            )
        elif _lifecycle_sink is not None:
            _lifecycle_sink("execution_start")
        result = await self._run_tool_handler(
            tool_call, definition, arguments, execution_signal, approved_execution,
            _stream_sink, _lifecycle_sink, _host_environment, _nested_tool_executor,
            _log_path, _background, _capture_output, _code_frame, start_check=check,
        )
        return await finalize(result)

    async def _finalize_result(
        self, tool_call: ToolCall, result: StructuredToolResult, *, nested: bool = False,
        code_frame: bool = False,
    ) -> StructuredToolResult:
        structured = result.get("structuredContent")
        running = isinstance(structured, Mapping) and structured.get("status") == "running"
        terminal_agent = tool_call.name.casefold() == "agent" and not running
        output_limit = (
            max(self.max_output_chars, MIN_AGENT_RECEIPT_BYTES)
            if terminal_agent
            else max(self.max_output_chars, 65536) if nested
            else inner_text_limit(result["content"]) if code_frame
            else self.max_output_chars
        )
        normalized = await _normalize_result_async(result, output_limit, spill=lambda texts: (
            self.spills.awrite_text_group(tool_call.name, tool_call.id, texts)))
        return _apply_error_governance(normalized, tool_call.name)

    @staticmethod
    def _delivery_execution_denied() -> StructuredToolResult:
        return _error_result("tool execution denied: delivery tool policy changed", kind="denied")

    async def _run_tool_handler(
        self,
        tool_call: ToolCall,
        definition: ToolDefinition,
        arguments: dict[str, Any],
        execution_signal: ToolAbortSignal,
        approved_execution: ApprovedExecution | None,
        _stream_sink: ToolStreamSink | None = None,
        _lifecycle_sink: ToolLifecycleSink | None = None,
        _host_environment: Mapping[str, str] | None = None,
        _nested_tool_executor: NestedToolExecutor | None = None,
        _log_path: str | Path | None = None,
        _background: bool = False,
        _capture_output: bool = False,
        _code_frame: bool = False,
        start_check: Callable[[], bool] | None = None,
    ) -> StructuredToolResult:
        stream_publisher = (
            _ToolCallStreamPublisher(tool_call, execution_signal, _stream_sink)
            if _stream_sink is not None
            else None
        )
        execution_context = ToolExecutionContext(
            tool_call,
            self._agent_runner,
            _lifecycle_sink,
            approved_execution,
            host_environment={} if _host_environment is None else _host_environment,
            nested_tool_executor=_nested_tool_executor, code_frame=_code_frame,
        )
        handler = bind_execution_context(definition.handler, execution_context)
        execution_arguments = build_execution_arguments(
            arguments,
            log_path=_log_path,
            background=_background,
            capture_output=_capture_output,
        )
        result = await run_handler_with_abort(
            handler,
            execution_arguments,
            execution_signal,
            stream_publisher,
            tool_call.id,
            before_start=(lambda: None if start_check() else self._delivery_execution_denied())
            if start_check is not None else None,
        )
        if (
            isinstance(approved_execution, ApprovedPathExecution)
            and not execution_context.path_binding_consumed
        ):
            result = ToolResult(
                tool_call.id,
                "approved path binding was not consumed by the shared opener",
                True,
            )
        if isinstance(result, ToolResult):
            if result.tool_call_id != tool_call.id:
                normalized_result = _error_result(
                    f"tool result id mismatch: expected {tool_call.id}, "
                    f"got {result.tool_call_id}",
                    kind="invalid_result",
                )
            else:
                normalized_result = _legacy_result(result)
        elif isinstance(result, Mapping):
            try:
                normalized_result = validate_tool_result(result)
            except ValueError as exc:
                normalized_result = _error_result(
                    f"invalid tool handler result: {exc}",
                    kind="invalid_result",
                )
        elif isinstance(result, str):
            normalized_result = _success_result(text_block(result))
        else:
            normalized_result = _error_result(
                "invalid tool handler result: expected str or structured tool result",
                kind="invalid_result",
            )
        return normalized_result

    def peek_approval_origin(self, tool_call_id: str) -> str | None:
        return self._approval_origins.get(tool_call_id)

    def take_approval_origin(self, tool_call_id: str) -> str | None:
        return self._approval_origins.pop(tool_call_id, None)

    async def abort_approval(
        self, tool_call: ToolCall
    ) -> ApprovalDecision | None:
        """Abort an unresolved approval without replacing a concurrent decision."""
        if self.approval_policy is None:
            return None
        try:
            capability = self.resolve_call(tool_call.name, tool_call.arguments)
        except (KeyError, UnknownToolAction, InvalidActionArguments, TypeError, ValueError):
            try:
                self.approval_policy.abort(tool_call.id)
            except RuntimeError:
                pass
            return None
        try:
            return await self.approval_policy.abort_or_winner(
                tool_call.id, capability=capability
            )
        except RuntimeError:
            return None

    async def _arbitrate_abort(
        self,
        tool_call: ToolCall,
        signal_state: ToolAbortSignal,
        scope_signal: ToolAbortSignal | None = None,
    ) -> tuple[ToolAbortSignal, StructuredToolResult | None]:
        winner = await self.abort_approval(tool_call)
        if winner is ApprovalDecision.ALLOW:
            signal_state = self._next_abort_generation(signal_state, scope_signal)
            if _signal_is_set(signal_state):
                return signal_state, _legacy_result(_canceled_result(tool_call.id))
            return signal_state, None
        if winner is ApprovalDecision.DENY:
            return signal_state, _error_result("tool execution denied", kind="denied")
        return signal_state, _legacy_result(_canceled_result(tool_call.id))

    def _next_abort_generation(
        self,
        signal_state: ToolAbortSignal,
        scope_signal: ToolAbortSignal | None = None,
    ) -> ToolAbortSignal:
        if scope_signal is not None:
            return scope_signal
        if self.abort_signal is signal_state:
            self.abort_signal = self._abort_registry.new_generation()
        return self.abort_signal

    def verify_cwd_identity(self, *, allow_removed: bool = False) -> None:
        """Fail closed if the pathname names a directory other than the captured cwd."""

        try:
            cwd_fd = self._open_cwd()
        except SessionCwdRemoved:
            if allow_removed:
                return
            raise
        os.close(cwd_fd)

    open_verified_directory = staticmethod(open_verified_directory)

    def _open_cwd(self) -> int:
        return open_session_cwd(self.cwd, self._cwd_identity)
