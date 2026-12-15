"""Closed facts and ordered capture for directly observed native tool effects."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from secrets import token_hex
from typing import Literal, get_args, get_origin, get_type_hints
from urllib.parse import unquote, urlsplit

from .attempt_output import TELEMETRY_RECORD_PREFIX_BYTES, AttemptOutput
from .capture_sender import sender_for
from .owner import CaptureOwner

EffectTerminal = Literal["success", "refused", "failed", "cancelled", "partial"]
EffectKind = Literal["process", "file", "network", "external_tool", "child", "store"]

@dataclass(frozen=True, slots=True)
class EffectLink:
    tool_activity_id: str
    tool_call_id: str

@dataclass(frozen=True, slots=True)
class NormalizedPath:
    anchor: Literal["cwd", "home", "absolute", "relative"]
    segments: tuple[str, ...]

@dataclass(frozen=True, slots=True)
class RedactedUrl:
    scheme: Literal["http", "https"]
    host: str
    port_class: Literal["default", "non_default"]
    path_segments: tuple[str, ...]
    query_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProcessEffectSpec:
    kind: Literal["process"]
    operation: Literal["execute"]
    argv_class: Literal["shell"]
    cwd: NormalizedPath
    env_names: tuple[str, ...]
    background: Literal[False]

@dataclass(frozen=True, slots=True)
class FileEffectSpec:
    kind: Literal["file"]
    operation: Literal["edit"]
    path: NormalizedPath
    publication: Literal["atomic_replace"]
    replacement_count: int
    bytes_before: int
    bytes_after: int

@dataclass(frozen=True, slots=True)
class NetworkEffectSpec:
    kind: Literal["network"]
    operation: Literal["request"]
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"]
    url: RedactedUrl
    request_ordinal: int
    address_index: int
    private_target: bool

@dataclass(frozen=True, slots=True)
class ExternalToolEffectSpec:
    kind: Literal["external_tool"]
    operation: Literal["mcp_call"]
    server: str
    tool: str
    generation: int
    request_disposition: Literal["submitted", "refused"]

ChildRefusalClass = Literal[
    "invalid_prompt", "invalid_description", "model_policy", "plan_mode",
    "invalid_max_turns", "directory_prepare", "invalid_background",
    "nesting_limit", "external_harness_selection", "backend_resolution",
    "held_backend", "mcp_setup",
]

@dataclass(frozen=True, slots=True)
class ChildAdmissionRefusalSpec:
    kind: Literal["child"]
    operation: Literal["spawn"]
    shape: Literal["admission_refusal"]
    refusal_class: ChildRefusalClass

@dataclass(frozen=True, slots=True)
class ChildSubmittedSpawnSpec:
    kind: Literal["child"]
    operation: Literal["spawn"]
    shape: Literal["submitted_spawn"]
    preset: str
    background: bool
    model: str
    harness: str | None
    child_depth: int

StoreMutationLabel = Literal[
    "refresh", "branch_operation", "append_message", "append_message_with_approvals",
    "append_child_run_started", "append_approval_history", "append_client_delivery",
    "deliver_client_steering", "drop_client_steering", "append_wake_start",
    "append_turn_end", "record_notification_delivery", "present_notifications",
    "warm_step_delivery", "commit_delivery_input", "stage_delivery_request",
    "acknowledge_staged_delivery", "admit_step_delivery_terminal",
    "settle_step_delivery_terminal", "drain_step_delivery_terminal",
    "accept_explicit_finish", "cancel_explicit_child", "explicit_finish_report",
    "terminal_transition", "idle_nudge_eligible", "resolve_approval", "set_bash_cwd",
    "mark_agent_cancelled", "allocate_agent_index", "register_agent_child",
    "checkpoint_external_child", "select_child_accounts", "switch_child_model",
    "record_provider_switch", "record_worktree_state", "child_turns",
    "reserve_question_settlement", "child_questions", "child_activity",
    "child_suspension", "repair_child_interruption", "close_child_approval_history",
    "append_agent_notification_if_absent", "append_child_recovered",
    "finish_agent_child", "finish_agent_parent", "ensure_turn_limit_handoff",
    "finish_agent_lifecycle", "update_agent_lifecycle_result", "append_pending_prompt",
]

@dataclass(frozen=True, slots=True)
class StoreEffectSpec:
    kind: Literal["store"]
    operation: Literal["mutation"]
    mutation: StoreMutationLabel


@dataclass(frozen=True, slots=True)
class ProcessStarted:
    pid: int

@dataclass(frozen=True, slots=True)
class NetworkResponseObserved:
    status: int
    redirect: bool

@dataclass(frozen=True, slots=True)
class NetworkBodyObserved:
    received_bytes: int
    decoded_bytes: int

@dataclass(frozen=True, slots=True)
class ChildAllocated:
    child_instance_id: str

@dataclass(frozen=True, slots=True)
class ChildStarted:
    spawn_state: Literal["running"]

EffectProgressFacts = ProcessStarted | NetworkResponseObserved | NetworkBodyObserved | ChildAllocated | ChildStarted


@dataclass(frozen=True, slots=True)
class ProcessSuccess:
    terminal: Literal["success"]
    exit_code: Literal[0]
    duration_ns: int

@dataclass(frozen=True, slots=True)
class ProcessFailed:
    terminal: Literal["failed"]
    failure: Literal["spawn", "exit", "timeout", "output_pipe"]
    exit_code: int | None
    signal: int | None
    timed_out: bool
    duration_ns: int

@dataclass(frozen=True, slots=True)
class ProcessCancelled:
    terminal: Literal["cancelled"]
    exit_code: int | None
    signal: int | None
    duration_ns: int

@dataclass(frozen=True, slots=True)
class FileSuccess:
    terminal: Literal["success"]
    durability: Literal["durable"]

@dataclass(frozen=True, slots=True)
class FileFailed:
    terminal: Literal["failed"]
    failure: Literal["concurrent_change", "publication_failed"]

@dataclass(frozen=True, slots=True)
class FileCancelled:
    terminal: Literal["cancelled"]

@dataclass(frozen=True, slots=True)
class FilePartial:
    terminal: Literal["partial"]
    partial_reason: Literal["publication_outcome_unknown", "published_not_durable"]

@dataclass(frozen=True, slots=True)
class NetworkSuccess:
    terminal: Literal["success"]
    status: int
    received_bytes: int
    decoded_bytes: int
    duration_ns: int

@dataclass(frozen=True, slots=True)
class NetworkFailed:
    terminal: Literal["failed"]
    failure: Literal[
        "connect", "timeout", "http_status", "redirect_missing_location",
        "redirect_limit", "decode", "flush", "request",
    ]
    status: int | None
    received_bytes: int
    decoded_bytes: int
    duration_ns: int

@dataclass(frozen=True, slots=True)
class NetworkCancelled:
    terminal: Literal["cancelled"]
    status: int | None
    received_bytes: int
    decoded_bytes: int
    duration_ns: int

@dataclass(frozen=True, slots=True)
class NetworkPartial:
    terminal: Literal["partial"]
    partial_reason: Literal["response_safety_ceiling"]
    status: int
    received_bytes: int
    decoded_bytes: int
    duration_ns: int

@dataclass(frozen=True, slots=True)
class ExternalToolSuccess:
    terminal: Literal["success"]

@dataclass(frozen=True, slots=True)
class ExternalToolRefused:
    terminal: Literal["refused"]
    refusal: Literal["unavailable"]

@dataclass(frozen=True, slots=True)
class ExternalToolFailed:
    terminal: Literal["failed"]
    failure: Literal["error_result", "exception"]

@dataclass(frozen=True, slots=True)
class ExternalToolCancelled:
    terminal: Literal["cancelled"]

@dataclass(frozen=True, slots=True)
class ChildAdmissionRefused:
    terminal: Literal["refused"]
    refusal_class: ChildRefusalClass

@dataclass(frozen=True, slots=True)
class ChildSpawnSuccess:
    terminal: Literal["success"]
    child_state: Literal["running", "completed"]

@dataclass(frozen=True, slots=True)
class ChildSpawnFailed:
    terminal: Literal["failed"]
    child_state: Literal["failed"]
    failure: Literal["setup", "foreground"]

@dataclass(frozen=True, slots=True)
class ChildSpawnCancelled:
    terminal: Literal["cancelled"]
    child_state: Literal["cancelled"]

@dataclass(frozen=True, slots=True)
class ChildSpawnPartial:
    terminal: Literal["partial"]
    partial_reason: Literal["child_committed_setup_incomplete"]
    child_state: Literal["running"]

@dataclass(frozen=True, slots=True)
class StoreCommitted:
    terminal: Literal["success"]
    generation_before: int
    generation_after: int
    committed_rows: int
    duplicate: bool

@dataclass(frozen=True, slots=True)
class StoreNoCommitFailed:
    terminal: Literal["failed"]
    failure: Literal["submission", "generation_conflict", "mutation"]

@dataclass(frozen=True, slots=True)
class StoreCancelledBeforeSubmission:
    terminal: Literal["cancelled"]

EffectSpec = (
    ProcessEffectSpec | FileEffectSpec | NetworkEffectSpec | ExternalToolEffectSpec
    | ChildAdmissionRefusalSpec | ChildSubmittedSpawnSpec | StoreEffectSpec
)
EffectTerminalFacts = (
    ProcessSuccess | ProcessFailed | ProcessCancelled | FileSuccess | FileFailed | FileCancelled | FilePartial
    | NetworkSuccess | NetworkFailed | NetworkCancelled | NetworkPartial
    | ExternalToolSuccess | ExternalToolRefused | ExternalToolFailed | ExternalToolCancelled
    | ChildAdmissionRefused | ChildSpawnSuccess | ChildSpawnFailed | ChildSpawnCancelled | ChildSpawnPartial
    | StoreCommitted | StoreNoCommitFailed | StoreCancelledBeforeSubmission
)

_PROGRESS = {
    ProcessEffectSpec: (ProcessStarted,),
    NetworkEffectSpec: (NetworkResponseObserved, NetworkBodyObserved),
    ChildSubmittedSpawnSpec: (ChildAllocated, ChildStarted),
}
_TERMINALS = {
    ProcessEffectSpec: (ProcessSuccess, ProcessFailed, ProcessCancelled),
    FileEffectSpec: (FileSuccess, FileFailed, FileCancelled, FilePartial),
    NetworkEffectSpec: (NetworkSuccess, NetworkFailed, NetworkCancelled, NetworkPartial),
    ExternalToolEffectSpec: (ExternalToolSuccess, ExternalToolRefused, ExternalToolFailed, ExternalToolCancelled),
    ChildAdmissionRefusalSpec: (ChildAdmissionRefused,),
    ChildSubmittedSpawnSpec: (ChildSpawnSuccess, ChildSpawnFailed, ChildSpawnCancelled, ChildSpawnPartial),
    StoreEffectSpec: (StoreCommitted, StoreNoCommitFailed, StoreCancelledBeforeSubmission),
}
_SCHEMA = {
    cls: get_type_hints(cls) for cls in (
        *get_args(EffectSpec), *get_args(EffectProgressFacts), *get_args(EffectTerminalFacts),
        EffectLink, NormalizedPath, RedactedUrl,
    )
}
_ACTIVITY_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_EFFECT_ID = re.compile(r"effect_[0-9a-f]{24}")
_LIMIT = TELEMETRY_RECORD_PREFIX_BYTES


def _typed(annotation, value, *, wire: bool, redacted: bool, budget: list[int]):
    budget[0] -= 8
    if budget[0] < 0:
        raise ValueError
    args = get_args(annotation)
    origin = get_origin(annotation)
    if origin is Literal:
        if not any(type(value) is type(item) and value == item for item in args):
            raise ValueError
    elif origin is tuple:
        if type(value) is not (list if wire else tuple) or len(value) > budget[0] // 8:
            raise ValueError
        return tuple(_typed(args[0], item, wire=wire, redacted=redacted, budget=budget) for item in value)
    elif annotation in _SCHEMA:
        return _facts(annotation, value, wire=wire, redacted=redacted, budget=budget)
    elif args:  # The only remaining schema forms are nullable scalar types.
        if value is not None:
            return _typed(args[0], value, wire=wire, redacted=redacted, budget=budget)
    elif type(value) is not annotation:
        raise ValueError
    elif annotation is int:
        # Charge a conservative decimal representation size, not an extra semantic range.
        budget[0] -= value.bit_length() // 3 + 1
        if value < 0 or budget[0] < 0:
            raise ValueError
    elif annotation is str:
        if len(value) > budget[0]:
            raise ValueError
        budget[0] -= len(value.encode("utf-8"))
        if budget[0] < 0:
            raise ValueError
    return value


def _facts(cls, value, *, wire: bool = False, redacted: bool = False, budget: list[int] | None = None):
    fields = _SCHEMA[cls]
    if wire:
        if type(value) is not dict or value.keys() != fields.keys():
            raise ValueError
    elif type(value) is not cls:
        raise ValueError
    if budget is None:
        budget = [_LIMIT - 1024]  # Leave room for envelope and field names in AttemptOutput.
    data = {
        key: _typed(annotation, value[key] if wire else getattr(value, key),
                    wire=wire, redacted=redacted, budget=budget)
        for key, annotation in fields.items()
    }
    result = cls(**data) if wire else value
    if cls is EffectLink:
        if not _ACTIVITY_ID.fullmatch(result.tool_activity_id) or not result.tool_call_id:
            raise ValueError
        if redacted and len(result.tool_call_id.encode("utf-8")) > 512:
            raise ValueError
    elif cls is NormalizedPath:
        if len(result.segments) > 64 or any(x in {"", ".", ".."} or "/" in x for x in result.segments):
            raise ValueError
    elif cls is RedactedUrl:
        if not result.host or any(x in result.host for x in "@/?#"):
            raise ValueError
        if tuple(sorted(set(result.query_keys))) != result.query_keys:
            raise ValueError
    elif cls is ProcessEffectSpec and tuple(sorted(set(result.env_names))) != result.env_names or cls is ProcessStarted and not result.pid or cls is FileEffectSpec and not result.replacement_count:
        raise ValueError
    elif cls in (NetworkResponseObserved, NetworkSuccess, NetworkFailed, NetworkCancelled, NetworkPartial):
        if result.status is not None and not (
            (200 <= result.status <= 399) if cls is NetworkSuccess else (100 <= result.status <= 599)
        ):
            raise ValueError
    return result


def _terminal_allowed(spec: EffectSpec, facts: EffectTerminalFacts) -> bool:
    if type(facts) not in _TERMINALS[type(spec)]:
        return False
    if isinstance(spec, ExternalToolEffectSpec):
        return (spec.request_disposition == "refused") == (type(facts) is ExternalToolRefused)
    if isinstance(spec, ChildAdmissionRefusalSpec):
        return isinstance(facts, ChildAdmissionRefused) and spec.refusal_class == facts.refusal_class
    return True


def _record(spec: EffectSpec, link: EffectLink, facts: object) -> dict:
    return {"activity": "effect", "effect_schema": 1, "kind": spec.kind, "operation": spec.operation,
            "link": asdict(link), "facts": asdict(facts)}


class EffectHandle:
    """Offer bounded facts to one ordered lane; disabled handles ignore all offers."""

    def __init__(self, output: AttemptOutput | None = None, spec: EffectSpec | None = None,
                 link: EffectLink | None = None) -> None:
        self._output = output
        self._spec = spec
        self._link = link
        self._next = 0
        self._finished: EffectTerminalFacts | None = None

    def observe(self, facts: EffectProgressFacts) -> None:
        if self._output is None or self._spec is None or self._link is None:
            return
        try:
            allowed = _PROGRESS.get(type(self._spec), ())
            if self._finished is not None or self._next >= len(allowed) or type(facts) is not allowed[self._next]:
                raise ValueError
            _facts(type(facts), facts)
            self._output.observe("observed", _record(self._spec, self._link, facts))
            self._next += 1
        except (TypeError, ValueError, AttributeError):
            self._output.reject_record()

    def finish(self, facts: EffectTerminalFacts) -> None:
        if self._output is None or self._spec is None or self._link is None:
            return
        try:
            if not _terminal_allowed(self._spec, facts):
                raise ValueError
            _facts(type(facts), facts)
            if self._finished is not None:
                if facts != self._finished:
                    raise ValueError
                return
            self._output.observe("terminal_facts", _record(self._spec, self._link, facts))
            self._finished = facts
            self._output.finish(facts.terminal)
        except (TypeError, ValueError, AttributeError):
            self._output.reject_record()
            if self._finished is None:
                self._output.discard()
                self._output = None


def _open_effect(home: Path, owner: CaptureOwner, spec: EffectSpec, link: EffectLink) -> EffectHandle:
    try:
        if type(spec) not in _TERMINALS:
            raise ValueError
        budget = [_LIMIT - 1024]
        _facts(type(spec), spec, budget=budget)
        _facts(EffectLink, link, budget=budget)
    except (TypeError, ValueError, AttributeError):
        sender_for(home).count("content_invalid")
        return EffectHandle()
    output = AttemptOutput(home, owner, f"effect_{token_hex(12)}", _record(spec, link, spec), None, None, activity=True)
    if not output.admitted:
        return EffectHandle()
    return EffectHandle(output, spec, link)


def normalize_path(path: str, *, cwd: str, home: str) -> NormalizedPath:
    """Classify an already bound path lexically, without looking at the filesystem."""
    if max(len(path), len(cwd), len(home)) > _LIMIT:
        return NormalizedPath("relative", ("..",))  # Invalid, never enqueued.
    path = posixpath.normpath(path)
    for anchor, prefix in (("cwd", cwd), ("home", home)):
        if prefix:
            prefix = posixpath.normpath(prefix)
            if path == prefix or path.startswith(prefix.rstrip("/") + "/"):
                suffix = path[len(prefix):].strip("/")
                return NormalizedPath(anchor, tuple(suffix.split("/")) if suffix else ())
    return NormalizedPath("absolute" if path.startswith("/") else "relative",
                          tuple(s for s in path.split("/") if s != "" and s != "."))


def normalize_url(url: str, query: Mapping[str, str] | None) -> RedactedUrl:
    """Keep only lexical facts about the logical URL, never the pinned dial URL."""
    if len(url) > _LIMIT or query is not None and len(query) > _LIMIT // 8:
        return RedactedUrl("http", "", "default", (), ())  # Invalid, never enqueued.
    parts = urlsplit(url)
    keys = {unquote(pair.partition("=")[0].replace("+", " ")) for pair in parts.query.split("&") if pair}
    if query:
        if any(type(key) is not str or len(key) > _LIMIT for key in query):
            return RedactedUrl("http", "", "default", (), ())
        keys.update(query)
    return RedactedUrl(parts.scheme, parts.hostname or "",
                       "default" if parts.port in (None, 443 if parts.scheme == "https" else 80) else "non_default",
                       tuple(unquote(part) for part in parts.path.split("/") if part), tuple(sorted(keys)))


def is_effect_group(attempt: str) -> bool:
    return _EFFECT_ID.fullmatch(attempt) is not None


def _decode_record(row: object, *, redacted: bool):
    if type(row) is not dict or row.keys() != {"disposition", "record_ordinal", "observed_ns", "value"}:
        raise ValueError
    for key in ("record_ordinal", "observed_ns"):
        _typed(int, row[key], wire=True, redacted=redacted, budget=[32])
    value = row["value"]
    if type(value) is not dict or value.keys() != {"activity", "effect_schema", "kind", "operation", "link", "facts"}:
        raise ValueError
    if value["activity"] != "effect" or type(value["effect_schema"]) is not int or value["effect_schema"] != 1:
        raise ValueError
    link = _facts(EffectLink, value["link"], wire=True, redacted=redacted)
    specs = tuple(cls for cls in _TERMINALS if all(
        value[key] == get_args(_SCHEMA[cls][key])[0] for key in ("kind", "operation")
    ))
    phase = row["disposition"]
    if phase == "open":
        choices = specs
    elif phase == "observed":
        choices = tuple(fact for spec in specs for fact in _PROGRESS.get(spec, ()))
    elif phase == "terminal_facts":
        choices = tuple(fact for spec in specs for fact in _TERMINALS[spec])
    else:
        raise ValueError
    for cls in choices:
        try:
            facts = _facts(cls, value["facts"], wire=True, redacted=redacted)
        except (TypeError, ValueError):
            continue
        return phase, row["record_ordinal"], value["kind"], value["operation"], link, facts
    raise ValueError


def validate_effect_batch(rows: object) -> None:
    """Reject malformed typed records before any batch reaches durable storage."""
    if type(rows) is not list or len(rows) > 4:
        raise ValueError
    for row in rows:
        _decode_record(row, redacted=False)


def _redacted_value(node: object, depth: int = 0) -> object:
    # Canonical v2 preserves duplicate members; do not collapse them to a dict.
    if depth > 6:
        raise ValueError
    if not isinstance(node, list):
        return node
    tag, members = node
    if tag == "a":
        return [_redacted_value(child, depth + 1) for child in members]
    if tag == "o":
        output = {}
        for _, key, child in members:
            if key in output:
                raise ValueError
            output[key] = _redacted_value(child, depth + 1)
        return output
    raise ValueError


def validate_redacted_effect_batch(node: object) -> None:
    rows = _redacted_value(node)
    if type(rows) is not list or len(rows) > 4:
        raise ValueError
    for row in rows:
        _decode_record(row, redacted=True)


def validate_effect_series(rows: tuple, terminal: str) -> None:
    """Check complete-series invariants that may span receiver batches."""
    if not 2 <= len(rows) <= 4:
        raise ValueError
    phase, ordinal, kind, operation, link, spec = _decode_record(_redacted_value(rows[0]), redacted=True)
    if phase != "open" or ordinal != 0:
        raise ValueError
    for index, row in enumerate(rows[1:], 1):
        phase, ordinal, *identity, facts = _decode_record(_redacted_value(row), redacted=True)
        if ordinal != index or identity != [kind, operation, link]:
            raise ValueError
        if index == len(rows) - 1:
            if phase != "terminal_facts" or not _terminal_allowed(spec, facts) or facts.terminal != terminal:
                raise ValueError
        else:
            allowed = _PROGRESS.get(type(spec), ())
            if phase != "observed" or index > len(allowed) or type(facts) is not allowed[index - 1]:
                raise ValueError
