"""Closed scalar facts shared by the producer and the receiver."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal, get_args

from .capture_client import CHILD_RUN_ID, _unique_fields
from .owner import CaptureOwner, HomeOwner, SessionOwner, owner_from_wire, owner_to_wire

MAX_RECORDS = 256
MAX_RECORD_BYTES = 16 * 1024
MAX_OPERATION_BYTES = 64 * 1024
MAX_BATCH_BYTES = MAX_RECORD_BYTES + 4096


ChildRefusalClass = Literal[
    "invalid_prompt", "invalid_description", "model_policy", "plan_mode",
    "invalid_max_turns", "directory_prepare", "invalid_background",
    "nesting_limit", "external_harness_selection", "backend_resolution",
    "held_backend", "mcp_setup", "model_unavailable",
]


class NotificationKind(StrEnum):
    AGENT_COMPLETION = 'agent_completion'
    CHILD_IDLE = 'child_idle'
    CHILD_HOLD = 'child_hold'
    CHILD_STALL = 'child_stall'
    CHILD_RECOVERED = 'child_recovered'
    CHILD_SUSPENDED = 'child_suspended'
    CHILD_QUESTION = 'child_question'
    CHILD_QUESTION_WITHDRAWN = 'child_question_withdrawn'
    PROJECT_INBOX = 'project_inbox'
    TASK_EXITED = 'task_exited'
    WATCH_RESULT = 'watch_result'
    FLEET_MESSAGE = 'fleet_message'
    OTHER = 'other'


class ResumeBranch(StrEnum):
    DEFAULT = 'default'
    EXPLICIT = 'explicit'
    CONSERVATIVE = 'conservative'
    ADOPTED = 'adopted'


class ResumeNotice(StrEnum):
    REPO_INSTRUCTIONS_IGNORED = 'repo_instructions_ignored'
    PROJECT_INSTRUCTIONS_CHANGED = 'project_instructions_changed'
    PROJECT_INSTRUCTIONS_REMOVED = 'project_instructions_removed'
    LEGACY_SKILL_INDEX = 'legacy_skill_index'
    IDENTITY_SEED_FAILED = 'identity_seed_failed'
    INSTRUCTION_BUDGET = 'instruction_budget'
    MEMORY_BUDGET = 'memory_budget'
    MEMORY_UNAVAILABLE = 'memory_unavailable'
    OTHER = 'other'


class Kind(StrEnum):
    SESSION = 'session'
    TURN = 'turn'
    CONTEXT = 'context'
    COMPACTION = 'compaction'
    SUMMARY = 'summary'
    MODEL = 'logical_call'
    ATTEMPT = 'provider_attempt'
    APPROVAL = 'approval'
    TOOL = 'tool'
    PROCESS = 'process'
    NETWORK = 'network'
    STORE = 'store'
    CHILD = 'child'
    NOTIFICATION = 'notification'
    RETENTION = 'retention'
    RECLAIM = 'reclaim'
    PUBLICATION = 'publication'
    RESTART = 'restart'
    OWNER_TRANSITION = 'owner_transition'


class Decision(StrEnum):
    ACCEPTED = 'accepted'
    BUDGET_REFUSED = 'budget_refused'
    CAPACITY_REFUSED = 'capacity_refused'
    QUEUE_REFUSED = 'queue_refused'
    POLICY_REFUSED = 'policy_refused'
    INCLUDED = 'included'
    EXCLUDED_ROLE = 'excluded_role'
    EXCLUDED_BRANCH = 'excluded_branch'
    EXCLUDED_SUPERSEDED = 'excluded_superseded'
    TOOL_RESULT_TRUNCATED = 'tool_result_truncated'
    TAIL_TRUNCATED = 'tail_truncated'
    CACHE_BREAK = 'cache_break'
    EVICTION_MARKER = 'eviction_marker'
    EVICTION_REUSED = 'eviction_reused'
    FACT_FLOOR = 'fact_floor'
    EVICTION_FALLBACK = 'eviction_fallback'
    NOTIFICATION_INCLUDED = 'notification_included'
    NOTIFICATION_PENDING = 'notification_pending'
    CHECKPOINT = 'checkpoint'
    CHECKPOINT_BUSY = 'checkpoint_busy'
    REPLACEMENT = 'replacement'
    FORCE = 'force'
    COMPACTION_REQUIRED = 'compaction_required'
    COMPACTION_SKIPPED = 'compaction_skipped'
    RETRY = 'retry'
    ATTEMPT_OPENED = 'attempt_opened'
    PROBE_OPENED = 'probe_opened'
    RETRY_EXHAUSTED = 'retry_exhausted'
    HOLD = 'hold'
    HOLD_OUTWAITED = 'hold_outwaited'
    ACCOUNT_PIN_REUSED = 'account_pin_reused'
    ACCOUNT_PIN_COMMITTED = 'account_pin_committed'
    ACCOUNT_UNPINNED = 'account_unpinned'
    ACCOUNT_SWITCH = 'account_switch'
    MODEL_SWITCH = 'model_switch'
    RESET = 'reset'
    REPLAY = 'replay'
    STALL = 'stall'
    SESSIONS_PROTECTED = 'sessions_protected'
    DENY_RULE = 'deny_rule'
    ASK_RULE = 'ask_rule'
    ALLOW_RULE = 'allow_rule'
    SESSION_GRANT = 'session_grant'
    DEFAULT_POLICY = 'default_policy'
    HEADLESS_ASK_DENIED = 'headless_ask_denied'
    BINDING_UNAVAILABLE = 'binding_unavailable'
    USER_RESOLUTION = 'user_resolution'
    ABORT_RACE = 'abort_race'
    CLEANUP = 'cleanup'
    CANCEL = 'cancel'
    CANCEL_PERSISTED = 'cancel_persisted'
    RESUME = 'resume'
    RESTART = 'restart'
    DELETE = 'delete'
    RECLAIM = 'reclaim'
    PUBLISH = 'publish'
    NOT_OBSERVABLE = 'not_observable'
    ACKNOWLEDGE = 'acknowledge'
    SCHEDULE = 'schedule'


class Result(StrEnum):
    SUCCESS = 'success'
    FAILED = 'failed'
    REFUSED = 'refused'
    CANCELLED = 'cancelled'
    INTERRUPTED = 'interrupted'
    TURN_LIMIT = 'turn_limit'
    AUTHORIZED = 'authorized'
    ASK_REQUIRED = 'ask_required'
    SOURCE_ABSENT = 'source_absent'
    SOURCE_REPLACED = 'source_replaced'


class ProviderTerminal(StrEnum):
    SUCCESS = 'success'
    TRANSPORT_ERROR = 'transport_error'
    CANCELLED = 'cancelled'
    GENERATOR_CLOSED = 'generator_closed'
    FRAME_REJECTED = 'frame_rejected'
    UPSTREAM_STATUS = 'upstream_status'
    HEADER_REJECTED = 'header_rejected'
    AUTH_REPLAY = 'auth_replay'
    TRANSIENT_REPLAY = 'transient_replay'
    CONNECT_REPLAY = 'connect_replay'
    CLIENT_DISCONNECTED = 'client_disconnected'
    CLOSING = 'closing'
    PARTIAL = 'partial'
    FAILED = 'failed'
    REFUSED = 'refused'
    TIMEOUT = 'timeout'
    PROCESS_EXIT = 'process_exit'
    OTHER = 'other'


class RetryReason(StrEnum):
    SUBSCRIPTION_LIMIT = 'subscription_limit'
    ACCOUNT_LOCK_TIMEOUT = 'account_lock_timeout'
    SERVER_ERROR = 'server_error'
    TIMEOUT = 'timeout'
    TRANSPORT_ERROR = 'transport_error'
    HTTP_ERROR = 'http_error'
    STREAM_ERROR = 'stream_error'
    STREAM_STALL = 'stream_stall'
    INVALID_REQUEST_ERROR = 'invalid_request_error'
    RATE_LIMIT_ERROR = 'rate_limit_error'
    OVERLOADED_ERROR = 'overloaded_error'
    BACKEND_ERROR = 'backend_error'
    OTHER = 'other'


class RetryStage(StrEnum):
    SELECTED = 'selected'
    WAIT = 'wait'


class ApprovalBinding(StrEnum):
    NONE = 'none'
    PATH = 'path'
    CWD = 'cwd'
    OTHER = 'other'


class ApprovalScope(StrEnum):
    UNSCOPED = 'unscoped'
    SCOPED = 'scoped'
    OTHER = 'other'


class Dimension(StrEnum):
    ZETA = 'zeta'
    BUILD = 'build'
    DIRTY = 'dirty'
    PYTHON = 'python'
    PLATFORM = 'platform'
    SESSION_EPOCH = 'writer_epoch'
    TELEMETRY_SCHEMA = 'telemetry_schema'
    PAGE_SIZE = 'page_size'
    FACT_SCHEMA = 'fact_schema'
    REDACTION = 'redaction'
    ADAPTER = 'adapter'
    SERIALIZER = 'serializer'
    MODEL = 'model'
    PROVIDER = 'provider'
    ACCOUNT = 'account'
    ENDPOINT = 'endpoint'
    METHOD = 'method'
    MEDIA_TYPE = 'media_type'
    SANDBOX = 'sandbox'
    TOOL_REGISTRY = 'tool_registry'
    BEHAVIOR = 'behavior'
    PROFILE = 'profile'
    SKILL = 'skill'
    SKILL_CATALOG = 'skill_catalog'
    AGENT_CATALOG = 'agent_catalog'
    INSTRUCTION = 'instruction'
    TOOL_SCHEMA = 'tool_schema'


@dataclass(frozen=True, slots=True)
class Operation:
    kind: Kind
    parent_id: str | None = None
    turn_id: str | None = None
    turn_number: int | None = None
    subject_owner: SessionOwner | None = None
    current_owner: SessionOwner | None = None
    attempt_ordinal: int | None = None


@dataclass(frozen=True, slots=True)
class OwnerTransitionSpec:
    subject_owner: SessionOwner
    current_owner: SessionOwner | None
    observed_at_ns: int

    @property
    def kind(self) -> Kind:
        return Kind.OWNER_TRANSITION


type OperationSpec = Operation | OwnerTransitionSpec


@dataclass(frozen=True, slots=True)
class DecisionFact:
    trigger: Decision
    before: int | None = None
    after: int | None = None
    retry_reason: RetryReason | None = None
    delay_ms: int | None = None
    provider_code: str | None = None
    binding: ApprovalBinding | None = None
    scope: ApprovalScope | None = None
    child_refusal: ChildRefusalClass | None = None
    resume_branch: ResumeBranch | None = None
    resume_notice: ResumeNotice | None = None
    assistant_reset: bool | None = None
    retry_stage: RetryStage | None = None
    notification_kind: NotificationKind | None = None
    deleted_rows: int | None = None
    reclaimed_pages: int | None = None


class FallbackReason(StrEnum):
    EMPTY_SUMMARY = 'empty_summary'
    NON_REDUCING = 'non_reducing'


@dataclass(frozen=True, slots=True)
class PhaseFact:
    name: Literal['dispatch', 'wait', 'execute', 'chunk', 'map', 'reduce', 'fallback', 'cleanup']
    start_ns: int
    end_ns: int
    chunk_count: int | None = None
    fallback_reason: FallbackReason | None = None


class InstructionComponent(StrEnum):
    DEFAULT_CONTEXT = 'default_context'
    IDENTITY = 'identity'
    SKILL_INDEX = 'skill_index'
    PROJECT_MEMORY = 'project_memory'
    CHILD_PROFILE_BODY = 'child_profile_body'


@dataclass(frozen=True, slots=True)
class VersionFact:
    dimension: Dimension
    value: str | int | None = None
    reason: Literal['unavailable', 'not_observable', 'legacy_unowned_prompt', 'skill_unavailable', 'skill_read_failed', 'profile_unavailable'] | None = None
    instruction_component: InstructionComponent | None = None


@dataclass(frozen=True, slots=True)
class LinkFact:
    kind: Literal['call', 'attempt', 'predecessor', 'successor', 'tool', 'activity', 'effect', 'child', 'notification', 'delivery', 'source', 'target']
    identity: str


@dataclass(frozen=True, slots=True)
class OperationOutcome:
    kind: Kind
    result: Result
    count: int | None = None
    terminal_code: ProviderTerminal | None = None


type FactOwner = CaptureOwner | HomeOwner
type Scalar = OperationSpec | DecisionFact | PhaseFact | VersionFact | LinkFact | OperationOutcome


@dataclass(frozen=True, slots=True)
class Anchor:
    generation: str
    pid: int
    birth: tuple[int, ...]
    wall_ns: int
    monotonic_ns: int
    process_kind: Literal['runtime', 'receiver', 'remote_sync', 'retention'] = 'runtime'
    predecessor: str | None = None


@dataclass(frozen=True, slots=True)
class Record:
    ordinal: int
    offset_ns: int
    fact: Scalar


@dataclass(frozen=True, slots=True)
class Uncertain:
    first: int
    last: int
    offset_ns: int


@dataclass(frozen=True, slots=True)
class Batch:
    owner: FactOwner
    operation_id: str
    anchor: Anchor
    started_ns: int  # generation-relative monotonic sample from the opening
    record: Record | None
    uncertain: Uncertain | None = None


_TYPES = {
    'open': Operation, 'owner_transition': OwnerTransitionSpec, 'decision': DecisionFact,
    'phase': PhaseFact, 'version': VersionFact, 'link': LinkFact, 'terminal': OperationOutcome,
}
_TAGS = {cls: tag for tag, cls in _TYPES.items()}
_HOME_KINDS = {Kind.RETENTION, Kind.RECLAIM, Kind.PUBLICATION, Kind.OWNER_TRANSITION}
_HEX = re.compile('[0-9a-f]{32}')
_KEY = re.compile('[a-zA-Z0-9_-]{1,128}')
_DIGEST = re.compile('[0-9a-f]{64}')
_VERSION = re.compile('[a-zA-Z0-9][a-zA-Z0-9_.+:-]{0,95}')


def number(value: object, maximum: int = 2**63 - 1) -> None:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError('invalid fact integer')


def token(value: object, pattern: re.Pattern = _KEY) -> None:
    if not isinstance(value, str) or len(value) > 128 or not pattern.fullmatch(value):
        raise ValueError('invalid fact identity')


def _subject(owner: object) -> None:
    if owner is not None and not isinstance(owner, SessionOwner):
        raise ValueError('invalid fact subject')


def validate(fact: Scalar) -> None:
    if type(fact) not in _TAGS:
        raise ValueError('unknown fact type')
    match fact:
        case Operation():
            _validate_operation(fact)
        case OwnerTransitionSpec():
            _validate_owner_transition(fact)
        case DecisionFact():
            _validate_decision(fact)
        case PhaseFact():
            _validate_phase(fact)
        case VersionFact():
            _validate_version(fact)
        case LinkFact():
            _validate_link(fact)
        case OperationOutcome():
            _validate_outcome(fact)


def _validate_operation(fact: Operation) -> None:
    kind = fact.kind
    subject = fact.subject_owner
    current = fact.current_owner
    if not isinstance(kind, Kind) or kind is Kind.OWNER_TRANSITION:
        raise ValueError('invalid operation kind')
    for value in (fact.parent_id, fact.turn_id):
        if value is not None:
            token(value)
    if fact.turn_number is not None:
        number(fact.turn_number)
    if fact.attempt_ordinal is not None:
        if kind is not Kind.ATTEMPT:
            raise ValueError('unexpected attempt ordinal')
        number(fact.attempt_ordinal)
    _subject(subject)
    _subject(current)
    if kind is not Kind.PUBLICATION and (subject is not None or current is not None):
        raise ValueError('unexpected subject')


def _validate_owner_transition(fact: OwnerTransitionSpec) -> None:
    subject = fact.subject_owner
    current = fact.current_owner
    if not isinstance(subject, SessionOwner) or (current is not None and (
        not isinstance(current, SessionOwner) or current == subject
        or current.source_session_id != subject.source_session_id
    )):
        raise ValueError('invalid owner transition')
    number(fact.observed_at_ns)


def _validate_decision(fact: DecisionFact) -> None:
    trigger = fact.trigger
    binding = fact.binding
    scope = fact.scope
    resume_branch = fact.resume_branch
    resume_notice = fact.resume_notice
    notification_kind = fact.notification_kind
    if not isinstance(trigger, Decision):
        raise TypeError('unknown decision')
    for value in (fact.before, fact.after):
        if value is not None:
            number(value)
    _validate_retry_detail(fact)
    if (binding is not None or scope is not None) and (
        not isinstance(binding, ApprovalBinding) or not isinstance(scope, ApprovalScope)
    ):
        raise ValueError('invalid approval detail')
    if fact.child_refusal is not None and (trigger is not Decision.POLICY_REFUSED or fact.child_refusal not in get_args(ChildRefusalClass)):
        raise ValueError('invalid child refusal detail')
    if (resume_branch is not None or resume_notice is not None) and (
        trigger is not Decision.RESUME or not isinstance(resume_branch, ResumeBranch)
        or (resume_notice is not None and not isinstance(resume_notice, ResumeNotice))
    ):
        raise ValueError('invalid resume detail')
    if fact.assistant_reset is not None and (trigger is not Decision.REPLAY or type(fact.assistant_reset) is not bool):
        raise ValueError('invalid replay reset detail')
    if notification_kind is not None and (
        trigger not in {Decision.PUBLISH, Decision.ACKNOWLEDGE}
        or not isinstance(notification_kind, NotificationKind)
    ):
        raise ValueError('invalid notification kind')
    for quantity in (fact.deleted_rows, fact.reclaimed_pages):
        if quantity is not None:
            if trigger not in {Decision.CHECKPOINT, Decision.CHECKPOINT_BUSY}:
                raise ValueError('illegal reclaim quantity')
            number(quantity)


def _validate_retry_detail(fact: DecisionFact) -> None:
    trigger, retry, code = fact.trigger, fact.retry_reason, fact.provider_code
    if retry is not None or fact.delay_ms is not None or code is not None:
        if trigger not in {Decision.RETRY, Decision.HOLD, Decision.STALL} or not isinstance(retry, RetryReason):
            raise ValueError('illegal retry detail')
        number(fact.delay_ms, 2**31 - 1)
        if code is not None:
            if retry is not RetryReason.OTHER:
                raise ValueError('unexpected open provider code')
            token(code, _PROVIDER_CODE)
    if fact.retry_stage is not None and (not isinstance(fact.retry_stage, RetryStage) or retry is None):
        raise ValueError('invalid retry stage')

def _validate_phase(fact: PhaseFact) -> None:
    name = fact.name
    chunks = fact.chunk_count
    reason = fact.fallback_reason
    if name not in ('dispatch', 'wait', 'execute', 'chunk', 'map', 'reduce', 'fallback', 'cleanup'):
        raise ValueError('unknown phase')
    number(fact.start_ns)
    number(fact.end_ns)
    if fact.start_ns > fact.end_ns:
        raise ValueError('decreasing phase')
    if chunks is not None:
        number(chunks)
        if name not in {'chunk', 'map', 'reduce'} or chunks == 0:
            raise ValueError('invalid phase chunk count')
    if reason is not None and (name != 'fallback' or not isinstance(reason, FallbackReason)):
        raise ValueError('invalid fallback reason')


def _validate_version(fact: VersionFact) -> None:
    dimension = fact.dimension
    value = fact.value
    reason = fact.reason
    component = fact.instruction_component
    if component is not None and (dimension is not Dimension.INSTRUCTION
                                  or not isinstance(component, InstructionComponent)):
        raise ValueError('invalid instruction component')
    if dimension is Dimension.INSTRUCTION and (component is None) != (reason == 'legacy_unowned_prompt'):
        raise ValueError('instruction ownership is required')
    if not isinstance(dimension, Dimension):
        raise TypeError('unknown dimension')
    if value is None:
        if reason not in ('unavailable', 'not_observable', 'legacy_unowned_prompt') and (
            (dimension, reason) not in {
                (Dimension.SKILL, 'skill_unavailable'), (Dimension.SKILL, 'skill_read_failed'),
                (Dimension.PROFILE, 'profile_unavailable'),
            }
        ):
            raise ValueError('missing version reason')
    elif reason is not None:
        raise ValueError('known version has reason')
    elif dimension in _INTEGER_VERSIONS:
        number(value)
    elif dimension is Dimension.MEDIA_TYPE:
        if value not in ('application/json', 'text/plain', 'text/event-stream'):
            raise ValueError('unknown media class')
    else:
        token(value, _DIGEST if dimension in _DIGEST_VERSIONS else _VERSION)


def _validate_link(fact: LinkFact) -> None:
    kind = fact.kind
    key = fact.identity
    if kind not in ('call', 'attempt', 'predecessor', 'successor', 'tool', 'activity', 'effect', 'child', 'notification', 'delivery', 'source', 'target'):
        raise ValueError('unknown link')
    token(key, CHILD_RUN_ID if kind == 'child' and isinstance(key, str) and ':' in key else _KEY)


def _validate_outcome(fact: OperationOutcome) -> None:
    kind = fact.kind
    terminal = fact.terminal_code
    if not isinstance(kind, Kind) or not isinstance(fact.result, Result):
        raise TypeError('unknown outcome')
    if fact.count is not None:
        number(fact.count)
    if terminal is not None and (kind is not Kind.ATTEMPT or not isinstance(terminal, ProviderTerminal)):
        raise ValueError('illegal provider terminal detail')


_PROVIDER_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")


def open_provider_code(value: str) -> str | None:
    if not _PROVIDER_CODE.fullmatch(value):
        return None
    try:
        _safe_strings(value)
    except ValueError:
        return None
    return value


_INTEGER_VERSIONS = {Dimension.SESSION_EPOCH, Dimension.TELEMETRY_SCHEMA, Dimension.PAGE_SIZE, Dimension.FACT_SCHEMA}
_DIGEST_VERSIONS = {Dimension.ACCOUNT, Dimension.TOOL_REGISTRY, Dimension.BEHAVIOR, Dimension.PROFILE,
                    Dimension.SKILL, Dimension.SKILL_CATALOG, Dimension.INSTRUCTION, Dimension.TOOL_SCHEMA}


def validate_owner(owner: FactOwner, kind: Kind) -> None:
    if isinstance(owner, HomeOwner):
        legal = kind in _HOME_KINDS or kind is Kind.RESTART
    elif isinstance(owner, SessionOwner):
        legal = kind not in _HOME_KINDS
    else:
        legal = kind in {Kind.MODEL, Kind.ATTEMPT}
    if not legal:
        raise ValueError('illegal fact owner')


_CONTEXT = {
    Decision.INCLUDED, Decision.EXCLUDED_ROLE, Decision.EXCLUDED_BRANCH, Decision.EXCLUDED_SUPERSEDED,
    Decision.TOOL_RESULT_TRUNCATED, Decision.TAIL_TRUNCATED, Decision.CACHE_BREAK, Decision.EVICTION_MARKER,
    Decision.COMPACTION_REQUIRED, Decision.COMPACTION_SKIPPED, Decision.EVICTION_REUSED, Decision.FACT_FLOOR,
    Decision.EVICTION_FALLBACK, Decision.NOTIFICATION_INCLUDED, Decision.NOTIFICATION_PENDING,
}
_PROVIDER = {
    Decision.RETRY, Decision.RETRY_EXHAUSTED, Decision.HOLD, Decision.HOLD_OUTWAITED,
    Decision.ATTEMPT_OPENED, Decision.PROBE_OPENED,
    Decision.ACCOUNT_SWITCH, Decision.MODEL_SWITCH, Decision.RESET, Decision.REPLAY, Decision.STALL,
}
_APPROVAL = {
    Decision.SESSIONS_PROTECTED, Decision.DENY_RULE, Decision.ASK_RULE, Decision.ALLOW_RULE, Decision.SESSION_GRANT,
    Decision.DEFAULT_POLICY, Decision.HEADLESS_ASK_DENIED, Decision.USER_RESOLUTION, Decision.ABORT_RACE,
}
_ADMISSION = {
    Decision.ACCEPTED, Decision.BUDGET_REFUSED, Decision.CAPACITY_REFUSED, Decision.QUEUE_REFUSED, Decision.POLICY_REFUSED,
}

def validate_member(kind: Kind, fact: Scalar, offset: int, started: int) -> None:
    if isinstance(fact, OperationOutcome):
        special = {Result.SOURCE_ABSENT, Result.SOURCE_REPLACED}
        if (kind is not fact.kind or (fact.result in {Result.AUTHORIZED, Result.ASK_REQUIRED} and kind is not Kind.APPROVAL)
                or ((fact.result in special) != (kind is Kind.OWNER_TRANSITION))
                or (kind is Kind.APPROVAL and fact.result is Result.SUCCESS)
                or (fact.result is Result.TURN_LIMIT and kind is not Kind.TURN)):
            raise ValueError('illegal operation outcome')
    if isinstance(fact, DecisionFact):
        legal = _ADMISSION | {Decision.CLEANUP, Decision.CANCEL, Decision.NOT_OBSERVABLE}
        if kind in {Kind.SESSION, Kind.TURN, Kind.CONTEXT, Kind.COMPACTION, Kind.SUMMARY}:
            legal |= _CONTEXT
        if kind in {Kind.MODEL, Kind.ATTEMPT, Kind.CHILD, Kind.SUMMARY}:
            legal |= _PROVIDER | {Decision.RESUME}
        if kind in {Kind.APPROVAL, Kind.TOOL}:
            legal |= _APPROVAL | {Decision.PUBLISH}
        if kind is Kind.APPROVAL:
            legal.add(Decision.BINDING_UNAVAILABLE)
        if kind is Kind.TOOL:
            legal.add(Decision.CANCEL_PERSISTED)
        if kind is Kind.SESSION:
            legal |= {Decision.ACCOUNT_SWITCH, Decision.MODEL_SWITCH, Decision.ACCOUNT_PIN_REUSED,
                      Decision.ACCOUNT_PIN_COMMITTED, Decision.ACCOUNT_UNPINNED}
        if kind in {Kind.SESSION, Kind.TURN, Kind.RESTART}:
            legal |= {Decision.RESET, Decision.REPLAY, Decision.RESTART, Decision.RESUME}
        if kind is Kind.NOTIFICATION:
            legal |= {Decision.PUBLISH, Decision.ACKNOWLEDGE, Decision.SCHEDULE}
        if kind is Kind.RECLAIM:
            legal |= {Decision.STALL, Decision.CHECKPOINT, Decision.CHECKPOINT_BUSY}
        if kind is Kind.PUBLICATION:
            legal |= {Decision.REPLACEMENT, Decision.FORCE}
        if kind in _HOME_KINDS:
            legal |= {Decision.DELETE, Decision.RECLAIM, Decision.RESUME, Decision.PUBLISH}
        if (fact.retry_reason is not None and kind not in {Kind.MODEL, Kind.ATTEMPT}
                or fact.binding is not None and kind is not Kind.APPROVAL
                or fact.child_refusal is not None and kind is not Kind.CHILD
                or fact.resume_branch is not None and kind is not Kind.SESSION
                or fact.assistant_reset is not None and kind is not Kind.ATTEMPT
                or fact.notification_kind is not None and kind is not Kind.NOTIFICATION):
            raise ValueError('illegal decision detail family')
        if fact.trigger not in legal:
            raise ValueError('illegal decision family')
    if isinstance(fact, PhaseFact):
        if not started <= fact.start_ns <= fact.end_ns <= offset:
            raise ValueError('phase outside operation')
        if fact.name in ('chunk', 'map', 'reduce', 'fallback') and kind not in {Kind.SUMMARY, Kind.COMPACTION}:
            raise ValueError('illegal phase family')


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def _safe_strings(value: object) -> None:
    from .lexical import LexicalDecision, LexicalSuppressor

    if isinstance(value, str):
        redactor = LexicalSuppressor()
        redactor.feed(value)
        if redactor.finish() is LexicalDecision.SUPPRESS:
            raise ValueError('sensitive fact scalar')
    elif isinstance(value, dict):
        for child in value.values():
            _safe_strings(child)


def scalar(fact: Scalar) -> tuple[str, str]:
    values = asdict(fact)
    _safe_strings(values)
    data = canonical(values)
    if len(data) > MAX_RECORD_BYTES:
        raise ValueError('fact record budget')
    return _TAGS[type(fact)], data


def encode(batch: Batch) -> bytes:
    data = asdict(batch)
    data['schema'] = 1
    data['owner'] = owner_to_wire(batch.owner)
    _safe_strings(data['owner'])
    if batch.record is not None:
        tag, safe = scalar(batch.record.fact)
        data['record']['fact'] = [tag, json.loads(safe)]
    return canonical(data).encode()


def _decode_fact(tag: str, data: dict) -> Scalar:
    cls = _TYPES.get(tag)
    if cls is None or not isinstance(data, dict):
        raise ValueError('invalid fact tag')
    if cls in (Operation, OperationOutcome):
        data['kind'] = Kind(data['kind'])
    if cls is OperationOutcome:
        data['result'] = Result(data['result'])
        if data['terminal_code'] is not None:
            data['terminal_code'] = ProviderTerminal(data['terminal_code'])
    if cls is DecisionFact:
        data['trigger'] = Decision(data['trigger'])
        for key, enum in (('retry_reason', RetryReason), ('retry_stage', RetryStage), ('binding', ApprovalBinding), ('scope', ApprovalScope),
                          ('resume_branch', ResumeBranch), ('resume_notice', ResumeNotice), ('notification_kind', NotificationKind)):
            if data[key] is not None:
                data[key] = enum(data[key])
    if cls is PhaseFact and data['fallback_reason'] is not None:
        data['fallback_reason'] = FallbackReason(data['fallback_reason'])
    if cls is VersionFact:
        data['dimension'] = Dimension(data['dimension'])
        if data['instruction_component'] is not None:
            data['instruction_component'] = InstructionComponent(data['instruction_component'])
    if cls in (Operation, OwnerTransitionSpec):
        for key in ('subject_owner', 'current_owner'):
            if data[key] is not None:
                data[key] = SessionOwner(**data[key])
    fact = cls(**data)
    validate(fact)
    return fact


def decode(packet: bytes) -> Batch:
    if not 0 < len(packet) <= MAX_BATCH_BYTES:
        raise ValueError('fact batch size')
    raw = json.loads(packet, object_pairs_hook=_unique_fields)
    if type(schema := raw.pop('schema')) is not int or schema != 1:
        raise ValueError('invalid fact schema')
    owner = owner_from_wire(raw.pop('owner'), allow_home=True)
    anchor = raw.pop('anchor')
    anchor['birth'] = tuple(anchor['birth'])
    anchor = Anchor(**anchor)
    token(anchor.generation, _HEX)
    number(anchor.pid, 2**31 - 1)
    if not anchor.pid or len(anchor.birth) > 2 or anchor.process_kind not in ('runtime', 'receiver', 'remote_sync', 'retention'):
        raise ValueError('invalid generation')
    for value in (*anchor.birth, anchor.wall_ns, anchor.monotonic_ns):
        number(value)
    if anchor.predecessor is not None:
        token(anchor.predecessor, _HEX)
    record = raw.pop('record')
    if record is not None:
        record['fact'] = _decode_fact(*record['fact'])
        record = Record(**record)
        number(record.ordinal, MAX_RECORDS - 1)
        number(record.offset_ns)
    uncertain = raw.pop('uncertain')
    if uncertain is not None:
        uncertain = Uncertain(**uncertain)
        number(uncertain.first, MAX_RECORDS - 1)
        number(uncertain.last, MAX_RECORDS - 1)
        number(uncertain.offset_ns)
        if uncertain.first > uncertain.last:
            raise ValueError('invalid uncertain range')
    batch = Batch(owner, anchor=anchor, record=record, uncertain=uncertain, **raw)
    token(batch.operation_id, _HEX)
    number(batch.started_ns, 2**63 - 1 - anchor.wall_ns)
    if record is None and uncertain is None or encode(batch) != packet:
        raise ValueError('noncanonical fact batch')
    return batch
