"""Delivery policy values and public authority math, independent of tool inventory.

Decode untrusted wire objects with PolicyRequest.from_wire and stored objects
with PolicyRevision.from_stored. A decoded revision alone proves neither its
chain nor that it is current. Live authority is published by the causal owner after the durable write.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NotRequired, Self, TypedDict

_MAX_SELECTOR = 128
_MAX_TOOLS = 256
_MAX_POLICY = 32 * 1024
_MAX_REVISION = 2**63 - 1
_TOKEN = r"[A-Za-z0-9_][A-Za-z0-9_.:-]*"
_SELECTOR = re.compile(rf"({_TOKEN})(?:\(({_TOKEN})\))?")
_CAUSE = re.compile(r"[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_ROOT = re.compile(r"[A-Za-z0-9_-]{1,128}")

_ApprovalMode = Literal["allow", "ask", "deny"]
_APPROVAL_RANK: dict[_ApprovalMode, int] = {"allow": 0, "ask": 1, "deny": 2}
_ExactTools = frozenset[tuple[str, str | None]]


class PolicyError(ValueError):
    """Invalid policy or transition. Never includes the rejected data."""

    def __init__(self) -> None:
        super().__init__("delivery tool policy is invalid or not a narrowing")


class PolicySummary(TypedDict):
    tools: Literal["base", "restricted"]
    tool_count: NotRequired[int]
    approval_mode: Literal["base", "ask", "deny"]
    revision: int


def parse_policy_summary(value: object) -> PolicySummary | None:
    """Accept only a closed, privacy-safe public projection."""
    if type(value) is not dict:
        return None
    tools, approval, revision = (value.get(key) for key in ("tools", "approval_mode", "revision"))
    if not (
        type(tools) is str and tools in ("base", "restricted")
        and type(approval) is str and approval in ("base", "ask", "deny")
        and type(revision) is int and 1 <= revision <= _MAX_REVISION
        and (tools, approval) != ("base", "base")
    ):
        return None
    summary: PolicySummary = {"tools": tools, "approval_mode": approval, "revision": revision}
    if tools == "restricted":
        count = value.get("tool_count")
        if type(count) is not int or not 0 <= count <= _MAX_TOOLS:
            return None
        summary["tool_count"] = count
    return summary if value.keys() == summary.keys() else None


def _tools(value: object) -> _ExactTools:
    if type(value) is not list or len(value) > _MAX_TOOLS:
        raise PolicyError
    pairs = set()
    for selector in value:
        # Every accepted character is ASCII, so the length check is byte-exact.
        match = _SELECTOR.fullmatch(selector) if type(selector) is str and len(selector) <= _MAX_SELECTOR else None
        if match is None:
            raise PolicyError
        pairs.add((match[1], match[2]))
    return frozenset(pairs)


def _selectors(tools: _ExactTools) -> list[str]:
    return sorted(tool if action is None else f"{tool}({action})" for tool, action in tools)


def _canonical_json(value: dict[str, object]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def _approval(value: object, *, stored: bool = False) -> _ApprovalMode:
    if type(value) is not str:
        raise PolicyError
    if value == "ask":
        return "ask"
    if value == "deny":
        return "deny"
    if stored and value == "allow":
        return "allow"
    raise PolicyError


@dataclass(frozen=True, slots=True, repr=False)
class PolicyRequest:
    """Canonical wire patch. Omission is preserved for replay and narrowing."""

    _tools: _ExactTools | None
    _approval: _ApprovalMode | None

    @classmethod
    def from_wire(cls, value: object) -> Self:
        if type(value) is not dict or not 1 <= len(value) <= 2 or value.keys() - {"tools", "approval_mode"}:
            raise PolicyError
        tools = _tools(value["tools"]) if "tools" in value else None
        approval = _approval(value["approval_mode"]) if "approval_mode" in value else None
        request = cls(tools, approval)
        if len(request.canonical_bytes()) > _MAX_POLICY:
            raise PolicyError
        return request

    def canonical_bytes(self) -> bytes:
        wire: dict[str, object] = {}
        if self._tools is not None:
            wire["tools"] = _selectors(self._tools)
        if self._approval is not None:
            wire["approval_mode"] = self._approval
        return _canonical_json(wire)

    def digest(self) -> str:
        """Digest of the policy patch only, not the full delivery request."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def admit_send(self) -> PolicyOverlay:
        """Start below public top; never consult private policy."""
        return _TOP.narrow(self)


@dataclass(frozen=True, slots=True, repr=False)
class PolicyOverlay:
    """Cumulative public overlay, not a grant of private authority."""

    _tools: _ExactTools | None
    approval_mode: _ApprovalMode

    def contains(self, tool: str, action: str | None = None) -> bool:
        """Check an already resolved, exact capability (not an alias)."""
        return self._tools is None or (tool, action) in self._tools

    def narrow(self, request: PolicyRequest) -> Self:
        """Apply a strict patch to this already bound overlay."""
        tools = self._tools if request._tools is None else request._tools
        approval = self.approval_mode if request._approval is None else request._approval
        narrowed = type(self)(tools, approval)
        narrowed._require_narrower_than(self)
        return narrowed

    def _require_narrower_than(self, previous: PolicyOverlay) -> None:
        if (
            (previous._tools is not None and (self._tools is None or not self._tools <= previous._tools))
            or _APPROVAL_RANK[self.approval_mode] < _APPROVAL_RANK[previous.approval_mode]
            or self == previous
        ):
            raise PolicyError

    def stored_outcome_summary(self) -> dict[str, object]:
        """The epoch-18 acceptance outcome encoding; never sent on the wire."""
        return {
            "active": True,
            "tools": "base" if self._tools is None else "narrowed",
            "approval_mode": "base" if self.approval_mode == "allow" else self.approval_mode,
            "source": "local",
        }


_TOP = PolicyOverlay(None, "allow")
_REVISION_KEYS = frozenset({
    "version", "causal_policy_id", "root_session_id", "revision", "previous_revision",
    "tools", "approval_mode", "policy_request_digest",
})


def _id(value: object, grammar: re.Pattern[str]) -> str:
    if type(value) is not str or len(value) > 128 or not grammar.fullmatch(value):
        raise PolicyError
    return value


@dataclass(frozen=True, slots=True, repr=False)
class PolicyRevision:
    """A normalized, cumulative v1 snapshot for a single root revision."""

    causal_policy_id: str
    root_session_id: str
    revision: int
    previous_revision: int
    overlay: PolicyOverlay
    policy_request_digest: str

    @classmethod
    def from_stored(cls, value: object) -> Self:
        if type(value) is not dict or value.keys() != _REVISION_KEYS:
            raise PolicyError
        version, revision, previous = value["version"], value["revision"], value["previous_revision"]
        if (
            type(version) is not int or version != 1
            or type(revision) is not int or not 1 <= revision <= _MAX_REVISION
            or type(previous) is not int or previous != revision - 1
        ):
            raise PolicyError
        cause = _id(value["causal_policy_id"], _CAUSE)
        root = _id(value["root_session_id"], _ROOT)
        digest = _id(value["policy_request_digest"], _DIGEST)
        raw_tools = value["tools"]
        tools = None if raw_tools is None else _tools(raw_tools)
        # A cumulative snapshot may combine axes from separate wire patches.
        # Its finite set must still fit in one valid tools-only patch.
        if tools is not None and (
            raw_tools != _selectors(tools) or len(_canonical_json({"tools": raw_tools})) > _MAX_POLICY
        ):
            raise PolicyError
        overlay = PolicyOverlay(tools, _approval(value["approval_mode"], stored=True))
        overlay._require_narrower_than(_TOP)
        return cls(cause, root, revision, previous, overlay, digest)

    def to_stored(self) -> dict[str, object]:
        tools = self.overlay._tools
        return {
            "version": 1,
            "causal_policy_id": self.causal_policy_id,
            "root_session_id": self.root_session_id,
            "revision": self.revision,
            "previous_revision": self.previous_revision,
            "tools": None if tools is None else _selectors(tools),
            "approval_mode": self.overlay.approval_mode,
            "policy_request_digest": self.policy_request_digest,
        }

    def summary(self) -> PolicySummary:
        """Project this revision without selectors, causal identity or private base state."""
        tools = self.overlay._tools
        approval = self.overlay.approval_mode
        summary: PolicySummary = {
            "tools": "base" if tools is None else "restricted",
            "approval_mode": "base" if approval == "allow" else approval,
            "revision": self.revision,
        }
        if tools is not None:
            summary["tool_count"] = len(tools)
        return summary

    def covers(self, lower_bound: PolicyRevision) -> bool:
        if self.causal_policy_id != lower_bound.causal_policy_id or self.root_session_id != lower_bound.root_session_id:
            return False
        if self.revision == lower_bound.revision:
            return self == lower_bound
        if self.revision < lower_bound.revision:
            return False
        try:
            self.overlay._require_narrower_than(lower_bound.overlay)
        except PolicyError:
            return False
        return True

    def require_successor_of(self, previous: PolicyRevision | None) -> None:
        """Prove one chain link; the first send is revision 1 after sentinel 0."""
        if previous is None:
            if self.previous_revision != 0:
                raise PolicyError
        else:
            if (
                self.previous_revision != previous.revision
                or self.root_session_id != previous.root_session_id
                or self.causal_policy_id != previous.causal_policy_id
            ):
                raise PolicyError
            self.overlay._require_narrower_than(previous.overlay)


DELIVERY_POLICY_BOUNDS = "delivery_policy_bounds"


def read_policy_bounds(data: Mapping[str, object]) -> tuple[PolicyRevision, ...]:
    if DELIVERY_POLICY_BOUNDS not in data:
        return ()
    raw = data[DELIVERY_POLICY_BOUNDS]
    if type(raw) is not list or not 1 <= len(raw) <= _MAX_TOOLS:
        raise PolicyError
    bounds = tuple(PolicyRevision.from_stored(item) for item in raw)
    if len({(bound.root_session_id, bound.causal_policy_id) for bound in bounds}) != len(bounds):
        raise PolicyError
    return bounds


def public_notification_fields(data: Mapping[str, object]) -> dict:
    return {key: value for key, value in data.items() if key != DELIVERY_POLICY_BOUNDS}


class CausalToolPolicyOwner:
    """One cause's live binding. Children retain this owner, not a revision copy."""

    def __init__(self, initial: PolicyRevision, *, publication_lock: asyncio.Lock | None = None) -> None:
        self._current = initial
        self.publication_lock = asyncio.Lock() if publication_lock is None else publication_lock

    @property
    def current(self) -> PolicyRevision:
        return self._current

    def publish(self, revision: PolicyRevision) -> None:
        revision.require_successor_of(self._current)
        self._current = revision


@dataclass(frozen=True, slots=True)
class CompositeRevision:
    bounds: tuple[PolicyRevision, ...]
    overlay: PolicyOverlay


class CompositeDeliveryPolicyOwner:
    """An intersection that never snapshots authority across an await."""

    def __init__(self, owners: tuple[CausalToolPolicyOwner, ...]) -> None:
        self.owners = owners
        self._cached: CompositeRevision | None = None

    @property
    def current(self) -> CompositeRevision:
        bounds = tuple(owner.current for owner in self.owners)
        if self._cached is None or self._cached.bounds != bounds:
            sets = [bound.overlay._tools for bound in bounds if bound.overlay._tools is not None]
            tools = frozenset.intersection(*sets) if sets else None
            approval = max((bound.overlay.approval_mode for bound in bounds), key=_APPROVAL_RANK.__getitem__)
            self._cached = CompositeRevision(bounds, PolicyOverlay(tools, approval))
        return self._cached


DeliveryPolicyBinding = CausalToolPolicyOwner | CompositeDeliveryPolicyOwner


def binding_owners(binding: DeliveryPolicyBinding | None) -> tuple[CausalToolPolicyOwner, ...]:
    if binding is None:
        return ()
    return binding.owners if isinstance(binding, CompositeDeliveryPolicyOwner) else (binding,)


def current_policy_bounds(binding: DeliveryPolicyBinding | None) -> tuple[PolicyRevision, ...]:
    return tuple(owner.current for owner in binding_owners(binding))


def combine_policy_owners(owners: tuple[CausalToolPolicyOwner, ...]) -> DeliveryPolicyBinding | None:
    distinct = tuple(dict.fromkeys(owners))
    if len(distinct) < 2:
        return distinct[0] if distinct else None
    return CompositeDeliveryPolicyOwner(distinct)


EXTERNAL_HARNESS_CODE = "delivery_tool_policy_external_harness"
EXTERNAL_HARNESS_MESSAGE = "the external harness cannot be governed by delivery tool policy"
