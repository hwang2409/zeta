"""Authenticated relay ingress and its durable local inbox witness."""

from __future__ import annotations

import fcntl
import os
import stat
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..authority import (
    AdmissionFacts,
    AuthorityPolicy,
    AuthorityRefusal,
    AuthorityTarget,
)
from ..authority import store as s
from ..authority import wire as w
from ..core.session import read_session_metadata_locked
from ..core.session_files import SessionError, child_directory, reference_publication
from ..core.session_tree_budget import SessionTreeBudget
from ..orchestrator_launcher import custody
from ..orchestrator_launcher.dispatch_request import (
    LAUNCHER_TITLE,
    ChildRequest,
    DispatchRequest,
    body_digest,
    decode_control,
)
from ..project_inbox import InboxError, ProjectInbox, _InboxNotFound
from ..project_inbox_provenance import relay_effect_digest
from ..project_registry import (
    ProjectNotFoundError,
    ProjectRegistry,
    ProjectRegistryError,
)
from ..project_schema import PROJECT_ID_PATTERN
from .message import address_project

# This context is constructed only by the authenticated adapter. Generic ingress
# cannot select it through a request field or by supplying an inbox effect owner.
_ADAPTER = object()
_CONTROL_ADAPTER = object()


def _candidate(dirs, inbox, mid, *, sync=False):
    name = f"{mid}.json"
    candidates = []
    for fd in dirs[:3]:
        try:
            os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        candidates.append(fd)
    if len(candidates) != 1:
        return [(None, None)] * len(candidates)
    fd, = candidates
    try:
        record = inbox._read_record(fd, name, dirs[3])
        digest = relay_effect_digest(record) if record["origin"] == "relay" else None
        if sync:
            os.fsync(fd)
    except (FileNotFoundError, InboxError, AuthorityRefusal, OSError):
        return [(False, None)]
    return [(True, digest)]


@dataclass
class _RelayEffect:
    token: object
    inbox: ProjectInbox
    record: dict
    digest: str
    expired: bool
    imported: bool = False
    kind = "inbox"

    def effect_id(self, _receipt_id):
        return self.record["id"]

    @contextmanager
    def prepare(self, admission):
        record, inbox = self.record, self.inbox
        with (reference_publication(inbox.registry.root.parent, inbox.registry._storage_lease,
                                    referenced_ids=(record["to_session"],)),
              inbox._directories(record["to_project"], create=True) as dirs):
            found = _candidate(dirs, inbox, record["id"], sync=True)
            w.require(not found or (admission.effect is not None and found == [(True, self.digest)]),
                      "effect_conflict")

            def finalize():
                if not found:
                    self.imported = inbox._publish_outgoing(
                        dirs, record["id"], record["body"], dict(record), receipt_id=admission.receipt_id,
                    ) == "imported"
                w.require(_candidate(dirs, inbox, record["id"], sync=True) == [(True, self.digest)],
                          "effect_conflict")

            yield finalize


def is_relay_effect(effect):
    return type(effect) is _RelayEffect and effect.token is _ADAPTER


@dataclass(frozen=True, slots=True)
class _RelayControlEffect:
    token: object
    record: dict = field(repr=False)
    request: DispatchRequest = field(repr=False)
    target: AuthorityTarget
    payload: bytes = field(repr=False)
    expired: bool
    launcher_inbox: ProjectInbox | None = field(default=None, repr=False)
    kind = "control"

    def effect_id(self, _receipt_id):
        return body_digest(self.request.canonical)

    @property
    def digest(self):
        return custody.digest(self.record["id"], self.request.action, self.request.capability,
                              asdict(self.target), self.effect_id(None))

    def require_binding(self, *, capability, target, payload):
        w.require(self.target == target, "target_mismatch")
        w.require(self.payload == payload, "payload_mismatch")
        self.request.require_binding(capability=capability, project=target.project_id, session=target.session_id)

    def prepare_control(self, store, state, row, *, accepted_at, now):
        self.require_binding(capability=row["capability"], target=self.target, payload=self.payload)
        w.require(w.sha(self.payload) == row["payload_digest"]
                  and w.object_digest("target", asdict(self.target)) == row["target_digest"], "effect_conflict")
        if self.launcher_inbox is not None and row["state"] != "accepted":
            from ..orchestrator_launcher.launch import require_supported

            require_supported(self.launcher_inbox, self.target, self.request.request, expected_home_fd=store.fd)
        return custody.ControlOwner(store).prepare(
            state, row, asdict(self.target), self.request, accepted_at=accepted_at, now=now,
        )


def is_relay_control_effect(effect):
    return type(effect) is _RelayControlEffect and effect.token is _CONTROL_ADAPTER


def prove_effects(home: Path, epoch: int, state: s.AuthorityState, *, sync=False) -> list[dict]:
    """Find stable candidates under the same inbox locks, without creating state."""
    rows = [row for row in state["replay"] if row.get("effect_digest") and row["state"] == "accepted"]
    control = [row for row in rows if row["effect"]["kind"] == "control"]
    failures = []
    if control:
        from .._unix_permissions import Absent, private_dir

        directory = private_dir(home, create=False)
        w.require(not isinstance(directory, Absent), "effect_missing")
        with directory:
            owner = custody.ControlOwner(s.Transaction(directory.fd, epoch))
            joined = []
            for row in control:
                if s.operation_key(row) in state.relay_join_errors:
                    failures.append(owner._failure(row, "effect_ambiguous"))
                else:
                    joined.append(row)
            failures.extend(owner.prove(joined, sync=sync))
    rows = [row for row in rows if row["effect"]["kind"] == "inbox"]
    mids = {s.relay_id(row) for row in rows}
    if not rows:
        return failures
    registry = ProjectRegistry.for_state_read(home / "projects", epoch)
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    candidates = defaultdict(list)
    unreadable = False
    try:
        root, _ = registry._open_root()
        try:
            for project in os.listdir(root):
                if not PROJECT_ID_PATTERN.fullmatch(project):
                    continue
                try:
                    with ExitStack() as stack:
                        project_fd = stack.enter_context(child_directory(root, project))
                        inbox_fd = stack.enter_context(child_directory(project_fd, "inbox"))
                        lock = os.open(".lock", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=inbox_fd)
                        stack.callback(os.close, lock)
                        info = os.fstat(lock)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077:
                            raise InboxError("unsafe inbox lock")
                        registry._acquire_lock(lock, fcntl.LOCK_SH)
                        dirs = stack.enter_context(inbox._directory_handles(project_fd, create=False))
                        names = {name for fd in dirs[:3] for name in os.listdir(fd)}
                        for mid in mids & {name[:-5] for name in names if name.endswith(".json")}:
                            candidates[mid].extend(_candidate(dirs, inbox, mid, sync=sync))
                except (FileNotFoundError, _InboxNotFound):
                    continue
        finally:
            os.close(root)
    except ProjectNotFoundError:
        pass
    except (OSError, InboxError, SessionError, ProjectRegistryError):
        unreadable = True
    for row in rows:
        mid = s.relay_id(row)
        found = candidates[mid]
        if len(found) > 1 or s.operation_key(row) in state.relay_join_errors:
            reason = "effect_ambiguous"
        elif unreadable or (found and found[0][0] is False):
            reason = "effect_unreadable"
        elif not found:
            reason = "effect_missing"
        elif found[0][1] != row["effect_digest"]:
            reason = "effect_digest_mismatch"
        else:
            continue
        failures.append({"operation_key_digest": s.operation_key(row), "session_operation_digest": None,
                         "reason": reason, "artifact_digest": None, "budget_config_digest": None})
    return failures


def _payload(row, mid):
    return w.canonical({
        **{k: row[k] for k in ("from", "from_session_id", "to", "to_session_id", "kind",
                               "title", "body", "in_reply_to")},
        "relay_message_id": mid, "version": 1,
    })


def _is_control(row):
    if row["title"] == LAUNCHER_TITLE:
        return True
    try:
        action = w.decode(row["body"].encode("utf-8")).get("action")
    except w.AuthorityRefusal:
        return False
    return type(action) is str and action.startswith("child.")


# Refusals that are a fact of the row itself. Redelivery cannot change them, so
# the row is acknowledged with no authority state. Every other code (reserved,
# transient, unavailable) raises, and the bridge retries without acknowledging.
_PERMANENT_REFUSALS = frozenset({
    "invalid_schema", "invalid_signature", "outside_validity", "secret_detected", "policy_denied",
    "invalid_delivery", "invalid_identity", "untrusted_issuer", "certificate_revoked", "revoked",
    "no_applicable_certificate", "object_expired", "object_too_large", "wrong_object_kind",
    "expired_delivery", "invalid_payload", "reserved_operation", "root_one_shot",
})


def _permanent(code):
    return code in _PERMANENT_REFUSALS or code.endswith(("_mismatch", "_ceiling"))


def _ignore_control(home, mid):
    # An information-only copy must not acknowledge a reserved carrier id.
    # Otherwise a changed or stripped envelope could bypass exact custody proof.
    with AuthorityPolicy(home)._transaction() as transaction:
        state = transaction.read()
        w.require(state is None or mid not in state.index.relay, "effect_conflict")
    return False


def _receive_control(inbox, home, record, row, carrier, *, device, project, session, expired, launcher=True):
    """Return None when the row is not a control and stays plain information."""
    try:
        request = decode_control(row["body"].encode("utf-8"))
    except w.AuthorityRefusal:
        if carrier is None:
            return None
        return _ignore_control(home, record["id"])
    try:
        return _admit_control(inbox, home, record, row, carrier, request, device=device, project=project,
                              session=session, expired=expired, launcher=launcher)
    except w.AuthorityRefusal as exc:
        if not _permanent(exc.code):
            raise
        # A bad signature never falls back to sender-list or information authority.
        return _ignore_control(home, record["id"])


def _admit_control(inbox, home, record, row, carrier, request, *, device, project, session, expired, launcher):
    w.require(row["kind"] == "change_request", "invalid_schema")
    # A control-shaped information row must not become model-visible inbox work.
    if carrier is None:
        return _ignore_control(home, record["id"])
    signed = w.signed("envelope", carrier.encode("utf-8"))
    env = signed["tbs"]
    w.require(s.relay_id(env) == record["id"], "target_mismatch")
    request.require_binding(capability=env["capability"], project=project, session=session)
    target = AuthorityTarget(device, project, session)
    payload = _payload(row, record["id"])
    w.require(w.sha(payload) == env["payload_digest"], "payload_mismatch")
    w.require(asdict(target) == env["target"], "target_mismatch")
    if env["authority"] == "operator_originated":
        # Relay provenance does not prove an active iMessage/web delivery.
        return _ignore_control(home, record["id"])
    is_launcher = not isinstance(request.request, ChildRequest)
    w.require(not is_launcher or launcher, "state_unavailable")
    try:
        metadata = read_session_metadata_locked(home / "sessions", session)
    except (FileNotFoundError, SessionError):
        raise w.AuthorityRefusal("target_mismatch") from None
    w.require(metadata.parent_session_id is None and metadata.project_id == project, "target_mismatch")
    effect = _RelayControlEffect(_CONTROL_ADAPTER, record, request, target, payload, expired,
                                 launcher_inbox=inbox if is_launcher else None)
    AuthorityPolicy(home).admit(
        signed, payload, target,
        AdmissionFacts(source_project=address_project(row["from"]), budget=SessionTreeBudget(home, session, "0" * 32)),
        capability=request.capability, effect=effect,
    )
    # A durable denial is final: acknowledge it. On permit the control owner,
    # not the project inbox, has custody.
    return False


def receive(inbox, row, carrier, *, address, device, project, session, expired, launcher=True):
    """Run inside the bridge's drained import worker, before acknowledging."""
    w.require(row["to"] == address, "target_mismatch")
    record = inbox.relay_record(row, project, session)
    home = inbox.registry.root.parent
    if _is_control(row):
        handled = _receive_control(inbox, home, record, row, carrier, device=device, project=project,
                                   session=session, expired=expired, launcher=launcher)
        if handled is not None:
            return handled
    policy = AuthorityPolicy(home)
    mid = record["id"]
    if carrier is not None:
        effect = _RelayEffect(_ADAPTER, inbox, record, relay_effect_digest(record), expired)
        try:
            signed = w.signed("envelope", carrier.encode("utf-8"))
            w.require(s.relay_id(signed["tbs"]) == mid, "target_mismatch")
            metadata = read_session_metadata_locked(home / "sessions", session)
            w.require(metadata.parent_session_id is None and metadata.project_id == project, "target_mismatch")
            payload = _payload(row, mid)
            admission = policy.admit(
                signed, payload, AuthorityTarget(device, project, session),
                AdmissionFacts(source_project=address_project(row["from"]),
                               budget=SessionTreeBudget(home, session, "0" * 32)),
                capability="work.request", effect=effect,
            )
            if admission.result == "permit":
                return effect.imported
        except (FileNotFoundError, SessionError):
            pass  # No local session evidence: information only, if unreserved.
        except AuthorityRefusal as exc:
            if exc.code in {"invalid_store", "invalid_session_reservation", "operation_conflict",
                            "effect_conflict", "authority_capacity", "operation_reserved"}:
                raise
    # Guard the fallback by the same authority lock, including malformed carriers
    # and unsigned attempts to reuse the id of a pending or accepted permit.
    with policy._transaction() as store:
        state = store.read()
        if state is not None:
            reserved = state.index.relay.get(mid)
            w.require(reserved is None or (reserved["state"] == "denied"
                      and next(r for r in state["receipts"] if r["receipt_id"] == reserved["receipt_id"])["reason"]
                      != "effect_not_started"), "effect_conflict")
            policy._reconcile_expired(store, state, policy._now())
        return not expired and inbox._publish_relay_record(record) == "imported"
