"""Authenticated relay ingress and its durable local inbox witness."""

from __future__ import annotations

import fcntl
import os
import stat
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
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


def prove_effects(home: Path, epoch: int, state: s.AuthorityState, *, sync=False) -> list[dict]:
    """Find stable candidates under the same inbox locks, without creating state."""
    rows = [row for row in state["replay"] if row.get("effect_digest") and row["state"] == "accepted"]
    mids = {s.relay_id(row) for row in rows}
    if not rows:
        return []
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
    failures = []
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


def receive(inbox, row, carrier, *, address, device, project, session, expired):
    """Run inside the bridge's drained import worker, before acknowledging."""
    w.require(row["to"] == address, "target_mismatch")
    record = inbox.relay_record(row, project, session)
    home = inbox.registry.root.parent
    policy = AuthorityPolicy(home)
    mid = record["id"]
    if carrier is not None:
        effect = _RelayEffect(_ADAPTER, inbox, record, relay_effect_digest(record), expired)
        try:
            signed = w.signed("envelope", carrier.encode("utf-8"))
            w.require(s.relay_id(signed["tbs"]) == mid, "target_mismatch")
            metadata = read_session_metadata_locked(home / "sessions", session)
            w.require(metadata.parent_session_id is None and metadata.project_id == project
                      and row["from"] in metadata.relay_assignment_senders, "sender_not_allowed")
            payload = w.canonical({
                **{k: row[k] for k in ("from", "from_session_id", "to", "to_session_id", "kind",
                                       "title", "body", "in_reply_to")},
                "relay_message_id": mid, "version": 1,
            })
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
