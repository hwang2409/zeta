"""Verify relay-only snapshots and commit replay metadata before projecting them."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from ..authority import store as a
from ..authority import wire as w
from ..authority.policy import AuthorityPolicy, permanent_status_checks
from ..storage_format import ACCEPTED_KEY_SETS
from . import schema, store, wake_facts

MAX_HEADS = 256
EVENT_CHANGED = "mesh_status_changed"
EVENT_VERIFIED = "mesh_status_verified"
EVENT_INVALIDATED = "mesh_status_invalidated"
REASONS = ("authority_changed", "expired", "rotated", "superseded")
_GUARD = Lock()
_PROJECTIONS = defaultdict(dict)
_SINKS = defaultdict(set)
_RELAY_INGRESS = object()


@dataclass(frozen=True, slots=True)
class RelayIngress:
    _proof: object
    sender: str
    source_session: str
    message_id: str
    created_at: datetime


def authenticated_ingress(sender, source_session, message_id, created_at):
    """Internal adapter seam; caller has proved the current relay allowlist."""
    return RelayIngress(_RELAY_INGRESS, sender, source_session, message_id, created_at)


def subscribe(home, sink):
    home = home.absolute()
    with _GUARD:
        _SINKS[home].add(sink)

    def unsubscribe():
        with _GUARD:
            _SINKS[home].discard(sink)
            if not _SINKS[home]:
                del _SINKS[home]
                _PROJECTIONS.pop(home, None)

    return unsubscribe


def enqueue(home, event, body):
    w.require(store.held(home), "status_lock_order")
    with _GUARD:
        sinks = tuple(_SINKS.get(home.absolute(), ()))
    for sink in sinks:
        try:
            sink(event, body)
        except RuntimeError:
            # A closed event loop cannot unwind an already durable transition.
            continue


def _identity(row):
    return row["mesh_id"], row["device_id"], row["orchestrator_id"]


def _validate_identity(row):
    w.digest(row["mesh_id"])
    w.device(row["device_id"])
    schema.hex_id(row["orchestrator_id"])
    if row["project_id"] is not None:
        schema.project(row["project_id"])


def _validate_shell(row):
    w.exact(row, "mesh_id device_id orchestrator_id project_id enrollment_certificate_id "
                 "first_verified_at last_verified_at presentation_state wake_anchors")
    _validate_identity(row)
    w.digest(row["enrollment_certificate_id"])
    w.require(w.timestamp(row["first_verified_at"]) <= w.timestamp(row["last_verified_at"]))
    w.enum(row["presentation_state"], ("active", "offline", "security_invalidated"))
    wake_facts.validate_anchors(row["wake_anchors"])


def _validate_head(row):
    w.exact(row, "mesh_id device_id orchestrator_id project_id certificate_id subject_key_id policy_id policy_revision "
                 "revision digest expires_at state invalidated_reason invalidated_authority_revision")
    _validate_identity(row)
    for field in ("certificate_id", "subject_key_id", "digest"):
        w.digest(row[field])
    w.oid(row["policy_id"])
    w.integer(row["policy_revision"], 1)
    w.integer(row["revision"], 1)
    w.timestamp(row["expires_at"])
    if w.enum(row["state"], ("active", "invalidated")) == "active":
        w.require(row["invalidated_reason"] is None and row["invalidated_authority_revision"] is None)
    else:
        w.enum(row["invalidated_reason"], REASONS)
        w.integer(row["invalidated_authority_revision"])


def _read(mesh):
    try:
        raw = store.read_bytes(mesh, store.RECEIVERS, store.MAX_RECEIVERS)
        row = decode_receivers(raw)
        return row, None
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError):
        return None, "corrupt"


def decode_receivers(raw):
    row = w.decode(raw)
    w.require(row.keys() == ACCEPTED_KEY_SETS["zeta.mesh_status_receivers.v1"])
    w.require(raw == w.canonical(row) and w.integer(row["version"], 1) == 1)
    if w.enum(row["state"], ("ready", "rebuilding")) == "rebuilding":
        w.timestamp(row["rebuild_started_at"])
        w.require(row["heads"] == row["shells"] == [])
    else:
        w.require(row["rebuild_started_at"] is None)
    w.digest(row["authority_digest"])
    w.sequence(row["heads"], _validate_head, MAX_HEADS, order=_identity)
    w.sequence(row["shells"], _validate_shell, MAX_HEADS, order=_identity)
    shells = {_identity(shell): shell for shell in row["shells"]}
    for head in row["heads"]:
        shell = shells.get(_identity(head))
        w.require(shell is not None and shell["project_id"] == head["project_id"]
                  and shell["enrollment_certificate_id"] == head["certificate_id"]
                  and (head["state"] == "active") == (shell["presentation_state"] == "active"))
    active = [_identity(r)[:2] for r in row["heads"] if r["state"] == "active"]
    w.require(sum(shell["presentation_state"] == "active" for shell in shells.values()) == len(active))
    w.require(len(active) == len(set(active)))
    return row


def _write(mesh, state):
    w.require(len(w.canonical(state)) <= store.MAX_RECEIVERS, "receiver_store_capacity")
    store.write(mesh, store.RECEIVERS, state, store.MAX_RECEIVERS)


def _invalidate(row, reason, head):
    row.update(state="invalidated", invalidated_reason=reason, invalidated_authority_revision=head.state_revision)
    return _identity(row)


def _notify(home, state, head, changes):
    _reconcile_projections(home, state, changes)
    if changes:
        _publish_invalidations(home, head, changes)


def _reconcile_projections(home, state, changes):
    # A process that missed another process's commit emits a removal only
    # for rows it actually projected. The disk transition never repeats.
    rows = {_identity(row): row for row in state["heads"]} if state else {}
    missing_reason = "expired" if state else "authority_changed"
    projections = _PROJECTIONS[home.absolute()]
    for key, (digest, _) in tuple(projections.items()):
        row = rows.get(key)
        if row is not None and row["state"] == "active":
            if row["digest"] != digest:
                projections.pop(key)
                changes.setdefault("superseded", set()).add(key)
            continue
        projections.pop(key)
        if not any(key in keys for keys in changes.values()):
            reason = row["invalidated_reason"] if row is not None else missing_reason
            changes.setdefault(reason, set()).add(key)


def _publish_invalidations(home, head, changes):
    # One bounded aggregate per operation, even when expiry and policy
    # change affect different heads in the same replace.
    reason = next(r for r in REASONS if r in changes)
    keys = sorted(set().union(*changes.values()))
    for offset in range(0, len(keys), MAX_HEADS):
        batch = [{"device_id": d, "orchestrator_id": o} for _, d, o in keys[offset:offset + MAX_HEADS]]
        enqueue(home, EVENT_INVALIDATED, {"heads": batch, "reason": reason,
                                         "authority_state_revision": head.state_revision})


def _reconcile(state, head, now, *, invalid_authority=False):
    changes = {}
    if state is None:
        return False, changes
    if not head.state_revision:
        return False, changes
    generation_changed = state["authority_digest"] != head.digest
    shells = {_identity(shell): shell for shell in state["shells"]}
    removed = {key for key, shell in shells.items()
               if shell["enrollment_certificate_id"] not in head.active_enrollments}
    retained = []
    for row in state["heads"]:
        key = _identity(row)
        if key in removed:
            if row["state"] == "active":
                changes.setdefault("authority_changed", set()).add(key)
            continue
        shell = shells[key]
        if schema.expired(w.timestamp(row["expires_at"]), now):
            if row["state"] == "active":
                changes.setdefault("expired", set()).add(key)
                shell["presentation_state"] = "offline"
            continue
        if row["state"] == "active" and (generation_changed or invalid_authority):
            changes.setdefault("authority_changed", set()).add(_invalidate(row, "authority_changed", head))
            shell["presentation_state"] = "security_invalidated"
        retained.append(row)
    changed = generation_changed or bool(removed or changes) or len(retained) != len(state["heads"])
    if changed:
        state.update(heads=retained, authority_digest=head.digest,
                     shells=[shell for key, shell in shells.items() if key not in removed])
    return changed, changes


def reconcile_authority_commit(home, head, now):
    with store.receiver_locked() as mesh:
        state, _ = _read(mesh)
        changed, changes = _reconcile(state, head, now)
        if changed:
            _write(mesh, state)
    _notify(home, state, head, changes)


def message_id(raw: bytes) -> str:
    return w.sha(b"zeta.mesh.status.relay.v1\0" + raw)[7:39]


def _row(tbs, digest):
    return {k: tbs[k] for k in ("mesh_id", "device_id", "orchestrator_id", "project_id", "revision", "expires_at")} | {
        "certificate_id": tbs["signer"]["certificate_id"], "subject_key_id": tbs["signer"]["key_id"],
        "policy_id": tbs["observed"]["policy"]["id"], "policy_revision": tbs["observed"]["policy"]["revision"],
        "digest": digest, "state": "active", "invalidated_reason": None, "invalidated_authority_revision": None,
    }


class MeshStatusReceiver:
    def __init__(self, home: Path, epoch: int, *, clock=lambda: datetime.now(UTC)):
        self.home = home.absolute()
        self.epoch = epoch
        self.clock = clock
        self.authority = AuthorityPolicy(self.home)

    def _head(self, now):
        with a.locked(self.home, self.epoch) as tx:
            try:
                state = tx.read()
            except w.AuthorityRefusal:
                return a.security_head(None), False
            head = a.security_head(state)
            if state is None or state["active_policy"] is None:
                return head, False
            try:
                for role in ("operator_root", "recovery_root"):
                    w.valid_at(a.root_bounds(a.active_root(state, role)), now)
                policy = state["active_policy"]["tbs"]
                w.valid_at(w.interval(policy["issued_at"], policy["expires_at"]), now)
            except w.AuthorityRefusal:
                return head, False
            return head, True

    def list_verified(self):
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            head, valid = self._head(now)
            with store.receiver_locked() as mesh:
                state, _ = _read(mesh)
                changed, changes = _reconcile(state, head, now, invalid_authority=not valid)
                if changed:
                    _write(mesh, state)
            _notify(self.home, state if valid else None, head, changes)
            return [w.decode(row) for _, row in sorted(_PROJECTIONS[self.home].values(), key=lambda p: _identity(p[1]))]

    def get_verified(self, device_id):
        w.device(device_id)
        return next((r for r in self.list_verified() if r["device_id"] == device_id), None)

    def rebuild(self, expected):
        w.enum(expected, ("missing", "corrupt"))
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            head, valid = self._head(now)
            w.require(valid, "policy_required")
            with store.receiver_locked() as mesh:
                _, error = _read(mesh)
                w.require(error == expected, "receiver_state_conflict")
                state = store.empty_receivers(head.digest, w.ts(now))
                _write(mesh, state)
            _notify(self.home, state, head, {})
            return "rebuilding"

    def import_relay(self, ingress: RelayIngress, body: bytes):
        with permanent_status_checks():
            w.require(ingress._proof is _RELAY_INGRESS, "sender_not_allowed")
            signed = schema.decode(body)
            tbs = signed["tbs"]
            w.require(ingress.sender == tbs["relay_address"] and ingress.message_id == message_id(body), "target_mismatch")
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            permit = self.authority.status_permit(tbs["signer"]["key_id"], tbs["device_id"], tbs["project_id"],
                                                  now, certificate_id=tbs["signer"]["certificate_id"], epoch=self.epoch)
            with permanent_status_checks():
                w.verify("status", signed, permit.subject_public_key)
                schema.validate_time(tbs, now, permit.certificate_bounds, permit.policy_bounds)
                w.require(tbs["mesh_id"] == permit.mesh_id and tbs["observed"]["policy"] == {
                    "id": permit.policy_id, "revision": permit.policy_revision, "hash": permit.policy_hash, "source": "standing",
                }, "status_outside_authority")
            head = permit.head
            digest = w.sha(body)
            candidate = _row(tbs, digest)
            key = _identity(candidate)
            with store.receiver_locked() as mesh:
                state, error = _read(mesh)
                if error is not None:
                    raise w.AuthorityRefusal("receiver_" + error)
                changed, changes = _reconcile(state, head, now)
                duplicate, invalidated = self._accept(state, candidate, tbs, now, ingress, head)
                if invalidated:
                    changes.setdefault("rotated", set()).add(invalidated)
                if changed or not duplicate:
                    _write(mesh, state)
                else:
                    # A former rename may have succeeded before fsync failed.
                    os.fsync(mesh)
            _PROJECTIONS[self.home][key] = (digest, tbs)
            _notify(self.home, state, head, changes)
            if not duplicate:
                enqueue(self.home, EVENT_VERIFIED, w.decode(tbs))
            return "duplicate" if duplicate else "verified"

    @staticmethod
    def _accept(state, candidate, tbs, now, ingress, head):
        heads, shells = state["heads"], state["shells"]
        key = _identity(candidate)
        exact = next((r for r in heads if _identity(r) == key), None)
        shell = next((r for r in shells if _identity(r) == key), None)
        old = next((r for r in heads if _identity(r)[:2] == key[:2] and r["state"] == "active"), None)
        rotation = tbs["rotation"]
        anchors = wake_facts.anchors(tbs["wake_facts"])
        retired = None
        if exact is None and old is not None:
            w.require(rotation != {"kind": "no_control"}, "recovery_waiting_for_expiry")
        with permanent_status_checks():
            if exact is not None:
                w.require(exact["invalidated_reason"] != "rotated", "invalidated_status")
                if exact["digest"] == candidate["digest"]:
                    w.require(exact["state"] == "active", "invalidated_status")
                    return True, None
                w.require(candidate["revision"] > exact["revision"] and rotation is None, "status_replay")
                w.require(old is None or old is exact, "live_status_head")
            elif old is not None:
                w.require(rotation is not None and rotation["kind"] == "controlled", "live_status_head")
                w.require((old["orchestrator_id"], old["revision"], old["digest"], old["subject_key_id"]) == (
                    rotation["retires_orchestrator_id"], rotation["retired_revision"], rotation["retired_digest"],
                    candidate["subject_key_id"]), "rotation_mismatch")
            elif state["state"] == "rebuilding":
                started = w.timestamp(state["rebuild_started_at"])
                w.require(w.timestamp(tbs["observed_at"]) >= started and ingress.created_at >= started
                          and w.timestamp(tbs["expires_at"]) > now, "historical_status")
                w.require(rotation is None or rotation["kind"] == "no_control", "rotation_mismatch")
            elif shell is None:
                w.require(candidate["revision"] == 1 and (rotation is None or rotation["kind"] == "no_control"),
                          "status_initial_revision")
            else:
                w.require(candidate["revision"] > 1 and rotation is None, "status_replay")
            if shell is not None:
                wake_facts.check_anchors(shell["wake_anchors"], anchors)
            w.require(shell is not None or len(shells) < MAX_HEADS, "receiver_identity_capacity")
        # Epoch 27 applies admit_history_identity to its tentative history_days
        # here, before any candidate change, inside this same receiver CAS.
        stamp = w.ts(now)
        if shell is None:
            shell = dict(zip(("mesh_id", "device_id", "orchestrator_id"), key, strict=True))
            shell["first_verified_at"] = shell["last_verified_at"] = stamp
            shells.append(shell)
            shells.sort(key=_identity)
        shell.update(project_id=candidate["project_id"], enrollment_certificate_id=candidate["certificate_id"],
                     last_verified_at=max(stamp, shell["last_verified_at"]), presentation_state="active", wake_anchors=anchors)
        if exact is not None:
            heads.remove(exact)
        elif old is not None:
            retired = _invalidate(old, "rotated", head)
            next(row for row in shells if _identity(row) == retired)["presentation_state"] = "offline"
        heads.append(candidate)
        heads.sort(key=_identity)
        state.update(state="ready", rebuild_started_at=None)
        return False, retired
