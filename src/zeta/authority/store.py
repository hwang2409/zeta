"""The private, locked public-authority store and its consistency proof."""

from __future__ import annotations

import fcntl
import logging
import os
import re
import stat
import threading
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from .._unix_permissions import Absent, private_dir
from ..core.session_files import atomic_publish_file
from ..storage_format import (
    RELAY_EFFECT_EPOCH,
    ROOT_AUTHORIZATION_EPOCH,
    STATUS_FACTS_EPOCH,
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    verify,
)
from . import root_authorization as r
from . import wire as w

_MAX_BYTES = 64 << 20
CAPACITY = {"roots": 1024, "certificates": 4096, "replay": 50_000, "receipts": 50_000}
REASONS = {
    "permit": {"policy_grant", "root_one_shot", "offline_recovery"},
    "tap_required": {"policy_requires_tap", "one_way_root_required"},
    "deny": {"policy_denied", "assignment_limit", "budget_exhausted", "budget_counter_unavailable", "effect_not_started"},
}
LEASE = timedelta(minutes=10)
_ROW = "issuer_key_id operation_id capability target_digest envelope_digest payload_digest session_operation_digest preparation_digest policy_id policy_revision state receipt_id claimed_at attempt_deadline accepted_at denied_at assignment_day effect"
_LOCKS = threading.local()


def relay_id(row: dict) -> str | None:
    operation = row["operation_id"]
    capability = row["capability"]
    relay_capability = capability == "work.request" or (
        capability == "child.spawn" and ("state" not in row or row.get("effect_digest") is not None)
    )
    if relay_capability and re.fullmatch(r"relay:[0-9a-f]{32}", operation):
        return operation[6:]
    return None


def require_lock() -> None:
    if not getattr(_LOCKS, "authority", False):
        raise RuntimeError("session operation requires authority before publication")


def operation_key(row: dict) -> str:
    return w.sha(b"zeta.mesh.operation-key.v1\0" + w.canonical([row["issuer_key_id"], row["operation_id"]]))


def security_event() -> None:
    logging.getLogger(__name__).error("mesh_authority_invalid_state")


_MISMATCH_LOCK = threading.Lock()
_MISMATCH_LAST = {}
_MISMATCH_EFFECTS = {}
_MISMATCH_SINKS = {}


def subscribe_mismatches(home: Path, sink):
    directory = private_dir(home, create=False)
    w.require(not isinstance(directory, Absent), "setup_required")
    with directory:
        identity = _home_identity(directory.fd)
    with _MISMATCH_LOCK:
        _MISMATCH_SINKS.setdefault(identity, set()).add(sink)

    def unsubscribe():
        with _MISMATCH_LOCK:
            sinks = _MISMATCH_SINKS[identity]
            sinks.remove(sink)
            if not sinks:
                del _MISMATCH_SINKS[identity]

    return unsubscribe


def mismatch_body(fd):
    with _MISMATCH_LOCK:
        body = _MISMATCH_LAST.get(_home_identity(fd))
        return None if body is None else dict(body)


def _home_identity(fd):
    info = os.fstat(fd)
    return os.getpid(), info.st_dev, info.st_ino


def suspect_effects(fd):
    with _MISMATCH_LOCK:
        return _MISMATCH_EFFECTS.get(_home_identity(fd), frozenset())


def observe_mismatches(fd, identities):
    """Deduplicate an aggregate transition per home and process, never on disk."""
    home = _home_identity(fd)
    digest = (w.sha(b"zeta.mesh.mismatch-set.v1\0" + w.canonical(sorted(identities, key=w.canonical))).removeprefix("sha256:")
              if identities else None)
    with _MISMATCH_LOCK:
        if digest is None:
            _MISMATCH_LAST.pop(home, None)
            _MISMATCH_EFFECTS.pop(home, None)
        elif _MISMATCH_LAST.get(home, {}).get("digest") != digest:
            body = {"count": len(identities), "digest": digest}
            _MISMATCH_LAST[home] = body
            _MISMATCH_EFFECTS[home] = frozenset(row["session_operation_digest"] for row in identities)
            logging.getLogger(__name__).error("mesh_authority_effect_mismatch", extra={"body": body})
            for sink in _MISMATCH_SINKS.get(home, ()):
                sink(dict(body))


def authority_held() -> bool:
    return getattr(_LOCKS, "authority", False)


@dataclass(frozen=True, slots=True)
class SecurityHead:
    state_revision: int
    digest: str
    active_enrollments: frozenset[str] = frozenset()


def security_head(state: dict | None) -> SecurityHead:
    if state is None:
        return SecurityHead(0, w.sha(w.canonical(None)))
    roots = sorted((r["role"], r["key_id"]) for r in state["roots"] if r["status"] == "active")
    certificates = sorted((r["certificate_id"], r["tbs"]["subject_key_id"], r["status"],
                           r["tbs"]["not_before"], r["tbs"]["not_after"]) for r in state["certificates"])
    payload = {"roots": roots, "policy_head": state["policy_head"], "certificates": certificates}
    revoked = revocation_map(state["policy_head"]["revocations"])
    index = certificate_index(state)
    active = frozenset(r["certificate_id"] for r in state["certificates"]
                       if r["status"] == "active" and not matched_revocations(r, revoked, index))
    return SecurityHead(state["state_revision"], w.sha(w.canonical(payload)), active)


@contextmanager
def locked(home: Path, epoch: int, *, pinned_fd: int | None = None, nonblocking=False):
    """Acquire the epoch-26 status fence before any authority transaction."""
    from ..mesh_status.store import authority_fence, enabled, receiver_held

    w.require(feature_enabled(epoch, StorageFeature.MESH_AUTHORITY), "feature_disabled")
    w.require(not authority_held() and not receiver_held(), "authority_lock_order")
    if pinned_fd is None:
        directory = private_dir(home, create=False)
        w.require(not isinstance(directory, Absent), "setup_required")
        with directory, locked(home, epoch, pinned_fd=directory.fd, nonblocking=nonblocking) as store:
            yield store
        return
    with authority_fence(home, epoch, pinned_fd=pinned_fd, nonblocking=nonblocking):
        store = None
        try:
            with _locked_fd(pinned_fd, epoch, nonblocking) as store:
                yield store
        finally:
            if enabled(epoch) and store is not None and store.changed_head is not None:
                from ..mesh_status.receiver import reconcile_authority_commit

                reconcile_authority_commit(home, *store.changed_head)


@contextmanager
def _locked_fd(fd: int, epoch: int, nonblocking: bool):
    # A fresh open file description is necessary even for callers sharing a fd.
    guard = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
    try:
        w.require(not getattr(_LOCKS, "authority", False), "authority_lock_reentry")
        fcntl.flock(guard, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        _LOCKS.authority = True
        transaction = Transaction(guard, epoch)
        try:
            yield transaction
        finally:
            transaction.fd = -1
            _LOCKS.authority = False
    finally:
        os.close(guard)


def _qualify(info: os.stat_result, *, directory: bool) -> None:
    kind, mode = (stat.S_ISDIR, 0o700) if directory else (stat.S_ISREG, 0o600)
    w.require(kind(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode
              and (directory or info.st_nlink == 1), "invalid_store")


class ReplayIndex:
    def __init__(self, rows):
        self.operations = {}
        self.sessions = {}
        self.destinations = {}
        self.pending = []
        self.relay = {}
        for row in rows:
            self.operations[row["issuer_key_id"], row["operation_id"]] = row
            if (digest := row["session_operation_digest"]) is not None:
                self.sessions[digest] = row
                self.destinations[digest[:32]] = row
            if row.get("effect_digest") is not None:
                self.relay[relay_id(row)] = row
            if row["state"] == "pending":
                self.pending.append(row)


class AuthorityState(dict):
    def __init__(self, state, relay_join_errors):
        super().__init__(state)
        self.relay_join_errors = relay_join_errors
        self.index = ReplayIndex(self["replay"])


def read_mesh_json(directory: int, name: str, limit: int) -> dict | None:
    """Read a bounded canonical owner file through the caller's pinned directory."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=directory)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        _qualify(info, directory=False)
        w.require(info.st_size <= limit, "invalid_store")
        data = stream.read(limit + 1)
        w.require(len(data) == info.st_size, "invalid_store")
        value = w.decode(data)
        w.require(w.canonical(value) == data, "invalid_store")
        try:
            current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            raise w.AuthorityRefusal("invalid_store") from None
        _qualify(current, directory=False)
        w.require(os.path.samestat(info, current) and (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                  == (current.st_size, current.st_mtime_ns, current.st_ctime_ns), "invalid_store")
        return value


class Transaction:
    def __init__(self, fd: int, epoch: int):
        self.fd = fd
        self.epoch = epoch
        self._head = None
        self.changed_head = None
        # certificate_id -> status of the last state read or published by this transaction.
        self._certificates_read = None

    @contextmanager
    def _mesh(self, create: bool):
        if create:
            try:
                os.mkdir("mesh", mode=0o700, dir_fd=self.fd)
            except FileExistsError:
                pass
            else:
                os.fsync(self.fd)
        dfd = os.open("mesh", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=self.fd)
        try:
            _qualify(os.fstat(dfd), directory=True)
            yield dfd
        finally:
            os.close(dfd)

    def read_json(self, name: str, limit: int) -> dict | None:
        try:
            with self._mesh(False) as dfd:
                return read_mesh_json(dfd, name, limit)
        except FileNotFoundError:
            return None

    def stage_present(self) -> bool:
        from .upgrade import STAGE

        try:
            with self._mesh(False) as dfd:
                os.stat(STAGE, dir_fd=dfd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True

    def read(self, *, migrating: bool = False, offline_upgrade: bool = False) -> AuthorityState | None:
        rooted = self.epoch >= ROOT_AUTHORIZATION_EPOCH
        try:
            w.require(not rooted or offline_upgrade or not self.stage_present(), "root_migration_incomplete")
            state = self.read_json("authority.json", _MAX_BYTES)
            if state is None:
                return None
            witnessed = self.epoch >= RELAY_EFFECT_EPOCH
            if migrating:
                presence = {"effect_digest" in row for row in state["replay"]}
                w.require(len(presence) <= 1 and (not witnessed or presence != {False}))
                witnessed = presence == {True}
            join_errors = set() if witnessed and not migrating else None
            validate(state, witnessed=witnessed, relay_join_errors=join_errors, status_facts=self.epoch >= STATUS_FACTS_EPOCH, rooted=rooted,
                     control=feature_enabled(self.epoch, StorageFeature.MESH_CONTROL_DISPATCH),
                     device_join=feature_enabled(self.epoch, StorageFeature.MESH_DEVICE_JOIN))
            self._certificates_read = {row["certificate_id"]: row["status"] for row in state["certificates"]}
            if migrating and self.epoch < RELAY_EFFECT_EPOCH:
                w.require(all(relay_id(row) is None for row in state["replay"]))
            if feature_enabled(self.epoch, StorageFeature.MESH_STATUS_RECEIVERS):
                self._head = security_head(state)
            return AuthorityState(state, join_errors or set())
        except (OSError, w.AuthorityRefusal, OverflowError, RecursionError, TypeError, KeyError):
            security_event()
            raise w.AuthorityRefusal("root_migration_incomplete" if rooted else "invalid_store") from None

    def commit(self, state: dict, now: str) -> None:
        state["state_revision"] += 1
        state["updated_at"] = now
        self._publish(state, witnessed=self.epoch >= RELAY_EFFECT_EPOCH)
        if feature_enabled(self.epoch, StorageFeature.MESH_STATUS_RECEIVERS):
            head = security_head(state)
            if self._head is None or head.digest != self._head.digest:
                self.changed_head = (head, w.timestamp(now))
            elif self.changed_head is not None:
                self.changed_head = (head, self.changed_head[1])
            self._head = head

    def _publish(self, state, *, witnessed):
        device_join = feature_enabled(self.epoch, StorageFeature.MESH_DEVICE_JOIN)
        validate(state, witnessed=witnessed, status_facts=self.epoch >= STATUS_FACTS_EPOCH,
                 rooted=self.epoch >= ROOT_AUTHORIZATION_EPOCH,
                 control=feature_enabled(self.epoch, StorageFeature.MESH_CONTROL_DISPATCH), device_join=device_join)
        if device_join:
            _require_admitted(state, self._certificates_read or {})
        raw = w.canonical(state)
        w.require(len(raw) <= _MAX_BYTES, "authority_capacity")
        with self._mesh(True) as dfd:
            atomic_publish_file(dfd, "authority.json", raw)
        self._certificates_read = {row["certificate_id"]: row["status"] for row in state["certificates"]}


def check_root_writer(home_fd: int, epoch: int) -> None:
    """Refuse a rooted writer while its authority migration is incomplete."""
    try:
        Transaction(home_fd, epoch).read()
    except w.AuthorityRefusal:
        raise StorageFormatError("root_migration_incomplete") from None


def migrate_relay_effects(fd: int, epoch: int) -> None:
    # A newly created staging home cannot contain authority. In particular,
    # session publication can initialize such a home under another authority lock.
    try:
        os.stat("mesh", dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    with _locked_fd(fd, epoch, False) as store:
        state = store.read(migrating=True)
        if state is None or not state["replay"]:
            return
        if "effect_digest" not in state["replay"][0]:
            for row in state["replay"]:
                row["effect_digest"] = None
            store._publish(state, witnessed=True)
        elif epoch < RELAY_EFFECT_EPOCH:
            with store._mesh(False) as mesh:
                os.fsync(mesh)


@dataclass(frozen=True, slots=True)
class InboxReceipt:
    receipt_id: str
    issuer_key_id: str
    principal: str
    authority: str
    policy_revision: int
    payload_digest: str
    effect_digest: str | None

    def provenance(self) -> dict:
        return {
            "mesh_receipt_id": self.receipt_id,
            "mesh_issuer_key_id": self.issuer_key_id,
            "mesh_principal": self.principal,
            "mesh_authority": self.authority,
            "mesh_policy_revision": self.policy_revision,
        }


def inbox_receipts(home_fd: int, epoch: int | None = None, *, prove_home: Path | None = None) -> dict[str, InboxReceipt]:
    # Atomic replacements permit a read-only snapshot under the inbox owner lock.
    # Taking authority here would reverse the authority -> effect lock order.
    if epoch is None:
        from ..storage_format import _read_manifest

        epoch = _read_manifest(Path("."), home_fd, absent_epoch=0)
    state = Transaction(home_fd, epoch).read()
    if state is None:
        return {}
    w.require(not state.relay_join_errors, "invalid_store")
    if prove_home is not None and state.index.relay:
        from ..relay.authority import prove_effects

        if prove_effects(prove_home, epoch, state, sync=False):
            return {}
    receipts = {receipt["receipt_id"]: receipt for receipt in state["receipts"]}
    result = {}
    for row in state["replay"]:
        effect = row["effect"]
        if effect is None or effect["kind"] != "inbox":
            continue
        mid, rid = effect["id"], row["receipt_id"]
        w.require(mid not in result and mid == (relay_id(row) if row.get("effect_digest") else inbox_effect_id(rid)), "invalid_store")
        receipt = receipts[rid]
        result[mid] = InboxReceipt(rid, row["issuer_key_id"], receipt["principal"],
                                   receipt["authority"], row["policy_revision"], row["payload_digest"], row.get("effect_digest"))
    return result


def attention_reserved(home: Path, item_id: str) -> bool:
    directory = private_dir(home, create=False)
    if isinstance(directory, Absent):
        return False
    with directory:
        state = Transaction(directory.fd, verify(home).writer_epoch).read()
    return state is not None and any(
        row["effect"] == {"kind": "attention", "id": item_id} for row in state["replay"]
    )


def inbox_effect_id(receipt_id: str) -> str:
    return w.sha(b"zeta.mesh.inbox-effect.v1\0" + receipt_id.encode())[7:39]


def active_root(state: dict, role: str) -> dict:
    return next(row for row in state["roots"] if row["role"] == role and row["status"] == "active")


def root_bounds(row: dict):
    return w.interval(row["not_before"], row["not_after"])


def certificate_index(state: dict) -> dict:
    return {row["certificate_id"]: row for row in state["certificates"]}


def _effect_receipt(cert: dict) -> dict | None:
    receipt = cert.get("proof_receipt")
    return receipt if type(receipt) is dict and receipt.get("kind") == "root_effect" else None


def lineage(index: dict, cert: dict) -> list[dict]:
    """The certificate and every predecessor it supersedes; a direct or legacy row is its own lineage."""
    out, seen = [cert], {cert["certificate_id"]}
    while (receipt := _effect_receipt(out[-1])) is not None and receipt["supersedes"] is not None:
        parent = index.get(receipt["supersedes"])
        w.require(parent is not None and parent["certificate_id"] not in seen
                  and len(out) < CAPACITY["certificates"], "invalid_store")
        out.append(parent)
        seen.add(parent["certificate_id"])
    return out


def matched_revocations(cert: dict, rows: dict, index: dict) -> list[str]:
    """Revocation times of the certificate's lineage: distrust of a predecessor reaches every successor."""
    return [rows[key] for row in lineage(index, cert)
            for key in (("certificate", row["certificate_id"]), ("subject_key", row["tbs"]["subject_key_id"]))
            if key in rows]


def revocation_map(rows: list[dict]) -> dict:
    return {(row["kind"], row["id"]): row["effective_at"] for row in rows}


def validate_revocation_targets(state: dict, rows: dict) -> None:
    cert_ids = {row["certificate_id"] for row in state["certificates"]}
    subject_ids = {row["tbs"]["subject_key_id"] for row in state["certificates"]}
    subject_ids.difference_update(row["key_id"] for row in state["roots"])
    w.require(all(key in (cert_ids if kind == "certificate" else subject_ids) for kind, key in rows),
              "invalid_revocation_target")


def validate(state: dict, *, witnessed: bool, relay_join_errors=None, status_facts=False, rooted=False, control=False,
             device_join=False) -> None:
    w.exact(dict(state), "version state_revision updated_at roots certificates policy_head active_policy replay receipts"
            + (" root_authorizations" if rooted else ""))
    w.require(w.integer(state["version"]) == (2 if rooted else 1))
    w.integer(state["state_revision"], 1)
    w.timestamp(state["updated_at"])
    for name, limit in CAPACITY.items():
        w.require(type(state[name]) is list)
        w.require(len(state[name]) <= limit, "authority_capacity")
    root_ids = {}
    active = {}
    for row in state["roots"]:
        role = w.enum(row["role"], {"operator_root", "recovery_root"})
        if rooted and role == "operator_root":
            w.exact(row, "role key_id descriptor status not_before not_after installed_at retired_at counter")
            descriptor = r.descriptor(row["descriptor"])
            w.require((row["key_id"], row["not_before"], row["not_after"]) ==
                      (descriptor["root_key_id"], descriptor["not_before"], descriptor["not_after"]))
            if row["counter"] is not None:
                w.require(descriptor["kind"] == "webauthn" and w.integer(row["counter"], 1) < 2**32)
        else:
            w.exact(row, "role key_id public_key status not_before not_after installed_at retired_at")
            w.root({k: v for k, v in row.items() if k not in {"status", "installed_at", "retired_at"}}, role)
        key = row["key_id"]
        w.require(key not in root_ids)
        root_ids[key] = row
        installed = w.timestamp(row["installed_at"])
        if w.enum(row["status"], {"active", "retired"}) == "active":
            w.require(row["retired_at"] is None and role not in active)
            active[role] = row
        else:
            w.require(role == "operator_root" and w.timestamp(row["retired_at"]) >= installed)
    w.require(active.keys() == {"operator_root", "recovery_root"})
    if rooted:
        from .root_effects import validate_rows

        validate_rows(state["root_authorizations"], {key for key, item in root_ids.items() if item["role"] == "operator_root"},
                      receipts=device_join)
    operator = active["operator_root"]
    head = w.exact(state["policy_head"], "policy_digest revision revocations")
    w.digest(head["policy_digest"])
    w.integer(head["revision"], 1)
    w.revocations(head["revocations"])
    revoked = revocation_map(head["revocations"])
    policy = state["active_policy"]
    if policy is not None:
        w.exact(policy, "policy_digest tbs activated_at " + ("proof_receipt" if rooted else "signature"))
        w.timestamp(policy["activated_at"])
        tbs = policy["tbs"]
        if rooted:
            validate_proof_receipt("policy", tbs, policy["proof_receipt"], operator)
        else:
            w.verify("policy", w.signed("policy", {"tbs": tbs, "signature": policy["signature"]}),
                     operator["public_key"])
        w.require(head == {"policy_digest": w.object_digest("policy", tbs), "revision": tbs["revision"],
                           "revocations": tbs["revocations"]} and policy["policy_digest"] == head["policy_digest"])
    cert_ids = set()
    index = certificate_index(state)
    for cert in state["certificates"]:
        w.exact(cert, "certificate_id tbs status recorded_at status_at " + ("proof_receipt" if rooted else "signature"))
        w.timestamp(cert["recorded_at"])
        w.timestamp(cert["status_at"])
        tbs = cert["tbs"]
        if rooted:
            r.validate_tbs("certificate", tbs)
        else:
            signed = w.signed("certificate", {"tbs": tbs, "signature": cert["signature"]})
        cid = w.object_digest("certificate", tbs)
        w.require(cert["certificate_id"] == cid and cid not in cert_ids and tbs["subject_key_id"] not in root_ids)
        cert_ids.add(cid)
        issuer = root_ids.get(tbs["issuer_root_key_id"])
        status = w.enum(cert["status"], {"active", "revoked", "expired", "retired"})
        if rooted and issuer is None and status == "retired":
            # A verified v1 certificate remains a historical revocation target,
            # not an executable credential or alternate proof format.
            w.exact(cert["proof_receipt"], "legacy_signature_digest")
            w.digest(cert["proof_receipt"]["legacy_signature_digest"])
        else:
            w.require(issuer is not None and issuer["role"] == "operator_root")
            w.within(root_bounds(tbs), root_bounds(issuer))
            if rooted and device_join and _effect_receipt(cert) is not None:
                validate_effect_receipt(cert, state)
            elif rooted:
                validate_proof_receipt("certificate", tbs, cert["proof_receipt"], issuer)
            else:
                w.verify("certificate", signed, issuer["public_key"])
        if status == "retired":
            w.require(issuer is None or issuer["retired_at"] == cert["status_at"])
        else:
            w.require(policy is not None and issuer is operator)
            rows = matched_revocations(cert, revoked, index)
            if rows:
                w.require(status == "revoked" and cert["status_at"] == min(rows))
            elif status == "active":
                w.require(cert["status_at"] == cert["recorded_at"])
            else:
                w.require(status == "expired" and cert["status_at"] == tbs["not_after"])
    if device_join:
        _validate_effect_rows(state)
    validate_revocation_targets(state, revoked)
    _validate_replay(state, witnessed=witnessed, relay_join_errors=relay_join_errors, status_facts=status_facts, control=control)


def validate_proof_receipt(kind, tbs, receipt, root):
    r.validate_tbs(kind, tbs)
    w.exact(receipt, "root_key_id proof_digest object_digest verification_kind counter condition")
    w.require(receipt["root_key_id"] == root["key_id"] and receipt["verification_kind"] == root["descriptor"]["kind"]
              and receipt["object_digest"] == r.expectation(kind, tbs).digest)
    w.digest(receipt["proof_digest"])
    if receipt["verification_kind"] == "webauthn":
        counter = w.integer(receipt["counter"])
        w.require(counter <= (root["counter"] or 0))
        w.require(receipt["condition"] is None or (counter == 0 and root["counter"] is not None
                  and receipt["condition"] == "counter_unavailable"))
    else:
        w.require(receipt["counter"] is receipt["condition"] is None)


_EFFECT_RECEIPT = ("kind challenge_id receipt_id consumed_receipt_digest capability effect_kind effect_id root_key_id "
                   "supersedes")
_EFFECT_UNIQUE = ("challenge_id", "receipt_id", "consumed_receipt_digest", "effect_id")


def _effect_shape(tbs: dict, receipt: object) -> dict:
    """The closed `root_effect` provenance variant. Only a first join is admitted until rotation lands."""
    from . import join_facts as join

    w.exact(receipt, _EFFECT_RECEIPT)
    w.require(len(w.canonical(receipt)) <= 640 and receipt["kind"] == "root_effect")
    w.pattern(receipt["challenge_id"], r"[0-9a-f]{32}")
    for key in ("receipt_id", "consumed_receipt_digest", "effect_id", "root_key_id"):
        w.digest(receipt[key])
    w.require((receipt["capability"], receipt["effect_kind"], receipt["supersedes"])
              == (join.JOIN, join.EFFECT_KINDS[join.JOIN], None))
    w.require(receipt["root_key_id"] == tbs["issuer_root_key_id"] and tbs["kind"] == "device")
    return receipt


def effect_certificate(state: dict, challenge_id: str) -> dict | None:
    """The certificate a root-effect receipt admitted, if any (at most one by the cross-row rule)."""
    return next((row for row in state["certificates"]
                 if (receipt := _effect_receipt(row)) is not None and receipt["challenge_id"] == challenge_id), None)


def _root_row(state: dict, challenge_id: str) -> dict | None:
    return next((row for row in state["root_authorizations"] if row["challenge_id"] == challenge_id), None)


def _effect_bound(tbs: dict, receipt: dict, row: dict) -> bool:
    """The variant names exactly the coordinator's consumed receipt, and the TBS carries the bound subject key."""
    from .root_effects import consumed_receipt_digest

    challenge, consumed = row["challenge_tbs"], row["consumed_receipt"]
    return (row["state"] in {"consumed", "complete"} and consumed is not None
            and receipt["receipt_id"] == row["receipt_id"]
            and receipt["consumed_receipt_digest"] == consumed_receipt_digest(consumed)
            and tuple(receipt[key] for key in ("capability", "effect_kind", "effect_id", "root_key_id"))
            == tuple(challenge[key] for key in ("capability", "effect_kind", "effect_id", "root_key_id"))
            and tbs["subject_key_id"] == consumed["confirmation_facts"]["device_subject_key_id"])


def validate_effect_receipt(cert: dict, state: dict) -> None:
    receipt = _effect_shape(cert["tbs"], cert["proof_receipt"])
    row = _root_row(state, receipt["challenge_id"])
    # After the 31-day root-row deletion only the standalone rules remain.
    w.require(row is None or _effect_bound(cert["tbs"], receipt, row))


def _validate_effect_rows(state: dict) -> None:
    """One receipt admits at most one certificate."""
    seen = {key: set() for key in _EFFECT_UNIQUE}
    for cert in state["certificates"]:
        if (receipt := _effect_receipt(cert)) is not None:
            for key in _EFFECT_UNIQUE:
                w.require(receipt[key] not in seen[key])
                seen[key].add(receipt[key])


def _require_admitted(state: dict, read: dict) -> None:
    """A provenance row this transaction did not read is published only while its receipt is `consumed`."""
    for cert in state["certificates"]:
        receipt = _effect_receipt(cert)
        if receipt is not None and cert["certificate_id"] not in read:
            row = _root_row(state, receipt["challenge_id"])
            w.require(row is not None and row["state"] == "consumed", "certificate_receipt_mismatch")


def admit_effect_certificate(tx: Transaction, state: dict, *, tbs: dict, proof_receipt: dict, now,
                             max_duration: timedelta) -> str:
    """The only writer of `root_effect` provenance: one certificate per consumed root receipt, one commit."""
    w.require(feature_enabled(tx.epoch, StorageFeature.MESH_DEVICE_JOIN) and state["version"] == 2,
              "feature_disabled")
    try:
        r.validate_tbs("certificate", tbs)
        _effect_shape(tbs, proof_receipt)
    except (w.AuthorityRefusal, KeyError, TypeError, AttributeError):
        raise w.AuthorityRefusal("certificate_receipt_mismatch") from None
    cid = w.object_digest("certificate", tbs)
    index = certificate_index(state)
    if (existing := index.get(cid)) is not None:
        w.require(w.canonical([existing["tbs"], existing["proof_receipt"]]) == w.canonical([tbs, proof_receipt]),
                  "operation_conflict")
        return cid
    w.require(all((other := _effect_receipt(row)) is None
                  or all(other[key] != proof_receipt[key] for key in _EFFECT_UNIQUE)
                  for row in state["certificates"]), "operation_conflict")
    row = _root_row(state, proof_receipt["challenge_id"])
    w.require(row is not None and row["state"] == "consumed" and _effect_bound(tbs, proof_receipt, row),
              "certificate_receipt_mismatch")
    challenge, policy, root = row["challenge_tbs"], state["active_policy"], active_root(state, "operator_root")
    cert = {"certificate_id": cid, "tbs": tbs, "proof_receipt": proof_receipt}
    w.require(root["key_id"] == proof_receipt["root_key_id"] and policy is not None
              and (challenge["policy_id"], challenge["policy_revision"])
              == (policy["tbs"]["policy_id"], state["policy_head"]["revision"])
              and not matched_revocations(cert, revocation_map(state["policy_head"]["revocations"]), index),
              "admission_head_changed")
    subject = tbs["subject_key_id"]
    w.require(all(item["key_id"] != subject for item in state["roots"])
              and all(item["tbs"]["subject_key_id"] != subject for item in state["certificates"]), "role_key_conflict")
    start, stop = root_bounds(tbs)
    low, high = root_bounds(root)
    w.require(start <= now < stop and low <= start and (high is None or stop <= high)
              and stop - start <= max_duration, "admission_outside_validity")
    stamp = w.ts(now)
    state["certificates"].append({**cert, "status": "active", "recorded_at": stamp, "status_at": stamp})
    tx.commit(state, stamp)
    return cid


def _validate_replay(state: dict, *, witnessed: bool, relay_join_errors, status_facts, control) -> None:
    receipts = defaultdict(list)
    relay_rows = defaultdict(list)
    for row in state["receipts"]:
        w.exact(row, "receipt_id operation_key_digest result reason principal authority policy_revision created_at")
        rid = w.oid(row["receipt_id"])
        w.digest(row["operation_key_digest"])
        w.enum(row["reason"], REASONS[w.enum(row["result"], REASONS)])
        w.enum(row["principal"], w.PRINCIPALS)
        w.enum(row["authority"], w.AUTHORITIES)
        w.integer(row["policy_revision"], 1)
        w.timestamp(row["created_at"])
        receipts[rid].append(row)
    seen, sessions = set(), set()
    for row in state["replay"]:
        w.exact(row, _ROW + (" effect_digest" if witnessed else "")
                + (" tap_expires_at" if status_facts and "tap_expires_at" in row else ""))
        for key in ("issuer_key_id", "target_digest", "envelope_digest", "payload_digest"):
            w.digest(row[key])
        w.oid(row["operation_id"])
        w.oid(row["policy_id"])
        w.integer(row["policy_revision"], 1)
        locked_key = operation_key(row)
        w.require(locked_key not in seen)
        seen.add(locked_key)
        cap = w.enum(row["capability"], w.CAPABILITIES | {"root.recover"})
        if cap == "session.create":
            key = w.pattern(row["session_operation_digest"], r"[0-9a-f]{64}")
            w.require(key[:32] not in sessions)
            w.pattern(row["preparation_digest"], r"[0-9a-f]{64}")
            sessions.add(key[:32])
        else:
            w.require(row["session_operation_digest"] is None and row["preparation_digest"] is None)
        mid = relay_id(row) if witnessed else None
        if mid is not None:
            w.require(cap != "child.spawn" or control)
            relay_rows[mid].append(row)
            w.pattern(row["effect_digest"], r"[0-9a-f]{64}")
        else:
            w.require(row.get("effect_digest") is None)
        claimed = w.timestamp(row["claimed_at"])
        if cap in w.ASSIGNMENTS:
            w.require(w.day(row["assignment_day"]) == claimed.date().isoformat())
        else:
            w.require(row["assignment_day"] is None)
        matches = receipts.pop(w.oid(row["receipt_id"]), [])
        status = w.enum(row["state"], {"pending", "accepted", "denied"})
        joined = len(matches) == 1 and (matches[0]["operation_key_digest"], matches[0]["policy_revision"],
                                       matches[0]["created_at"]) == (locked_key, row["policy_revision"], row["claimed_at"])
        if not joined:
            w.require(relay_join_errors is not None and mid is not None and status == "accepted")
            relay_join_errors.add(locked_key)
        result = matches[0]["result"] if joined else "permit"
        if "tap_expires_at" in row:
            w.require(status == "denied" and result == "tap_required" and w.timestamp(row["tap_expires_at"]) > claimed)
        if status == "pending":
            w.require(w.timestamp(row["attempt_deadline"]) == claimed + LEASE
                      and row["accepted_at"] is row["denied_at"] is row["effect"] is None
                      and result == "permit" and cap != "root.recover")
        elif status == "accepted":
            effect = w.exact(row["effect"], "kind id")
            if mid is not None and control and effect["kind"] == "control":
                w.require(cap in {"work.request", "child.spawn"})
                w.pattern(effect["id"], r"[0-9a-f]{64}")
                if joined:
                    w.require((matches[0]["principal"], matches[0]["authority"]) == ("front_door", "agent_delegated"))
            elif mid is not None:
                w.require(cap == "work.request" and effect == {"kind": "inbox", "id": mid})
            else:
                w.enum(effect["kind"], {"inbox", "attention", "admission", "recovery"}
                       if cap != "root.recover" else {"recovery"})
            w.oid(effect["id"])
            w.require(w.timestamp(row["accepted_at"]) >= claimed and row["attempt_deadline"] is row["denied_at"] is None
                      and result == "permit")
        else:
            w.require(w.timestamp(row["denied_at"]) >= claimed and row["accepted_at"] is row["attempt_deadline"] is row["effect"] is None
                      and result != "permit" and cap != "root.recover")
    if relay_join_errors:
        # If a relay row points at the wrong receipt, its own receipt may now
        # be orphaned. This is evidence of the same non-unique join.
        receipts = {rid: rows for rid, rows in receipts.items()
                    if any(receipt["operation_key_digest"] not in relay_join_errors for receipt in rows)}
    w.require(not receipts)
    for mid, rows in relay_rows.items():
        # Each accepted effect shape is already checked above. Only duplicate
        # relay ids can make an otherwise valid join ambiguous at this point.
        ambiguous = len(rows) != 1
        if ambiguous:
            w.require(relay_join_errors is not None and any(row["state"] == "accepted" for row in rows))
            relay_join_errors.update(operation_key(row) for row in rows if row["state"] == "accepted")
