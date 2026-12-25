"""Authority decisions and durable replay, without transport or signing."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol

from .._unix_permissions import Absent, private_dir
from ..storage_format import (
    RELAY_EFFECT_EPOCH,
    ROOT_AUTHORIZATION_EPOCH,
    STATUS_FACTS_EPOCH,
    StorageFeature,
    feature_enabled,
    offline_home,
    verify,
)
from . import root_authorization as r
from . import store as s
from . import wire as w

if TYPE_CHECKING:
    from ..core.session import SessionManager
    from ..core.session_tree_budget import SessionTreeBudget
    from .root_effects import RootEffectRegistry
    from .session import SessionPreparation


@dataclass(frozen=True, slots=True)
class AuthorityTarget:
    device_id: str
    project_id: str | None = None
    session_id: str | None = None
    attention_id: str | None = None


@dataclass(frozen=True, slots=True)
class TrustedRootPins:
    operator_key_id: str
    recovery_key_id: str


@dataclass(frozen=True, slots=True)
class JoinPins:
    operator_key_id: str
    recovery_key_id: str
    policy_id: str
    policy_revision: int
    policy_digest: str


@dataclass(frozen=True, slots=True)
class DeviceIssuanceSnapshot:
    operator_root: dict
    operator_key_id: str
    operator_bounds: tuple[datetime, datetime | None]
    recovery_root: dict
    recovery_key_id: str
    root_key_ids: frozenset[str]
    revocations: dict[tuple[str, str], str]
    certificates: tuple[dict, ...]
    policy_id: str
    policy_head_digest: str
    policy_revision: int
    active_policy: dict
    epoch: int


@dataclass(frozen=True, slots=True)
class AdmissionFacts:
    """Trusted local facts, never decoded from an untrusted envelope."""

    denied: bool = False
    source_project: str | None = None
    authenticated_delivery: tuple[str, str] | None = None
    merge_facts: frozenset[str] = frozenset()
    resolved_force_push: tuple[str, str, str] | None = None
    budget: SessionTreeBudget | None = None
    session: SessionPreparation | None = None


@dataclass(frozen=True, slots=True)
class Admission:
    result: str
    reason: str
    receipt_id: str
    principal: str
    authority: str
    policy_revision: int
    effect: dict | None
    issuer_key_id: str
    duplicate: bool = field(default=False, compare=False)

    @property
    def trust(self) -> str:
        return "trusted_assignment" if self.result == "permit" else "information"


@dataclass(frozen=True, slots=True)
class AuthorityRequest:
    """Exact signed bytes and the target/facts resolved by a trusted adapter."""

    policy: AuthorityPolicy
    capability: str
    target: AuthorityTarget
    facts: AdmissionFacts
    envelope: object
    payload: bytes


class AdmissionEffect(Protocol):
    kind: str

    def effect_id(self, receipt_id: str) -> str: ...

    def prepare(self, admission: Admission) -> AbstractContextManager[Callable[[], None]]:
        """Hold the effect-owner lock; validate before returning the durable write."""
        ...


@dataclass(frozen=True, slots=True)
class AuthorityProjection:
    receiving: str
    signing: str
    state_revision: int | None = None
    operator_key_id: str | None = None
    recovery_key_id: str | None = None
    policy_revision: int | None = None
    active_certificates: int = 0
    parent_signing: str | None = None
    effect_mismatch: dict | None = None
    root_authorization: dict | None = None
    parent_root_authorization: dict | None = None


@dataclass(frozen=True, slots=True)
class PolicyActivationPreparation:
    expected_state_revision: int
    policy_id: str
    policy_revision: int
    policy_digest: str
    operator_root: dict
    revocation_times: tuple[tuple[tuple[str, str], str], ...]


@dataclass(frozen=True, slots=True)
class AuthorityWindows:
    """Local verifier maxima; no remote object can select these bounds."""

    front_door_certificate: timedelta = timedelta(hours=24)
    peer_certificate: timedelta = timedelta(days=30)
    operator_root: timedelta = timedelta(days=366)
    envelope: timedelta = timedelta(minutes=10)
    root_one_shot: timedelta = timedelta(minutes=5)
    recovery: timedelta = timedelta(minutes=10)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(eq=False, slots=True)
class OfflineSetupAuthorization:
    """An identity capability, valid only inside its issuing offline context."""

    _store: s.Transaction
    _pins: TrustedRootPins | None


def _matches(row: dict, target: dict, facts: AdmissionFacts) -> bool:
    def selector(values, value):
        return values == ["*"] or value in values

    return (selector(row["projects"], target["project_id"]) and selector(row["machines"], target["device_id"])
            and all(condition in facts.merge_facts for condition in row["conditions"]))


def _decision(envelope: dict, policy: dict, facts: AdmissionFacts) -> tuple[str, str]:
    capability, target = envelope["capability"], envelope["target"]
    one_shot = envelope["principal"] == "operator"
    if facts.denied:
        return "deny", "policy_denied"
    if capability in w.ROOT_ONLY:
        return ("permit", "root_one_shot") if one_shot else ("tap_required", "one_way_root_required")
    if not one_shot and any(capability in row["capabilities"] and _matches(row, target, facts)
                            for row in policy["require_tap"]):
        return "tap_required", "policy_requires_tap"
    if one_shot or any(row["capability"] == capability and _matches(row, target, facts) for row in policy["grants"]):
        return "permit", "root_one_shot" if one_shot else "policy_grant"
    if (capability == "session.create" and policy["defaults"]["new_sessions"]
            or capability == "work.request" and policy["defaults"]["cross_project_requests"]
            and facts.source_project is not None and facts.source_project != target["project_id"]):
        return "permit", "policy_grant"
    return "deny", "policy_denied"


def _receipt(state: dict, row: dict) -> dict:
    return next(receipt for receipt in state["receipts"] if receipt["receipt_id"] == row["receipt_id"])


def _result(state: dict, row: dict) -> Admission:
    receipt = _receipt(state, row)
    return Admission(**{field: receipt[field] for field in (
        "result", "reason", "receipt_id", "principal", "authority", "policy_revision",
    )}, effect=row["effect"], issuer_key_id=row["issuer_key_id"])


def _lookup(state: dict, issuer: str, operation: str) -> dict | None:
    return state.index.operations.get((issuer, operation))


def _claim(state: dict, envelope: dict, binding: dict, now: datetime,
           decision: tuple[str, str], *, effect: dict | None = None, track_tap=False) -> dict:
    w.require(len(state["replay"]) < s.CAPACITY["replay"], "authority_capacity")
    stamp = w.ts(now)
    result, reason = decision
    status = "accepted" if effect is not None else "pending" if result == "permit" else "denied"
    row = {
        **binding, "operation_id": envelope["operation_id"], "issuer_key_id": envelope["issuer_key_id"],
        "policy_id": envelope["policy_id"], "policy_revision": envelope["policy_revision"], "state": status,
        "claimed_at": stamp, "attempt_deadline": w.ts(now + s.LEASE) if status == "pending" else None,
        "accepted_at": stamp if status == "accepted" else None, "denied_at": stamp if status == "denied" else None,
        "assignment_day": w.day(now.date().isoformat()) if binding["capability"] in w.ASSIGNMENTS else None,
        "effect": effect,
    }
    if track_tap and result == "tap_required" and w.timestamp(envelope["expires_at"]) > now:
        row["tap_expires_at"] = envelope["expires_at"]
    key = s.operation_key(row)
    row["receipt_id"] = key
    state["receipts"].append({
        "receipt_id": key, "operation_key_digest": key, "result": result, "reason": reason,
        "principal": envelope["principal"], "authority": envelope["authority"],
        "policy_revision": envelope["policy_revision"], "created_at": stamp,
    })
    state["replay"].append(row)
    return row


def _terminalize(state: dict, row: dict, now: datetime, effect: dict | None) -> None:
    stamp = w.ts(now)
    row.update(attempt_deadline=None, effect=effect, state="accepted" if effect else "denied",
               accepted_at=stamp if effect else None, denied_at=None if effect else stamp)
    if effect is None:
        _receipt(state, row).update(result="deny", reason="effect_not_started")


class StatusRejected(w.AuthorityRefusal):
    """A completely proved refusal of one status delivery, not a local failure."""


@contextmanager
def permanent_status_checks():
    """Use only around pure checks, never around local reads or writes."""
    try:
        yield
    except StatusRejected:
        raise
    except w.AuthorityRefusal as exc:
        raise StatusRejected(exc.code) from None


@dataclass(frozen=True, slots=True)
class StatusPermit:
    head: s.SecurityHead
    mesh_id: str
    subject_public_key: str
    certificate_bounds: tuple
    policy_bounds: tuple
    policy_id: str
    policy_revision: int
    policy_hash: str
    assignments: int
    taps: tuple[tuple[str, str], ...]


def _current_taps(state, policy, device, project, session, now):
    if session is None:
        return ()
    targets = {w.object_digest("target", {"device_id": device, "project_id": project,
                                         "session_id": target_session, "attention_id": None})
               for target_session in (None, session)}
    revoked = s.revocation_map(state["policy_head"]["revocations"])
    issuers = {row["tbs"]["subject_key_id"] for row in state["certificates"]
               if row["status"] == "active" and not s.matched_revocations(row, revoked)
               and (row["tbs"]["not_after"] is None or w.timestamp(row["tbs"]["not_after"]) > now)}
    resolved = {}
    for row in state["replay"]:
        if row["state"] == "accepted" and row["target_digest"] in targets:
            key = (row["target_digest"], row["capability"], row["payload_digest"])
            resolved[key] = max(resolved.get(key, ""), row["accepted_at"])
    result = {}
    for row in state["replay"]:
        expiry = row.get("tap_expires_at")
        key = (row["target_digest"], row["capability"], row["payload_digest"])
        if (expiry is not None and row["target_digest"] in targets and row["issuer_key_id"] in issuers
                and row["policy_revision"] == policy["revision"] and row["policy_id"] == policy["policy_id"]
                and w.timestamp(expiry) > now and resolved.get(key, "") < row["claimed_at"]):
            result[row["operation_id"]] = min(expiry, result.get(row["operation_id"], expiry))
            w.require(len(result) <= 32, "wake_source_capacity")
    return tuple(sorted(result.items()))


class AuthorityPolicy:
    """Own verification, locked policy/replay, and exactly one receipt per claim.

    Methods are blocking worker interfaces. Offline authorization is available
    only from the local CLI adapter; it is bound to one context and instance.
    """

    home: Path

    def __init__(self, home: Path, *, sessions: SessionManager | None = None,
                 clock: Callable[[], datetime] = _utc_now, windows: AuthorityWindows | None = None,
                 _root_owners: RootEffectRegistry | None = None):
        self.home = home.absolute()
        self._sessions = sessions
        self._clock = clock
        self._windows = windows or AuthorityWindows()
        self._authorization = None
        self._startup_proved = False  # protected by the authority lock
        from .root_effects import PRODUCTION_OWNERS, RootEffectCoordinator

        self._root_effects = RootEffectCoordinator(self._transaction, self._now, _root_owners or PRODUCTION_OWNERS)
        if sessions is not None:
            w.require(sessions.home.absolute() == self.home)

    @contextmanager
    def _transaction(self):
        with ExitStack() as stack:
            manager = self._sessions
            if manager is None:
                from ..core.session import SessionManager
                from ..runtime.project_registry_state import ProjectRegistryState
                from ..storage_format import (
                    StorageFeature,
                    feature_enabled,
                    open_writer,
                )

                w.require(feature_enabled(verify(self.home).writer_epoch, StorageFeature.MESH_AUTHORITY), "feature_disabled")
                lease = stack.enter_context(open_writer(self.home))
                manager = SessionManager(self.home, project_registry_state=ProjectRegistryState(None),
                                         _storage_lease=lease)
                stack.callback(manager._storage_lease.close)
            fd = manager._storage_lease.directory_fd
            directory = private_dir(self.home, create=False)
            w.require(not isinstance(directory, Absent), "state_unavailable")
            current = stack.enter_context(directory)
            w.require(os.path.samestat(os.fstat(fd), os.fstat(current.fd)), "state_unavailable")
            transaction = stack.enter_context(s.locked(self.home, manager.observed_storage_epoch, pinned_fd=fd))
            transaction.manager = manager
            yield transaction

    @contextmanager
    def _offline_setup(self, pins: TrustedRootPins | None = None):
        if pins is not None:
            w.digest(pins.operator_key_id)
            w.digest(pins.recovery_key_id)
            w.require(pins.operator_key_id != pins.recovery_key_id, "pin_mismatch")
        with offline_home(self.home) as (epoch, fd), s.locked(self.home, epoch, pinned_fd=fd) as transaction:
            transaction.manager = SimpleNamespace(home=self.home, sessions_dir=self.home / "sessions",
                                                  observed_storage_epoch=epoch)
            auth = OfflineSetupAuthorization(transaction, pins)
            self._authorization = auth
            try:
                yield auth
            finally:
                self._authorization = None

    def _offline_store(self, auth: OfflineSetupAuthorization) -> s.Transaction:
        w.require(auth is not None and self._authorization is auth and auth._store.fd >= 0, "offline_required")
        return auth._store

    def status_permit(self, key_id, device_id, project_id, now, *, certificate_id, epoch, session_id=None) -> StatusPermit:
        """Snapshot an exact standing device permit inside the caller's status fence."""
        from ..mesh_status.store import held

        w.require(held(self.home), "status_lock_order")
        with s.locked(self.home, epoch) as store:
            state = self._existing(store)
            policy = self._active(state)
            operator = s.active_root(state, "operator_root")
            recovery = s.active_root(state, "recovery_root")
            cert = next((r for r in state["certificates"] if r["certificate_id"] == certificate_id), None)
            w.require(cert is not None, "setup_required")
            with permanent_status_checks():
                self._remote_root(operator, now)
                self._remote_root(recovery, now)
                w.require(cert["tbs"]["subject_key_id"] == key_id, "certificate_binding")
                tbs = cert["tbs"]
                w.require(cert["status"] == "active" and not s.matched_revocations(
                    cert, s.revocation_map(state["policy_head"]["revocations"])), "certificate_revoked")
                w.require(tbs["kind"] == "device" and tbs["issuer_root_key_id"] == operator["key_id"]
                          and "status.publish" in tbs["capability_ceiling"]
                          and device_id in tbs["target_ceiling"]["device_ids"]
                          and project_id in tbs["target_ceiling"]["project_ids"], "certificate_ceiling")
                cb = s.root_bounds(tbs)
                pb = w.interval(policy["issued_at"], policy["expires_at"])
                w.valid_at(cb, now)
                w.valid_at(pb, now)
                target = {"device_id": device_id, "project_id": project_id}
                env = {"principal": "device", "capability": "status.publish", "target": target}
                result, reason = _decision(env, policy, AdmissionFacts())
                w.require((result, reason) == ("permit", "policy_grant"), reason)
            assignments = sum(row["state"] != "denied" and row["assignment_day"] == now.date().isoformat()
                              for row in state["replay"])
            return StatusPermit(s.security_head(state), operator["key_id"], tbs["subject_public_key"], cb, pb,
                                policy["policy_id"], policy["revision"], state["policy_head"]["policy_digest"], assignments,
                                _current_taps(state, policy, device_id, project_id, session_id, now))

    def _now(self) -> datetime:
        value = self._clock()
        w.require(isinstance(value, datetime) and value.utcoffset() == timedelta(0), "invalid_clock")
        return value

    def _remote_root(self, row: dict, now: datetime):
        bounds = s.root_bounds(row)
        w.valid_at(bounds, now)
        return bounds

    @staticmethod
    def _set_policy(state: dict, policy: dict, digest: str, stamp: str) -> None:
        tbs = policy["tbs"]
        state["policy_head"] = {"policy_digest": digest, "revision": tbs["revision"], "revocations": tbs["revocations"]}
        state["active_policy"] = {**policy, "policy_digest": digest, "activated_at": stamp}

    @staticmethod
    def verify_root_proof(operator: dict, kind: str, tbs: dict, proof, now: datetime) -> dict:
        return r.accept_proof(operator, kind, tbs, proof, now)

    def _validate_policy(self, policy: dict, operator: dict, now: datetime) -> tuple[str, dict]:
        tbs = policy["tbs"]
        self._remote_root(operator, now)
        w.valid_at(w.interval(tbs["issued_at"], tbs["expires_at"]), now)
        if "descriptor" in operator:
            saved = {"tbs": tbs, "proof_receipt": self.verify_root_proof(operator, "policy", tbs,
                                                                      policy["root_proof"], now)}
        else:
            w.verify("policy", policy, operator["public_key"])
            saved = policy
        return w.object_digest("policy", tbs), saved

    def bootstrap_inactive(self, bundle, pins: TrustedRootPins, auth: OfflineSetupAuthorization) -> AuthorityProjection:
        store = self._offline_store(auth)
        rooted = store.epoch >= ROOT_AUTHORIZATION_EPOCH
        now = self._now()
        if rooted:
            if isinstance(bundle, bytes):
                w.require(len(bundle) <= 2 << 20, "object_too_large")
            parsed = w.exact(w.decode(bundle), "version operator_root recovery_root policy bootstrap_possession")
            w.require(w.integer(parsed["version"]) == 2 and len(w.canonical(parsed)) <= 2 << 20)
            operator = r.root_row(r.descriptor(parsed["operator_root"]), w.ts(now))
            recovery = parsed["recovery_root"]
            w.root(recovery, "recovery_root")
            policy = r.rooted_object("policy", parsed["policy"])
        else:
            parsed = w.bundle(bundle)
            operator, recovery, policy = (parsed[k] for k in ("operator_root", "recovery_root", "policy"))
        w.require(pins == auth._pins and (operator["key_id"], recovery["key_id"]) ==
                  (pins.operator_key_id, pins.recovery_key_id), "pin_mismatch")
        previous = store.read()
        if previous is not None:
            self._reconcile_expired(store, previous, self._now(), offline=True)
            raise w.AuthorityRefusal("already_initialized")
        stamp = w.ts(now)
        self._remote_root(recovery, now)
        if rooted:
            possession = w.exact(parsed["bootstrap_possession"], "tbs root_proof")
            tbs = w.exact(possession["tbs"], "version purpose operator_root_digest recovery_root_key_id "
                          "initial_policy_digest created_at nonce")
            w.require(w.integer(tbs["version"]) == 2 and tbs["purpose"] == "initial_bootstrap"
                      and tbs["operator_root_digest"] == operator["key_id"]
                      and tbs["recovery_root_key_id"] == recovery["key_id"]
                      and tbs["initial_policy_digest"] == w.object_digest("policy", policy["tbs"]))
            w.binary(tbs["nonce"], 32)
            w.require(timedelta(0) <= now - w.timestamp(tbs["created_at"]) < timedelta(minutes=5), "outside_validity")
            self.verify_root_proof(operator, "bootstrap_possession", tbs, possession["root_proof"], now)
        digest, saved = self._validate_policy(policy, operator, now)
        w.require(policy["tbs"]["revision"] == 1 and not policy["tbs"]["revocations"], "policy_chain_conflict")
        state = {"version": 1, "state_revision": 0, "certificates": [], "replay": [], "receipts": [],
                 "roots": [{**root, "status": "active", "installed_at": stamp, "retired_at": None}
                           for root in (operator, recovery)]}
        if rooted:
            state.update(version=2, root_authorizations=[])
        self._set_policy(state, saved, digest, stamp)
        store.commit(state, stamp)
        return self._project(state, now)

    def install_certificate(self, certificate) -> str:
        with self._transaction() as store:
            rooted = store.epoch >= ROOT_AUTHORIZATION_EPOCH
            signed = r.rooted_object("certificate", certificate) if rooted else w.signed("certificate", certificate)
            tbs = signed["tbs"]
            cid = w.object_digest("certificate", tbs)
            state = self._existing(store)
            now = self._now()
            self._reconcile_expired(store, state, now)
            self._active(state)
            operator = s.active_root(state, "operator_root")
            w.require(tbs["issuer_root_key_id"] == operator["key_id"], "untrusted_issuer")
            w.require(all(row["key_id"] != tbs["subject_key_id"] for row in state["roots"]), "role_key_conflict")
            bounds = s.root_bounds(tbs)
            w.valid_at(bounds, now)
            w.within(bounds, self._remote_root(operator, now))
            w.duration(bounds, self._windows.front_door_certificate if tbs["kind"] == "front_door" else self._windows.peer_certificate)
            if rooted:
                signed = {"tbs": tbs, "proof_receipt": self.verify_root_proof(operator, "certificate", tbs,
                                                                           signed["root_proof"], now)}
            else:
                w.verify("certificate", signed, operator["public_key"])
            stamp = w.ts(now)
            cert = {"certificate_id": cid, **signed, "status": "active", "recorded_at": stamp, "status_at": stamp}
            w.require(not s.matched_revocations(cert, s.revocation_map(state["policy_head"]["revocations"])), "certificate_revoked")
            if not any(row["certificate_id"] == cid for row in state["certificates"]):
                state["certificates"].append(cert)
                store.commit(state, stamp)
            return cid

    def install_joined(self, roots, policy, pins: JoinPins) -> AuthorityProjection:
        w.digest(pins.operator_key_id)
        w.digest(pins.recovery_key_id)
        w.require(pins.operator_key_id != pins.recovery_key_id, "pin_mismatch")
        w.oid(pins.policy_id)
        w.integer(pins.policy_revision, 1)
        w.digest(pins.policy_digest)
        with self._transaction() as store:
            w.require(feature_enabled(store.epoch, StorageFeature.MESH_DEVICE_ISSUER), "feature_disabled")
            now = self._now()
            stamp = w.ts(now)
            parsed_roots = w.exact(w.decode(roots), "operator_root recovery_root")
            operator = r.root_row(r.descriptor(parsed_roots["operator_root"]), stamp)
            recovery = parsed_roots["recovery_root"]
            w.root(recovery, "recovery_root")
            signed = r.rooted_object("policy", policy)
            w.require((operator["key_id"], recovery["key_id"]) == (pins.operator_key_id, pins.recovery_key_id),
                      "pin_mismatch")
            self._remote_root(recovery, now)
            digest, saved = self._validate_policy(signed, operator, now)
            tbs = signed["tbs"]
            w.require((tbs["policy_id"], tbs["revision"], digest) ==
                      (pins.policy_id, pins.policy_revision, pins.policy_digest), "pin_mismatch")
            previous = store.read()
            if previous is not None:
                self._reconcile_expired(store, previous, now)
                current_operator = s.active_root(previous, "operator_root")
                current_recovery = s.active_root(previous, "recovery_root")
                recovery_public = {k: current_recovery[k] for k in ("role", "key_id", "public_key", "not_before", "not_after")}
                w.require(current_operator.get("descriptor") == operator["descriptor"]
                          and recovery_public == recovery, "already_initialized")
                return self._adopt_policy_in_tx(store, previous, signed, now)
            state = {
                "version": 2, "state_revision": 0, "certificates": [], "replay": [], "receipts": [],
                "roots": [operator, {**recovery, "status": "active", "installed_at": stamp, "retired_at": None}],
                "root_authorizations": [],
            }
            self._set_policy(state, saved, digest, stamp)
            store.commit(state, stamp)
            return self._project(state, now)

    def _adopt_policy_in_tx(self, store: s.Transaction, state: dict, signed: dict, now: datetime) -> AuthorityProjection:
        tbs = signed["tbs"]
        operator = s.active_root(state, "operator_root")
        digest, saved = self._validate_policy(signed, operator, now)
        active = self._active(state)
        head = state["policy_head"]
        if digest == head["policy_digest"]:
            return self._project(state, now)
        w.require(tbs["policy_id"] == active["policy_id"] and tbs["revision"] > head["revision"],
                  "policy_chain_conflict")
        prev, current = s.revocation_map(head["revocations"]), s.revocation_map(tbs["revocations"])
        w.require(prev.items() <= current.items(), "revocation_not_monotonic")
        self._live_claims(state)
        for row in state["certificates"]:
            if row["status"] != "retired" and (matches := s.matched_revocations(row, current)):
                when = min(matches)
                w.require(row["status"] != "revoked" or row["status_at"] == when, "invalid_revocation_time")
                row.update(status="revoked", status_at=when)
        stamp = w.ts(now)
        self._set_policy(state, saved, digest, stamp)
        store.commit(state, stamp)
        return self._project(state, now)

    def adopt_policy(self, policy) -> AuthorityProjection:
        with self._transaction() as store:
            w.require(feature_enabled(store.epoch, StorageFeature.MESH_DEVICE_ISSUER), "feature_disabled")
            signed = r.rooted_object("policy", policy)
            state, now = self._existing(store), self._now()
            self._reconcile_expired(store, state, now)
            return self._adopt_policy_in_tx(store, state, signed, now)

    def prepare_device_issuance(self) -> DeviceIssuanceSnapshot:
        """Snapshot authority facts for device certificate issuance without holding the lock across signing."""
        with self._transaction() as store:
            w.require(feature_enabled(store.epoch, StorageFeature.MESH_DEVICE_ISSUER), "feature_disabled")
            state, now = self._existing(store), self._now()
            self._reconcile_expired(store, state, now)
            active = self._active(state)
            operator = s.active_root(state, "operator_root")
            recovery = s.active_root(state, "recovery_root")
            bounds = self._remote_root(operator, now)
            self._remote_root(recovery, now)
            w.require("descriptor" in operator, "root_authorization_required")
            w.require(operator["descriptor"]["kind"] == "secure_enclave", "unsupported_root_kind")
            head = state["policy_head"]
            recovery_public = {k: recovery[k] for k in ("role", "key_id", "public_key", "not_before", "not_after")}
            return DeviceIssuanceSnapshot(
                operator_root=r.descriptor(w.decode(w.canonical(operator["descriptor"]))),
                operator_key_id=operator["key_id"],
                operator_bounds=bounds,
                recovery_root=recovery_public,
                recovery_key_id=recovery["key_id"],
                root_key_ids=frozenset(row["key_id"] for row in state["roots"]),
                revocations=s.revocation_map(head["revocations"]),
                certificates=tuple(w.decode(w.canonical(row)) for row in state["certificates"]),
                policy_id=active["policy_id"],
                policy_head_digest=head["policy_digest"],
                policy_revision=head["revision"],
                active_policy=w.decode(w.canonical(active)),
                epoch=store.epoch,
            )

    @staticmethod
    def _existing(store: s.Transaction) -> dict:
        state = store.read()
        w.require(state is not None, "setup_required")
        return state

    @staticmethod
    def _active(state: dict) -> dict:
        row = state["active_policy"]
        w.require(row is not None, "policy_required")
        return row["tbs"]

    @staticmethod
    def _cas(state: dict, expected: int) -> None:
        w.require(w.integer(expected, 1) == state["state_revision"], "state_revision_conflict")

    def _live_claims(self, state: dict) -> None:
        w.require(not any(row["state"] == "pending" for row in state.index.pending), "operation_in_progress")

    def prepare_policy_activation(self) -> PolicyActivationPreparation:
        """Return the public head, bounded revocation times and operator descriptor under one lock."""
        with self._transaction() as store:
            state, now = self._existing(store), self._now()
            self._reconcile_expired(store, state, now)
            active = self._active(state)
            operator = s.active_root(state, "operator_root")
            self._remote_root(operator, now)
            w.require("descriptor" in operator, "root_authorization_required")
            head = state["policy_head"]
            return PolicyActivationPreparation(
                state["state_revision"], active["policy_id"], head["revision"], head["policy_digest"],
                r.descriptor(w.decode(w.canonical(operator["descriptor"]))),
                tuple(s.revocation_map(head["revocations"]).items()),
            )

    def activate_policy(self, policy, expected_state_revision: int) -> AuthorityProjection:
        with self._transaction() as store:
            signed = r.rooted_object("policy", policy) if store.epoch >= ROOT_AUTHORIZATION_EPOCH else w.signed("policy", policy)
            tbs = signed["tbs"]
            state, now = self._existing(store), self._now()
            self._reconcile_expired(store, state, now)
            operator = s.active_root(state, "operator_root")
            digest, saved = self._validate_policy(signed, operator, now)
            head = state["policy_head"]
            if state["active_policy"] is not None and digest == head["policy_digest"]:
                return self._project(state, now)
            self._cas(state, expected_state_revision)
            w.require(tbs["revision"] == head["revision"] + 1 and tbs["previous_policy_digest"] == head["policy_digest"],
                      "policy_chain_conflict")
            prev, current = s.revocation_map(head["revocations"]), s.revocation_map(tbs["revocations"])
            w.require(prev.items() <= current.items(), "revocation_not_monotonic")
            w.require(all(when == tbs["issued_at"] for key, when in current.items() if key not in prev), "invalid_revocation_time")
            s.validate_revocation_targets(state, current)
            self._live_claims(state)
            for row in state["certificates"]:
                if row["status"] != "retired" and (matches := s.matched_revocations(row, current)):
                    when = min(matches)
                    w.require(row["status"] != "revoked" or row["status_at"] == when, "invalid_revocation_time")
                    row.update(status="revoked", status_at=when)
            stamp = w.ts(now)
            self._set_policy(state, saved, digest, stamp)
            store.commit(state, stamp)
            return self._project(state, now)

    def recover_offline(self, recovery, auth: OfflineSetupAuthorization) -> AuthorityProjection:
        store = self._offline_store(auth)
        w.require(store.epoch >= ROOT_AUTHORIZATION_EPOCH, "feature_disabled")
        state, now = self._existing(store), self._now()
        recovery_root = s.active_root(state, "recovery_root")
        tbs, replacement, _proof = r.recovery_bundle(recovery, recovery_root, now)
        digest = w.sha(b"zeta.mesh.recovery.v2\0" + w.canonical(tbs))
        previous = _lookup(state, recovery_root["key_id"], tbs["recovery_id"])
        if previous is not None:
            w.require(previous["capability"] == "root.recover" and previous["envelope_digest"] == digest,
                      "operation_conflict")
            return self._project(state, now)
        self._cas(state, tbs["expected_state_revision"])
        w.require(tbs["expected_security_digest"] == s.security_head(state).digest, "state_revision_conflict")
        key = replacement["key_id"]
        w.require(all(row["key_id"] != key for row in state["roots"])
                  and all(cert["tbs"]["subject_key_id"] != key and cert["tbs"]["issuer_root_key_id"] != key
                          for cert in state["certificates"]), "role_key_conflict")
        self._live_claims(state)
        stamp = w.ts(now)
        operator = s.active_root(state, "operator_root")
        operator.update(status="retired", retired_at=stamp)
        for cert in state["certificates"]:
            if cert["status"] != "retired":
                cert.update(status="retired", status_at=stamp)
        policy = state["active_policy"]
        envelope = {"issuer_key_id": recovery_root["key_id"], "operation_id": tbs["recovery_id"],
                    "principal": "operator", "authority": "operator", "policy_id": policy["tbs"]["policy_id"]
                    if policy else "offline-recovery", "policy_revision": state["policy_head"]["revision"]}
        binding = {"capability": "root.recover", "target_digest": w.sha(w.DOMAINS["recovery.target"] + key.encode()),
                   "envelope_digest": digest, "payload_digest": w.sha(b""), "session_operation_digest": None,
                   "preparation_digest": None, "effect_digest": None}
        _claim(state, envelope, binding, now, ("permit", "offline_recovery"),
               effect={"kind": "recovery", "id": key})
        state["roots"].append(replacement)
        state["active_policy"] = None
        store.commit(state, stamp)
        return self._project(state, now)

    def recover(self, recovery, expected_state_revision: int) -> Admission:
        w.require(verify(self.home).writer_epoch < ROOT_AUTHORIZATION_EPOCH, "offline_required")
        signed = w.signed("recovery", recovery)
        tbs = signed["tbs"]
        env_digest = w.object_digest("recovery", tbs)
        with self._transaction() as store:
            state, now = self._existing(store), self._now()
            self._reconcile_expired(store, state, now)
            w.require(store.epoch < ROOT_AUTHORIZATION_EPOCH, "offline_required")
            recovery_root = s.active_root(state, "recovery_root")
            w.verify("recovery", signed, recovery_root["public_key"])
            replay = _lookup(state, recovery_root["key_id"], tbs["operation_id"])
            if replay is not None:
                w.require(replay["capability"] == "root.recover" and replay["envelope_digest"] == env_digest, "operation_conflict")
                return _result(state, replay)
            policy = self._active(state)
            self._cas(state, expected_state_revision)
            operator = s.active_root(state, "operator_root")
            w.require(tbs["current_root_key_id"] == operator["key_id"], "untrusted_issuer")
            self._remote_root(operator, now)
            bounds = w.interval(tbs["issued_at"], tbs["expires_at"])
            new_bounds = w.interval(tbs["replacement_not_before"], tbs["replacement_not_after"])
            w.valid_at(bounds, now)
            w.valid_at(new_bounds, now)
            w.within(bounds, self._remote_root(recovery_root, now))
            w.duration(bounds, self._windows.recovery)
            w.duration(new_bounds, self._windows.operator_root)
            replacement = tbs["replacement_root_key_id"]
            w.require(all(root["key_id"] != replacement for root in state["roots"])
                      and all(cert["tbs"]["subject_key_id"] != replacement for cert in state["certificates"])
                      and ("subject_key", replacement) not in s.revocation_map(state["policy_head"]["revocations"]),
                      "role_key_conflict")
            self._live_claims(state)
            stamp = w.ts(now)
            operator.update(status="retired", retired_at=stamp)
            for cert in state["certificates"]:
                if cert["status"] != "retired":
                    cert.update(status="retired", status_at=stamp)
            state["roots"].append({"role": "operator_root", "key_id": replacement,
                                   "public_key": tbs["replacement_root_public_key"], "status": "active",
                                   "not_before": tbs["replacement_not_before"], "not_after": tbs["replacement_not_after"],
                                   "installed_at": stamp, "retired_at": None})
            state["active_policy"] = None
            envelope = {"issuer_key_id": recovery_root["key_id"], "operation_id": tbs["operation_id"],
                        "principal": "operator", "authority": "operator", "policy_id": policy["policy_id"],
                        "policy_revision": policy["revision"]}
            binding = {"capability": "root.recover", "target_digest": w.sha(w.DOMAINS["recovery.target"] + replacement.encode()),
                       "envelope_digest": env_digest, "payload_digest": w.sha(b""),
                       "session_operation_digest": None, "preparation_digest": None}
            if store.epoch >= RELAY_EFFECT_EPOCH:
                binding["effect_digest"] = None
            row = _claim(state, envelope, binding, now, ("permit", "root_one_shot"),
                         effect={"kind": "recovery", "id": replacement})
            store.commit(state, stamp)
            return _result(state, row)

    def _project(self, state: dict | None, now: datetime, *,
                 signer_key: str | None = None, signing: str = "not_applicable") -> AuthorityProjection:
        if state is None:
            return AuthorityProjection("setup_required", signing)
        operator, recovery = (s.active_root(state, role) for role in ("operator_root", "recovery_root"))
        tips = {"state_revision": state["state_revision"], "operator_key_id": operator["key_id"],
                "recovery_key_id": recovery["key_id"], "policy_revision": state["policy_head"]["revision"]}
        if state["active_policy"] is None:
            return AuthorityProjection("policy_required", "policy_required", **tips)
        try:
            self._remote_root(operator, now)
            self._remote_root(recovery, now)
            tbs = state["active_policy"]["tbs"]
            w.valid_at(w.interval(tbs["issued_at"], tbs["expires_at"]), now)
        except w.AuthorityRefusal:
            return AuthorityProjection("invalid", "unhealthy" if signing == "ready" else signing, **tips)
        count = 0
        signer_found = False
        for row in state["certificates"]:
            if row["status"] == "active":
                try:
                    w.valid_at(s.root_bounds(row["tbs"]), now)
                except w.AuthorityRefusal:
                    continue
                count += 1
                cert = row["tbs"]
                signer_found |= (cert["kind"] == "front_door" and cert["subject_key_id"] == signer_key
                                 and now < w.timestamp(cert["not_after"]))
        if signing == "ready" and not signer_found:
            signing = "unhealthy"
        return AuthorityProjection("ready" if count else "setup_required", signing, **tips, active_certificates=count)

    def inspect(self) -> AuthorityProjection:
        return self._inspect()

    def _inspect(self, signer_key: str | None = None, signing: str = "not_applicable") -> AuthorityProjection:
        if signing == "ready":
            not_ready = "unhealthy"
        else:
            not_ready = signing
        try:
            epoch = verify(self.home).writer_epoch
            with s.locked(self.home, epoch) as store:
                store.manager = SimpleNamespace(home=self.home, sessions_dir=self.home / "sessions",
                                                observed_storage_epoch=epoch)
                state, now = store.read(), self._now()
                if state is not None:
                    try:
                        self._reconcile_expired(store, state, now, offline=True)
                    except w.AuthorityRefusal as exc:
                        if exc.code != "invalid_session_reservation":
                            raise
                        return AuthorityProjection("invalid", not_ready, effect_mismatch=s.mismatch_body(store.fd))
                return self._project(state, now, signer_key=signer_key,
                                     signing=not_ready if state is None else signing)
        except w.AuthorityRefusal as exc:
            if exc.code in {"invalid_store", "invalid_session_reservation"}:
                return AuthorityProjection("invalid", not_ready)
            raise

    def _prepare_attestation(self, issuer: str | None, signing: str, source: tuple[str, str], capability: str,
                             target: AuthorityTarget, operation_id: str, payload_digest: str):
        """Prove current public authority and bind one exact unsigned envelope."""
        w.enum(capability, w.CAPABILITIES - w.ROOT_ONLY)
        target_row = asdict(target)
        w.target(target_row, capability)
        w.oid(operation_id)
        w.digest(payload_digest)
        authority = "agent_delegated" if source[0] == "front_door_agent" else "operator_originated"
        with self._transaction() as store:
            state, now = self._existing(store), self._now()
            self._reconcile_expired(store, state, now)
            policy = self._active(state)
            w.require(issuer is not None, f"signer_{signing}")
            w.require(self._project(state, now).receiving == "ready", "receiving_not_ready")
            for cert in state["certificates"]:
                tbs = cert["tbs"]
                if (cert["status"] != "active" or tbs["kind"] != "front_door"
                        or tbs["subject_key_id"] != issuer):
                    continue
                lower, upper = s.root_bounds(tbs)
                start = max(now, lower)
                stop = min(start + self._windows.envelope, upper)
                if now >= stop or stop <= start:
                    continue
                env = {"version": 1, "operation_id": operation_id, "issued_at": w.ts(start),
                       "expires_at": w.ts(stop), "issuer_key_id": issuer,
                       "certificate_id": cert["certificate_id"], "principal": "front_door",
                       "authority": authority, "source": {"class": source[0], "event_id": source[1]},
                       "capability": capability, "target": target_row, "policy_id": policy["policy_id"],
                       "policy_revision": policy["revision"], "payload_digest": payload_digest}
                w.envelope_tbs(env)
                try:
                    self._check_certificate_envelope(state, env, cert, AdmissionFacts(
                        authenticated_delivery=source), now)
                except w.AuthorityRefusal:
                    continue
                return env, tbs["subject_public_key"]
            raise w.AuthorityRefusal("no_applicable_certificate")

    def _verify_envelope(self, state: dict, signed: dict, facts: AdmissionFacts,
                         now: datetime, *, historical: bool) -> None:
        env = signed["tbs"]
        issuer, source = env["issuer_key_id"], env["source"]
        interval = w.interval(env["issued_at"], env["expires_at"])
        principal, authority = env["principal"], env["authority"]
        w.valid_at(interval, now)
        w.duration(interval, self._windows.root_one_shot if principal == "operator" else self._windows.envelope)
        if principal == "operator":
            w.require(state["version"] == 1, "invalid_identity")
            w.require((authority, source["class"], env["certificate_id"]) == ("operator", "root_one_shot", None), "invalid_identity")
            root = next((row for row in state["roots"] if row["role"] == "operator_root" and row["key_id"] == issuer
                         and (historical or row["status"] == "active")), None)
            w.require(root is not None, "untrusted_issuer")
            w.within(interval, self._remote_root(root, now))
            w.verify("envelope", signed, root["public_key"])
            return
        cert = next((row for row in state["certificates"] if row["certificate_id"] == env["certificate_id"]), None)
        w.require(cert is not None, "untrusted_issuer")
        w.require((historical and state["version"] == 1) or cert["status"] == "active", "certificate_revoked")
        self._check_certificate_envelope(state, env, cert, facts, now)
        w.verify("envelope", signed, cert["tbs"]["subject_public_key"])

    def _check_certificate_envelope(self, state, env, cert, facts, now):
        issuer, source = env["issuer_key_id"], env["source"]
        principal, authority = env["principal"], env["authority"]
        interval = w.interval(env["issued_at"], env["expires_at"])
        tbs = cert["tbs"]
        w.require((principal, issuer) == (tbs["principal"], tbs["subject_key_id"])
                  and authority in tbs["authority_ceiling"] and source["class"] in tbs["source_ceiling"]
                  and env["capability"] in tbs["capability_ceiling"]
                  and env["target"]["device_id"] in tbs["target_ceiling"]["device_ids"]
                  and (env["target"]["project_id"] is None or env["target"]["project_id"] in tbs["target_ceiling"]["project_ids"]),
                  "certificate_ceiling")
        if principal == "front_door":
            if authority == "operator_originated":
                w.require(source["class"] in {"imessage", "web"}
                          and facts.authenticated_delivery == (source["class"], source["event_id"]), "invalid_delivery")
            else:
                w.require(authority == "agent_delegated" and source["class"] == "front_door_agent", "invalid_identity")
        bounds = s.root_bounds(tbs)
        w.valid_at(bounds, now)
        w.within(interval, bounds)
        root = next(row for row in state["roots"] if row["key_id"] == tbs["issuer_root_key_id"])
        self._remote_root(root, now)

    @staticmethod
    def _verify_payload(capability: str, payload: bytes, facts: AdmissionFacts) -> None:
        if capability == "repo.merge":
            row = w.decode(payload)
            w.require(type(row) is dict and row.get("force") is False, "invalid_payload")
        if capability == "repo.force_push":
            row = w.exact(w.decode(payload), "ref expected_old new")
            ref = w.pattern(row["ref"], r"refs/[A-Za-z0-9_./-]+")
            w.require(not any(part.startswith(".") or part.endswith((".lock", ".")) or not part for part in ref.split("/"))
                      and ".." not in ref, "invalid_payload")
            oids = tuple(w.pattern(row[key], r"(?:[0-9a-f]{40}|[0-9a-f]{64})") for key in ("expected_old", "new"))
            w.require(facts.resolved_force_push == (ref, *oids), "invalid_payload")

    def _reconcile_expired(self, store, state, now, *, offline=False, requested=None, relay_retry=None):
        from ..relay.authority import prove_effects
        from . import session

        expired = [row for row in state.index.pending if w.timestamp(row["attempt_deadline"]) <= now]
        active = state["active_policy"]
        tbs = active["tbs"] if active else None
        pending_sessions = [row for row in expired if row["capability"] == "session.create"]
        known = s.suspect_effects(store.fd)
        digests = state.index.sessions.keys() if not self._startup_proved else known | ({requested} if requested is not None else set())
        accepted = [row for digest in digests if (row := state.index.sessions.get(digest)) is not None
                    and row["state"] == "accepted"]
        proofs = pending_sessions + accepted
        failures = session.prove_effects(store.manager, proofs, tbs)
        failures += prove_effects(self.home, store.epoch, state)
        s.observe_mismatches(store.fd, failures)
        resumable = (relay_retry is not None and len(failures) == 1
                     and failures[0]["reason"] == "effect_missing"
                     and failures[0]["operation_key_digest"] == s.operation_key(relay_retry))
        w.require(not failures or resumable, "invalid_session_reservation")
        if resumable:
            return
        self._startup_proved = True
        if offline:
            return
        for row in expired:
            if row["capability"] == "session.create":
                session.reconcile(store.manager, store, state, row, now, tbs)
            else:
                _terminalize(state, row, now, None)
                store.commit(state, w.ts(now))

    def reconcile(self) -> None:
        """Prove expired claims without trusting retry input."""
        from . import session

        with self._transaction() as store:
            state = store.read()
            if state is not None:
                self._reconcile_expired(store, state, self._now())
                for row in state.index.sessions.values():
                    if row["state"] == "accepted":
                        session.resume_accepted(store.manager, row)

    def admit(self, envelope, payload: bytes, target: AuthorityTarget, facts: AdmissionFacts,
              *, capability: str | None = None, effect: AdmissionEffect | None = None,
              execution_recheck: bool = False) -> Admission:
        from ..orchestrator_launcher.custody import enabled as control_enabled
        from ..relay.authority import is_relay_control_effect, is_relay_effect
        from . import session

        signed = w.signed("envelope", envelope)
        env = signed["tbs"]
        cap = env["capability"]
        w.require(cap not in w.ROOT_ONLY or verify(self.home).writer_epoch < ROOT_AUTHORIZATION_EPOCH,
                  "root_effect_owner_unavailable")
        mid = s.relay_id(env)
        control = is_relay_control_effect(effect)
        relay = is_relay_effect(effect) or control
        w.require((mid is not None) == relay, "reserved_operation")
        if relay:
            w.require(effect.record["id"] == mid and not execution_recheck, "target_mismatch")
            # A relay carrier does not prove active operator delivery, even
            # when the envelope itself was signed by a trusted front door.
            w.require((env["principal"], env["authority"]) == ("front_door", "agent_delegated"), "invalid_delivery")
        w.require(capability is None or capability == cap, "capability_mismatch")
        if control:
            effect.require_binding(capability=cap, target=target, payload=payload)
        elif effect is not None:
            w.require((cap, effect.kind) in {("work.request", "inbox"), ("attention.reply", "attention")},
                      "capability_mismatch")
        w.require(type(payload) is bytes and w.sha(payload) == env["payload_digest"], "payload_mismatch")
        w.require(asdict(target) == env["target"], "target_mismatch")
        self._verify_payload(cap, payload, facts)
        with self._transaction() as store:
            w.require(cap not in w.ROOT_ONLY or store.epoch < ROOT_AUTHORIZATION_EPOCH,
                      "root_effect_owner_unavailable")
            w.require(env["principal"] != "operator" or store.epoch < ROOT_AUTHORIZATION_EPOCH, "invalid_identity")
            state, now = self._existing(store), self._now()
            row = _lookup(state, env["issuer_key_id"], env["operation_id"])
            w.require(not relay or store.epoch >= RELAY_EFFECT_EPOCH, "feature_disabled")
            w.require(not control or control_enabled(store.epoch), "feature_disabled")
            if relay:
                w.require(state.index.relay.get(mid) is row, "operation_conflict")
            binding = {"capability": cap, "target_digest": w.object_digest("target", env["target"]),
                       "envelope_digest": w.object_digest("envelope", env), "payload_digest": env["payload_digest"],
                       "session_operation_digest": None, "preparation_digest": None}
            if row is not None:
                w.require(all(row[key] == value for key, value in binding.items() if value is not None), "operation_conflict")
            if relay and row is not None:
                w.require(row["effect_digest"] == effect.digest, "operation_conflict")
            if store.epoch >= RELAY_EFFECT_EPOCH:
                binding["effect_digest"] = effect.digest if relay else None
            self._reconcile_expired(store, state, now, requested=row["session_operation_digest"] if row else None,
                                    relay_retry=row if relay else None)
            w.require(not relay or row is not None or not effect.expired, "expired_delivery")
            policy = self._active(state)
            if execution_recheck:
                w.require(row is not None and row["effect"] == {"kind": "admission", "id": row["receipt_id"]},
                          "operation_conflict")
                w.require((env["policy_id"], env["policy_revision"]) == (policy["policy_id"], policy["revision"]), "policy_mismatch")
                self._verify_envelope(state, signed, facts, now, historical=False)
                w.valid_at(w.interval(policy["issued_at"], policy["expires_at"]), now)
                w.require(_decision(env, policy, facts)[0] == "permit", "policy_denied")
                return replace(_result(state, row), duplicate=True)
            validation_time = w.timestamp(row["claimed_at"]) if row is not None else now
            self._verify_envelope(state, signed, facts, validation_time, historical=row is not None)
            if row is not None:
                if row["state"] != "denied":
                    w.require(not facts.denied, "policy_denied")
                if cap == "session.create":
                    return session.retry(self, store, state, row, env, payload, facts.session, now)
                if row["state"] == "denied":
                    return replace(_result(state, row), duplicate=True)
                return self._finish_admission(store, state, row, effect, duplicate=True)
            w.require((env["policy_id"], env["policy_revision"]) == (policy["policy_id"], policy["revision"]), "policy_mismatch")
            w.valid_at(w.interval(policy["issued_at"], policy["expires_at"]), now)
            self._remote_root(s.active_root(state, "recovery_root"), now)
            decision = _decision(env, policy, facts)
            if cap in w.ASSIGNMENTS and decision[0] == "permit" and sum(
                row["state"] != "denied" and row["assignment_day"] == now.date().isoformat() for row in state["replay"]
            ) >= policy["budgets"]["max_daily_assignments"]:
                decision = "deny", "assignment_limit"
            if cap == "session.create":
                return session.claim(self, store, state, env, payload, facts.session, binding, decision, now, policy)
            budget = facts.budget._authority_snapshot() if cap in w.ASSIGNMENTS and facts.budget else nullcontext(None)
            with budget as snapshot:
                if cap in w.ASSIGNMENTS and decision[0] == "permit":
                    if snapshot is None or snapshot.total is None or snapshot.utc_day is None:
                        decision = "deny", "budget_counter_unavailable"
                    elif (snapshot.total.used.tokens >= min(snapshot.total.limits.tokens, policy["budgets"]["max_tree_observed_tokens"])
                          or snapshot.utc_day.used.tokens >= min(snapshot.utc_day.limits.tokens, policy["budgets"]["max_daily_observed_tokens"])):
                        decision = "deny", "budget_exhausted"
                if (cap == "attention.reply" and decision[0] == "permit"
                        and (env["principal"], env["authority"]) not in {
                            ("front_door", "operator_originated"), ("operator", "operator"),
                        }):
                    decision = "deny", "policy_denied"
                reservation = ({"kind": "admission", "id": s.operation_key(env)}
                               if decision[0] == "permit" and effect is None else None)
                row = _claim(state, env, binding, now, decision, effect=reservation, track_tap=store.epoch >= STATUS_FACTS_EPOCH)
                if effect is None or decision[0] != "permit":
                    store.commit(state, w.ts(now))
                    return _result(state, row)
                return self._finish_admission(store, state, row, effect, duplicate=False)

    def _finish_admission(self, store, state, row, owner, *, duplicate):
        admission = replace(_result(state, row), duplicate=duplicate)
        if owner is None:
            w.require(row["effect"] == {"kind": "admission", "id": row["receipt_id"]}, "operation_conflict")
            return admission
        reservation = {"kind": owner.kind, "id": owner.effect_id(row["receipt_id"])}
        if row["state"] == "accepted":
            w.require(row["effect"] == reservation, "operation_conflict")
        if owner.kind == "control":
            now = self._now()
            if row["state"] == "pending":
                w.require(now < w.timestamp(row["attempt_deadline"]), "claim_expired")
            accepted_at = row["accepted_at"] or w.ts(now)
            with owner.prepare_control(store, state, row, accepted_at=accepted_at, now=now) as publish:
                if row["state"] == "pending":
                    _terminalize(state, row, now, reservation)
                    store.commit(state, accepted_at)
                publish()
            return replace(admission, effect=reservation)
        if row.get("effect_digest") and row["state"] == "pending" and not duplicate:
            store.commit(state, row["claimed_at"])
        with owner.prepare(admission) as finalize:
            if row["state"] == "pending":
                if not duplicate and not row.get("effect_digest"):
                    store.commit(state, row["claimed_at"])
                now = self._now()
                w.require(now < w.timestamp(row["attempt_deadline"]), "claim_expired")
                _terminalize(state, row, now, reservation)
                store.commit(state, w.ts(now))
            finalize()
        if row.get("effect_digest"):
            proved = self._existing(store)
            w.require(_lookup(proved, row["issuer_key_id"], row["operation_id"]) == row
                      and _receipt(proved, row) == _receipt(state, row), "effect_conflict")
            self._reconcile_expired(store, proved, self._now(), offline=True)
        return replace(admission, effect=reservation)
