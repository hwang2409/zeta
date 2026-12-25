"""Root-only execution belongs to a registered, durable domain operation.

The production registry holds only the device-join owner. Tool approval,
storage advance, and ordinary signed envelopes cannot obtain an owner or execute
through this module. From epoch 31 every row carries the coordinator's
immutable receipt snapshot once authorized and its consumed snapshot from the
consume commit (a lost-result presentation: from the owner's completion).
"""

from __future__ import annotations

import copy
import secrets
import sys
import threading
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from hmac import compare_digest
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from ..storage_format import ACCEPTED_KEY_SETS, StorageFeature, feature_enabled
from . import join_facts as join
from . import root_authorization as proof
from . import wire as w

WINDOW = timedelta(minutes=5)
LIMIT = 256
_BOUND = "operation_id target_digest payload_digest effect_kind effect_id confirmation_facts"
_BINDING = _BOUND + " effect_digest capability"
_TBS = ("version challenge_id challenge_nonce created_at expires_at root_key_id authority_security_digest "
        "policy_id policy_revision " + _BINDING)
_ROWS = {1: ACCEPTED_KEY_SETS["mesh.root_authorization.v1"], 2: ACCEPTED_KEY_SETS["mesh.root_authorization.v2"]}
_RECEIPT = ("version receipt_id challenge_id capability operation_id target_digest payload_digest effect_kind effect_id "
            "effect_digest confirmation_facts root_key_id policy_id policy_revision authorization_expires_at "
            "authorized_at verification_kind authenticator_counter root_proof_digest reason result consumed_at "
            "owner_result_digest")
_RECEIPT_TBS = ("challenge_id", "capability", "operation_id", "target_digest", "payload_digest", "effect_kind",
                "effect_id", "effect_digest", "confirmation_facts", "root_key_id", "policy_id", "policy_revision")
_TERMINAL = {"complete", "canceled", "canceled_after_authorization", "expired", "security_invalidated"}
_CONSUMED = {"consumed", "complete"}
_AUTHORIZED = _CONSUMED | {"authorized", "canceled_after_authorization"}
_PERMISSIONS = {"accessibility", "automation", "camera", "full_disk_access", "location", "microphone",
                "notifications", "screen_recording"}


def digest_effect(binding: dict) -> str:
    return w.sha(b"zeta.mesh.root-effect.v1\0" + w.canonical({name: binding[name] for name in _BOUND.split()}))


def _commit(value):
    return w.pattern(value, r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def _credential(value):
    kind = w.enum(value.get("kind") if type(value) is dict else None,
                  {"provider_oauth", "api_credential", "os_permission", "passkey_enrollment"})
    if kind in {"provider_oauth", "api_credential"}:
        key = "account_slot" if kind == "provider_oauth" else "credential_slot"
        w.exact(value, "kind provider scopes " + key)
        w.enum(value["provider"], {"anthropic", "codex"})
        w.oid(value[key])
        w.sequence(value["scopes"], lambda scope: w.pattern(scope, r"[a-z0-9][a-z0-9._:/-]{0,127}"), 32, minimum=1)
    elif kind == "os_permission":
        w.exact(value, "kind target_device_id bundle_id permissions")
        w.device(value["target_device_id"])
        bundle = w.pattern(value["bundle_id"], r"[A-Za-z0-9.-]{3,255}")
        segments = bundle.split(".")
        w.require(len(segments) >= 2)
        for segment in segments:
            w.pattern(segment, r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?")
        w.sequence(value["permissions"], lambda item: w.enum(item, _PERMISSIONS), 8, minimum=1)
    else:
        w.exact(value, "kind target_device_id rp_id purpose")
        w.device(value["target_device_id"])
        proof.rp_id(value["rp_id"])
        w.enum(value["purpose"], {"account_login", "device_join", "operator_root"})


def confirmation_facts(cap: str, value: dict) -> None:
    w.require(type(value) is dict and cap in w.ROOT_ONLY and value.get("kind") == cap)
    if cap == "deploy.production":
        w.exact(value, "kind environment revision rollback")
        w.oid(value["environment"])
        w.oid(value["revision"])
        rollback = w.exact(value["rollback"], "mode revision")
        if w.enum(rollback["mode"], {"revision", "unavailable"}) == "revision":
            w.oid(rollback["revision"])
        else:
            w.require(rollback["revision"] is None)
    elif cap == "storage.advance":
        w.exact(value, "kind homes from_epoch to_epoch")
        w.require(w.integer(value["to_epoch"], 1) > w.integer(value["from_epoch"]))

        def home(row):
            w.exact(row, "device_id home_id")
            return w.device(row["device_id"]), w.oid(row["home_id"])

        w.sequence(value["homes"], home, 32, minimum=1, order=home)
    elif cap == "data.delete":
        w.exact(value, "kind count resource")
        resource = w.exact(value["resource"], "kind id")
        w.oid(resource["kind"])
        w.oid(resource["id"])
        w.integer(value["count"], 1)
    elif cap == "repo.force_push":
        w.exact(value, "kind repo ref old new")
        w.oid(value["repo"])
        ref = w.pattern(value["ref"], r"refs/heads/[A-Za-z0-9_./-]{1,117}")
        w.require(".." not in ref and all(segment and not segment.startswith(".") and not segment.endswith(".lock")
                                         for segment in ref.split("/")) and not ref.endswith("."))
        w.require(_commit(value["old"]) != _commit(value["new"]))
    elif cap == "spend.raise":
        w.exact(value, "kind vendor amount")
        w.oid(value["vendor"])
        amount = w.exact(value["amount"], "currency minor_units")
        w.pattern(amount["currency"], r"[A-Z]{3}")
        w.integer(amount["minor_units"], 1)
    elif cap == "feature.first_port":
        w.exact(value, "kind revision")
        _commit(value["revision"])
    elif cap in join.JOIN_CAPABILITIES:
        join.confirmation_facts(cap, value)
    else:
        w.exact(value, "kind grant")
        _credential(value["grant"])


def validate_binding(row):
    capability = w.enum(row["capability"], w.ROOT_ONLY)
    for key in ("operation_id", "effect_kind", "effect_id"):
        w.oid(row[key])
    for key in ("target_digest", "payload_digest"):
        w.digest(row[key])
    confirmation_facts(capability, row["confirmation_facts"])
    if capability in join.JOIN_CAPABILITIES:
        join.binding(row)
    w.require(digest_effect(row) == row["effect_digest"], "effect_mismatch")


def _challenge_id(value):
    return w.pattern(value, r"[0-9a-f]{32}")


def _receipt_id(tbs):
    return w.sha(b"zeta.mesh.root-receipt.v1\0" + w.canonical(tbs))


def immutable_receipt(row) -> dict:
    """The receipt snapshot fixed by proof acceptance; `consumed_at` and the owner result stay null."""
    tbs = row["challenge_tbs"]
    receipt = {key: tbs[key] for key in _RECEIPT_TBS}
    capability = tbs["capability"]
    expiry = join.receipt_expiry(capability, tbs) if capability in join.JOIN_CAPABILITIES else tbs["expires_at"]
    receipt.update(version=1, receipt_id=_receipt_id(tbs), authorization_expires_at=expiry,
                   authorized_at=row["authorized_at"], verification_kind=row["verification_kind"],
                   authenticator_counter=row["authenticator_counter"], root_proof_digest=row["root_proof_digest"],
                   reason="root_presence", result="permit", consumed_at=None, owner_result_digest=None)
    return receipt


def _presentation(row) -> bool:
    return row["challenge_tbs"]["capability"] == join.PRESENT


def consumed_receipt(row) -> dict:
    """The immutable snapshot plus the consume time; only a presentation also binds the owner result."""
    result = row["effect_result_digest"] if _presentation(row) else None
    return {**immutable_receipt(row), "consumed_at": row["consumed_at"], "owner_result_digest": result}


def consumed_receipt_digest(receipt: dict) -> str:
    return w.sha(b"zeta.mesh.root-consumed-receipt.v1\0" + w.canonical(receipt))


@dataclass(frozen=True, slots=True)
class Transition:
    """One consumed root effect: both receipt snapshots and the owner's deterministic result."""

    immutable_receipt: dict
    consumed_receipt: dict
    result: dict


def _snapshots(row, version) -> None:
    if version == 1:
        return
    authorized = row["authorized_at"] is not None
    for snapshot in (row["immutable_receipt"], row["consumed_receipt"]):
        w.require(snapshot is None or w.exact(snapshot, _RECEIPT) is snapshot)
    w.require(row["immutable_receipt"] == (immutable_receipt(row) if authorized else None), "effect_mismatch")
    consumed = row["state"] == "complete" if _presentation(row) else row["state"] in _CONSUMED
    w.require(row["consumed_receipt"] == (consumed_receipt(row) if consumed else None), "effect_mismatch")


def validate_rows(rows, roots, *, receipts: bool = False) -> None:
    w.require(type(rows) is list and len(rows) <= LIMIT, "root_authorization_capacity")
    version = 2 if receipts else 1
    order, ids, bindings = [], set(), set()
    for row in rows:
        w.require(type(row) is dict and row.keys() == _ROWS[version])
        # A v2 row holds the 8-KiB TBS plus two receipt snapshots of it.
        w.require(len(w.canonical(row)) <= (16 if version == 1 else 32) << 10 and w.integer(row["version"]) == version)
        tbs = w.exact(row["challenge_tbs"], _TBS)
        w.require(len(w.canonical(tbs)) <= 8 << 10 and w.integer(tbs["version"]) == 1)
        cid = _challenge_id(row["challenge_id"])
        w.require(cid == tbs["challenge_id"] and cid not in ids)
        ids.add(cid)
        w.integer(row["challenge_revision"], 1)
        w.binary(tbs["challenge_nonce"], 32)
        validate_binding(tbs)
        binding = (tbs["capability"], tbs["effect_kind"], tbs["effect_id"], tbs["operation_id"])
        w.require(binding not in bindings)
        bindings.add(binding)
        start, end = w.interval(tbs["created_at"], tbs["expires_at"])
        w.require(end == start + WINDOW and tbs["root_key_id"] in roots)
        w.digest(tbs["authority_security_digest"])
        w.oid(tbs["policy_id"])
        w.integer(tbs["policy_revision"], 1)
        order.append((tbs["created_at"], cid))
        state = w.enum(row["state"], _TERMINAL | _AUTHORIZED | {"preparing", "pending", "effect_mismatch"})
        authorized = row["authorized_at"] is not None
        w.require(authorized == (state in _AUTHORIZED or (state in {"expired", "security_invalidated", "effect_mismatch"}
                                                           and authorized)))
        if authorized:
            w.require(start <= w.timestamp(row["authorized_at"]) < end and row["receipt_id"] == _receipt_id(tbs))
            w.digest(row["root_proof_digest"])
            kind = w.enum(row["verification_kind"], {"webauthn", "secure_enclave", "memory_test"})
            if kind == "webauthn":
                w.require(w.integer(row["authenticator_counter"]) < 2**32)
            else:
                w.require(row["authenticator_counter"] is None)
        else:
            w.require(row["receipt_id"] is row["root_proof_digest"] is row["verification_kind"]
                      is row["authenticator_counter"] is None)
        if row["handoff_secret_digest"] is not None:
            w.require(state in {"pending", "authorized"})
            w.digest(row["handoff_secret_digest"])
        for timestamp, required in (
            ("consumed_at", state in _CONSUMED),
            ("canceled_at", state in {"canceled", "canceled_after_authorization"}),
            ("invalidated_at", state in {"expired", "security_invalidated", "effect_mismatch"}),
        ):
            moment = row[timestamp]
            w.require((moment is not None) == required)
            if required:
                w.require(w.timestamp(moment) >= w.timestamp(row["authorized_at"] or tbs["created_at"]))
        if state == "complete":
            w.digest(row["effect_result_digest"])
        else:
            w.require(row["effect_result_digest"] is None)
        _snapshots(row, version)
    w.require(order == sorted(order))


class LockedReservation(Protocol):
    """The owner's existing locked durable record, never an effect callback."""

    def read(self) -> dict | None: ...
    def create(self, reservation: dict) -> None: ...
    def cas(self, expected_revision: int, **changes) -> None: ...


class RootEffectOwner(Protocol):
    def lock(self, challenge_id: str) -> AbstractContextManager[LockedReservation]: ...
    def recover(self, challenge_id: str) -> dict: ...


def four_field_target(intent: dict) -> str:
    """The slice-4 target digest: the closed four-field target under the target domain."""
    w.require("target_source" not in intent, "effect_mismatch")
    return w.object_digest("target", intent["target"])


@dataclass(frozen=True, slots=True)
class Registration:
    kind: str
    reopen: Callable[[Path], RootEffectOwner]
    # Pure and deterministic over the owner intent (or the owner row that stores it).
    target_digest: Callable[[dict], str]
    # Pure: closed-validates one owner result and returns its domain-separated digest.
    result_digest: Callable[[dict], str]


class RootEffectRegistry:
    """Closed by trusted code, never extended by requests or configuration."""

    def __init__(self, entries: Mapping[str, Registration]):
        w.require(all(capability in w.ROOT_ONLY and w.oid(row.kind) for capability, row in entries.items()))
        self._entries = MappingProxyType(dict(entries))

    def _entry(self, capability: str, effect_kind: str | None) -> Registration:
        registration = self._entries.get(capability)
        w.require(registration is not None and (effect_kind is None or registration.kind == effect_kind),
                  "root_effect_owner_unavailable")
        return registration

    def resolve(self, capability: str, effect_kind: str | None = None, *, home: Path) -> RootEffectOwner:
        return self._entry(capability, effect_kind).reopen(home)

    def target_digest(self, capability: str, effect_kind: str, intent: dict) -> str:
        try:
            return w.digest(self._entry(capability, effect_kind).target_digest(intent))
        except (KeyError, TypeError, AttributeError):
            raise w.AuthorityRefusal("effect_mismatch") from None

    def result_digest(self, capability: str, effect_kind: str, result: dict) -> str:
        try:
            return w.digest(self._entry(capability, effect_kind).result_digest(result))
        except (KeyError, TypeError, AttributeError):
            raise w.AuthorityRefusal("effect_mismatch") from None


def _join_owner(home: Path) -> RootEffectOwner:
    from .join_owner import DeviceJoinOwner

    return DeviceJoinOwner.production(home)


PRODUCTION_OWNERS = RootEffectRegistry({
    join.JOIN: Registration(join.EFFECT_KINDS[join.JOIN], _join_owner, join.join_target_digest,
                            join.join_result_digest),
})


def _handoff(raw):
    return w.sha(b"zeta.mesh.root-handoff.v1\0" + raw)


def _advance(row, state, **changes):
    row.update(state=state, challenge_revision=row["challenge_revision"] + 1, **changes)


def _consume(row, consumed_at):
    _advance(row, "consumed", consumed_at=consumed_at, handoff_secret_digest=None)
    if not _presentation(row):
        # The receipt that admits an owner effect exists before the owner runs.
        row["consumed_receipt"] = consumed_receipt(row)


def _complete(row, digest):
    _advance(row, "complete", effect_result_digest=digest)
    if _presentation(row):
        row["consumed_receipt"] = consumed_receipt(row)


def _authority_security(state):
    from .store import security_head

    return security_head(state).digest


def _head(state, tbs):
    from .store import active_root

    return (tbs["authority_security_digest"] == _authority_security(state)
            and tbs["root_key_id"] == active_root(state, "operator_root")["key_id"]
            and state["active_policy"] is not None
            and (tbs["policy_id"], tbs["policy_revision"]) == (state["active_policy"]["tbs"]["policy_id"],
                                                               state["policy_head"]["revision"]))


def available(rows):
    return {"availability": "available", "rows": rows}


def unavailable():
    return {"availability": "unavailable", "code": "authority_unavailable"}


def _safe(row, owner_row):
    tbs = row["challenge_tbs"]
    target = owner_row["target"]
    return {**{key: row[key] for key in ("challenge_id", "challenge_revision", "state", "receipt_id")},
            **{key: tbs[key] for key in ("capability", "confirmation_facts", "expires_at")},
            "device_id": target["device_id"], "project_id": target["project_id"]}


def _binding(tbs, owner_row, registry):
    w.require(type(owner_row) is dict and owner_row.get("version") == 1, "effect_mismatch")
    # Domain owners may store extra fields. Validate only the shared projection.
    try:
        shared = {key: owner_row[key] for key in ("challenge_id " + _BINDING).split()}
        target, revision, _state = owner_row["target"], owner_row["owner_revision"], owner_row["state"]
    except KeyError:
        raise w.AuthorityRefusal("effect_mismatch") from None
    validate_binding(shared)
    w.require(all(tbs[key] == value for key, value in shared.items()), "effect_mismatch")
    w.target(target, tbs["capability"])
    w.require(registry.target_digest(tbs["capability"], tbs["effect_kind"], owner_row) == tbs["target_digest"],
              "effect_mismatch")
    w.integer(revision, 1)


class RootEffectCoordinator:
    """Blocking authority → owner transactions. Adapters may run only outside locks."""

    def __init__(self, transaction, clock, registry=PRODUCTION_OWNERS, *, home: Path):
        self._transaction = transaction
        self._home = home
        self._clock = clock
        self._registry = registry
        self._serial = threading.RLock()
        self._unavailable = False
        self._reconciler = None
        self._event_sinks = set()

    def subscribe(self, sink):
        # Sinks only enqueue safe hints; they must not block or reenter authority.
        with self._serial:
            self._event_sinks.add(sink)

        def close():
            with self._serial:
                self._event_sinks.discard(sink)

        return close

    def _emit(self, kind, data):
        for sink in self._event_sinks:
            sink(kind, copy.deepcopy(data))

    def _row_event(self, row, saved, *, required=False):
        if self._unavailable:
            return
        safe = _safe(row, saved)
        keys = "challenge_id capability device_id project_id confirmation_facts state"
        keys += " expires_at" if required else " receipt_id"
        self._emit("root_authorization_required" if required else "root_authorization_changed",
                   {key: safe[key] for key in keys.split()})

    def _schedule_repair(self):
        if not self._unavailable:
            self._unavailable = True
            self._emit("root_authorization_availability_changed", unavailable())
        if self._reconciler is None:
            self._reconciler = threading.Thread(target=self._repair_background, daemon=True,
                                                name="root-effect-reconcile")
            self._reconciler.start()

    def _repair_background(self):
        delay = 0.1
        while True:
            threading.Event().wait(delay)
            with self._serial:
                try:
                    self._reconcile()
                except OSError:
                    delay = min(delay * 2, 5)
                    continue
                except w.AuthorityRefusal:
                    # A divergent owner is quarantined, not healed by guessing.
                    self._reconciler = None
                    return
                self._unavailable = False
                self._emit("root_authorization_availability_changed", {"availability": "available", "code": None})
                self._reconciler = None
                return

    @contextmanager
    def _mutate(self):
        with self._serial:
            w.require(not self._unavailable, "authority_unavailable")
            try:
                self._reconcile()
                with self._transaction() as tx:
                    state = tx.read()
                    w.require(state is not None and state["version"] == 2, "setup_required")
                    yield tx, state, self._clock()
            except OSError:
                self._schedule_repair()
                raise w.AuthorityRefusal("authority_unavailable") from None

    def _reconcile(self):
        recover, changed = [], []
        with self._transaction() as tx:
            state = tx.read()
            if state is None or state["version"] != 2:
                return
            stamp = w.ts(now := self._clock())
            for row in sorted(state["root_authorizations"], key=lambda item: (
                    item["challenge_tbs"]["effect_kind"], item["challenge_id"])):
                tbs = row["challenge_tbs"]
                cid = row["challenge_id"]
                owner = self._registry.resolve(tbs["capability"], tbs["effect_kind"], home=self._home)
                with owner.lock(cid) as reservation:
                    saved = reservation.read()
                    if saved is None and row["state"] == "preparing":
                        state["root_authorizations"].remove(row)
                        tx.commit(state, stamp)
                        continue
                    _binding(tbs, saved, self._registry)
                    status, owner_status = row["state"], saved["state"]
                    owner_revision = saved["owner_revision"]
                    if owner_status in {"authorized", "consuming", "complete", "canceled_after_authorization"}:
                        w.require(saved.get("receipt_id") == row["receipt_id"] is not None, "effect_mismatch")
                    if status == "preparing" and owner_status in {"preparing", "awaiting_authorization"}:
                        if owner_status == "preparing":
                            reservation.cas(owner_revision, state="awaiting_authorization")
                        _advance(row, "pending")
                        tx.commit(state, stamp)
                    elif status == "authorized" and owner_status == "awaiting_authorization":
                        w.require(_head(state, tbs), "effect_mismatch")
                        reservation.cas(owner_revision, state="authorized", receipt_id=row["receipt_id"])
                    elif status == "authorized" and owner_status == "consuming":
                        _consume(row, saved["consumed_at"])
                        tx.commit(state, stamp)
                        recover.append((owner, cid))
                    elif (status, owner_status) in {("pending", "canceled"),
                                                    ("authorized", "canceled_after_authorization")}:
                        _advance(row, owner_status, canceled_at=saved["canceled_at"], handoff_secret_digest=None)
                        tx.commit(state, stamp)
                    elif status == "consumed" and owner_status == "consuming":
                        recover.append((owner, cid))
                    elif status == "consumed" and owner_status == "complete":
                        _complete(row, w.digest(saved["result_digest"]))
                        tx.commit(state, stamp)
                    else:
                        w.require((status, owner_status) in {
                            ("pending", "awaiting_authorization"), ("authorized", "authorized"),
                            ("complete", "complete"), ("canceled", "canceled"),
                            ("canceled_after_authorization", "canceled_after_authorization"),
                            ("expired", "awaiting_authorization"), ("expired", "authorized"),
                            ("security_invalidated", "awaiting_authorization"), ("security_invalidated", "authorized"),
                        }, "effect_mismatch")
                    if row["state"] in {"pending", "authorized"}:
                        stale = not _head(state, tbs)
                        if stale or now >= w.timestamp(tbs["expires_at"]):
                            _advance(row, "security_invalidated" if stale else "expired", invalidated_at=stamp,
                                     handoff_secret_digest=None)
                            tx.commit(state, stamp)
                    elif row["state"] in _TERMINAL and now - w.timestamp(tbs["created_at"]) >= timedelta(days=31):
                        state["root_authorizations"].remove(row)
                        tx.commit(state, stamp)
                    if row in state["root_authorizations"] and row["state"] != status and (owner, cid) not in recover:
                        changed.append((row, saved, row["state"] == "pending"))
        for owner, cid in recover:
            self._finish(owner, cid)
        for row, saved, required in changed:
            self._row_event(row, saved, required=required)

    def reserve(self, capability: str, owner_intent: dict) -> dict:
        """Trusted domain callers only. A missing registration is a pure refusal."""
        owner = self._registry.resolve(capability, home=self._home)
        intent = w.decode(owner_intent)
        # Only an owner whose target digest is over a complete signed object carries that object.
        keys = _BOUND.replace("target_digest", "target") + (" target_source" if "target_source" in intent else "")
        intent = w.exact(intent, keys)
        w.target(intent["target"], capability)
        confirmation_facts(capability, intent["confirmation_facts"])
        digest = self._registry.target_digest(capability, intent["effect_kind"], intent)
        source = {key: intent.pop(key) for key in ("target", "target_source") if key in intent}
        binding = {**intent, "target_digest": digest, "capability": capability}
        binding["effect_digest"] = digest_effect(binding)
        validate_binding(binding)
        from .store import active_root

        with self._mutate() as (tx, state, now):
            w.require(feature_enabled(tx.epoch, StorageFeature.MESH_DEVICE_JOIN), "feature_disabled")
            rows = state["root_authorizations"]
            for row in rows:
                tbs = row["challenge_tbs"]
                if (tbs["capability"], tbs["operation_id"], tbs["effect_kind"]) == (
                        capability, binding["operation_id"], binding["effect_kind"]):
                    w.require(all(tbs[key] == value for key, value in binding.items()), "operation_conflict")
                    with owner.lock(row["challenge_id"]) as reservation:
                        return _safe(row, reservation.read())
            if capability in join.JOIN_CAPABILITIES:
                # A signed authorization from the future is refused before any row or gesture.
                if capability == join.JOIN:
                    w.require(join.not_before(source["target_source"]) <= now, "authorization_not_yet_valid")
                # The coordinator's whole five-minute window must fit inside the signed bound.
                w.require(now + WINDOW <= join.deadline(capability, binding["confirmation_facts"]),
                          "authorization_expired")
            w.require(len(rows) < LIMIT, "root_authorization_capacity")
            policy = state["active_policy"]
            w.require(policy is not None, "policy_required")
            w.valid_at(w.interval(policy["tbs"]["issued_at"], policy["tbs"]["expires_at"]), now)
            cid, stamp = secrets.token_hex(16), w.ts(now)
            root = active_root(state, "operator_root")
            w.valid_at(w.interval(root["not_before"], root["not_after"]), now)
            tbs = {**binding, "version": 1, "challenge_id": cid, "challenge_nonce": proof.b64(secrets.token_bytes(32)),
                   "created_at": stamp, "expires_at": w.ts(now + WINDOW), "root_key_id": root["key_id"],
                   "authority_security_digest": _authority_security(state), "policy_id": policy["tbs"]["policy_id"],
                   "policy_revision": policy["tbs"]["revision"]}
            row = dict.fromkeys(_ROWS[2])
            row.update(version=2, challenge_id=cid, challenge_revision=1, challenge_tbs=tbs, state="preparing")
            reserved = {**binding, "version": 1, "challenge_id": cid, **source, "owner_revision": 1,
                        "state": "awaiting_authorization"}
            with owner.lock(cid) as reservation:
                w.require(reservation.read() is None, "operation_conflict")
                rows.append(row)
                rows.sort(key=lambda current: (current["challenge_tbs"]["created_at"], current["challenge_id"]))
                tx.commit(state, stamp)
                reservation.create(reserved)
                _binding(tbs, reservation.read(), self._registry)
                _advance(row, "pending")
                tx.commit(state, stamp)
                self._row_event(row, reserved, required=True)
                return _safe(row, reserved)

    @contextmanager
    def _owner(self, state, cid):
        _challenge_id(cid)
        row = next((row for row in state["root_authorizations"] if row["challenge_id"] == cid), None)
        w.require(row is not None, "challenge_not_found")
        tbs = row["challenge_tbs"]
        owner = self._registry.resolve(tbs["capability"], tbs["effect_kind"], home=self._home)
        with owner.lock(cid) as reservation:
            saved = reservation.read()
            _binding(tbs, saved, self._registry)
            yield row, owner, reservation, saved

    @staticmethod
    def _current(state, row, now):
        tbs = row["challenge_tbs"]
        w.require(_head(state, tbs), "security_head_changed")
        w.require(w.timestamp(tbs["created_at"]) <= now < w.timestamp(tbs["expires_at"]), "challenge_expired")

    @staticmethod
    def _pending(row):
        refusal = {"expired": "challenge_expired", "security_invalidated": "security_head_changed",
                   "canceled": "authorization_canceled", "canceled_after_authorization": "authorization_canceled"}
        w.require(row["state"] == "pending", refusal.get(row["state"], "challenge_consumed"))

    @staticmethod
    def _revision(row, revision):
        w.require(row["challenge_revision"] == w.integer(revision, 1), "stale_revision")

    def list(self):
        return self._project()[0]

    def view(self, session_id, parent_session_id):
        local, parent = self._project(session_id, parent_session_id)
        return {"root_authorization": local, **({"parent_root_authorization": parent} if parent else {})}

    def _project(self, session_id=None, parent_session_id=None):
        try:
            with self._mutate() as (_, state, _now):
                rows, parent = [], []
                for item in state["root_authorizations"]:
                    with self._owner(state, item["challenge_id"]) as (row, _owner, _locked, saved):
                        target = saved["target"]["session_id"]
                        if parent_session_id is None or target == session_id:
                            rows.append(_safe(row, saved))
                        elif target is None or target == parent_session_id:
                            parent.append(_safe(row, saved))
                return available(rows), available(parent) if parent_session_id is not None else None
        except w.AuthorityRefusal:
            return unavailable(), None

    def begin(self, cid, revision):
        from .store import active_root

        with self._mutate() as (tx, state, now), self._owner(state, cid) as (row, _owner, _locked, saved):
            self._revision(row, revision)
            self._pending(row)
            self._current(state, row, now)
            root = active_root(state, "operator_root")["descriptor"]
            expected = proof.expectation("root_authorization", row["challenge_tbs"])
            options = proof.assertion_options(root, expected) if root["kind"] == "webauthn" else {"invoke_local": True}
            secret = secrets.token_bytes(32)
            _advance(row, "pending", handoff_secret_digest=_handoff(secret))
            tx.commit(state, w.ts(now))
            return {**_safe(row, saved), "public_options": options, "handoff_secret": proof.b64(secret)}

    def complete(self, cid, secret, supplied_proof, *, browser_only=False, invoke_local=False):
        from .store import active_root

        if not invoke_local:
            w.require(type(supplied_proof) is dict and len(supplied_proof) <= 10, "invalid_root_proof")
            w.require(all(type(value) in {int, str} and (type(value) is int or len(value) <= 5462)
                          for value in supplied_proof.values()), "invalid_root_proof")
            supplied_proof = w.decode(supplied_proof)
        handoff = _handoff(w.binary(secret, 32))
        with self._mutate() as (_tx, state, now), self._owner(state, cid) as (row, _owner, _locked, saved):
            w.require(compare_digest(handoff, row["handoff_secret_digest"] or ""), "wrong_challenge")
            before, version = copy.deepcopy(row), saved["owner_revision"]
            root = copy.deepcopy(active_root(state, "operator_root"))
            if invoke_local:
                w.require(root["descriptor"]["kind"] == "secure_enclave", "invalid_root_proof")
                if before["state"] != "authorized":
                    self._pending(before)
                    self._current(state, before, now)
            w.require(not browser_only or root["descriptor"]["kind"] == "webauthn", "invalid_root_proof")
        duplicate = before["state"] == "authorized"
        if invoke_local and not duplicate:
            w.require(sys.platform == "darwin", "platform_unsupported")
            from ._mac_secure_enclave import MacSecureEnclaveRootAdapter

            descriptor = root["descriptor"]
            supplied_proof = MacSecureEnclaveRootAdapter().sign(
                descriptor, proof.expectation("root_authorization", before["challenge_tbs"]))
        # An exact local retry has no client-supplied proof bytes. Recheck the
        # stored proof and the matching handoff under the owner locks below.
        if invoke_local and duplicate:
            proof_digest = before["root_proof_digest"]
        else:
            proof_digest = w.sha(w.canonical(supplied_proof))
        if duplicate and not invoke_local:
            w.require(before["root_proof_digest"] == proof_digest, "challenge_consumed")
        if not duplicate:
            self._pending(before)
            verified = proof.verify_root_proof(root["descriptor"], "root_authorization", before["challenge_tbs"],
                                               supplied_proof, now)
        with self._mutate() as (tx, state, now), self._owner(state, cid) as (row, _owner, locked, saved):
            if row["state"] == "authorized" and row["root_proof_digest"] == proof_digest:
                self._current(state, row, now)
                w.require(compare_digest(handoff, row["handoff_secret_digest"] or ""), "wrong_challenge")
                return {**_safe(row, saved), "duplicate": True}
            self._pending(row)
            self._current(state, row, now)
            w.require(not duplicate and row == before and saved["owner_revision"] == version
                      and _head(state, row["challenge_tbs"]), "stale_revision")
            tbs = row["challenge_tbs"]
            operator = active_root(state, "operator_root")
            # Reuse the verified evidence only against the same descriptor and
            # deadline. Counter application is part of the authority commit.
            evidence = proof.accept_verified(operator, verified)
            stamp = w.ts(now)
            receipt = _receipt_id(tbs)
            _advance(row, "authorized", receipt_id=receipt, root_proof_digest=evidence["proof_digest"],
                     verification_kind=evidence["verification_kind"], authenticator_counter=evidence["counter"],
                     authorized_at=stamp)
            # Proof acceptance and the immutable receipt snapshot are one atomic commit.
            row["immutable_receipt"] = immutable_receipt(row)
            tx.commit(state, stamp)
            locked.cas(version, state="authorized", receipt_id=receipt)
            self._row_event(row, saved)
            return {**_safe(row, saved), "duplicate": False}

    def cancel(self, cid, revision):
        with self._mutate() as (tx, state, now), self._owner(state, cid) as (row, _owner, locked, saved):
            w.require(row["state"] not in _CONSUMED, "too_late")
            if row["state"] in _TERMINAL:
                return {**_safe(row, saved), "duplicate": True}
            self._revision(row, revision)
            status = "canceled_after_authorization" if row["state"] == "authorized" else "canceled"
            stamp = w.ts(now)
            locked.cas(saved["owner_revision"], state=status, canceled_at=stamp)
            _advance(row, status, canceled_at=stamp, handoff_secret_digest=None)
            tx.commit(state, stamp)
            self._row_event(row, saved)
            return {**_safe(row, saved), "duplicate": False}

    def transition(self, capability, cid, expected_binding) -> Transition:
        """The only receipt consumption: the coordinator's own receipt, never caller receipt or proof bytes."""
        self._registry.resolve(capability, home=self._home)
        with self._mutate() as (tx, state, now), self._owner(state, cid) as (row, owner, locked, saved):
            tbs = row["challenge_tbs"]
            w.require(tbs["capability"] == capability
                      and expected_binding == {key: tbs[key] for key in _BINDING.split()}, "effect_mismatch")
            if row["state"] != "complete":
                if row["state"] != "authorized":
                    self._pending(row)
                    raise w.AuthorityRefusal("root_authorization_required")
                self._current(state, row, now)
                stamp = w.ts(now)
                attempt_key = w.sha(b"zeta.mesh.root-effect-attempt.v1\0" + w.canonical(
                    [tbs["effect_kind"], tbs["effect_id"], tbs["operation_id"]]))
                locked.cas(saved["owner_revision"], state="consuming", consumed_at=stamp, attempt_key=attempt_key)
                _consume(row, stamp)
                tx.commit(state, stamp)
        with self._serial:
            try:
                return self._finish(owner, cid)
            except OSError:
                self._schedule_repair()
                raise w.AuthorityRefusal("authority_unavailable") from None

    def _finish(self, owner, cid):
        result = owner.recover(cid)
        with self._transaction() as tx:
            state = tx.read()
            with self._owner(state, cid) as (row, _owner, _locked, saved):
                tbs = row["challenge_tbs"]
                digest = self._registry.result_digest(tbs["capability"], tbs["effect_kind"], result)
                w.require(saved["state"] == "complete" and saved["result_digest"] == digest, "effect_mismatch")
                if row["state"] == "consumed":
                    _complete(row, digest)
                    tx.commit(state, w.ts(self._clock()))
                    self._row_event(row, saved)
                else:
                    w.require(row["state"] == "complete" and row["effect_result_digest"] == digest, "effect_mismatch")
                return Transition(copy.deepcopy(row["immutable_receipt"]), copy.deepcopy(row["consumed_receipt"]),
                                  result)
