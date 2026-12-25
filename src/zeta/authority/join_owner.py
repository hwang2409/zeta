"""The authority-role `DeviceJoinOwner`: the root-effect owner of `device.join.authorize`.

It owns `mesh/device_joins.v1.json` under the join-owner flock, always taken
after the authority lock. The coordinator reaches it only through the slice-4
seam (`lock`, `read`, `create`, `cas`, `recover`). `bind_authorization` is the
one owner-internal entry that binds a join authorization J to its record.
"""

from __future__ import annotations

import copy
import fcntl
import os
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

from .._unix_permissions import Absent, private_dir
from ..core.session_files import atomic_publish_file, open_session_file
from ..storage_format import StorageFeature, feature_enabled
from . import join_facts as join
from . import join_records as jr
from . import store as s
from . import wire as w

# Integrity refusals latch the owner of a home in this process: no result, no retry by guessing.
_QUARANTINED: set[tuple[int, int]] = set()
_DRIFT = {"admission_head_changed": "head_changed", "admission_outside_validity": "authorization_expired"}
_RESERVED = ("version challenge_id capability operation_id target target_source target_digest payload_digest "
             "effect_kind effect_id confirmation_facts effect_digest owner_revision state")
# cas change set -> (new state, predecessor states)
_CHANGES = {
    frozenset({"state", "receipt_id"}): {"authorized": {"awaiting_authorization"}},
    frozenset({"state", "canceled_at"}): {"canceled": {"awaiting_authorization"},
                                          "canceled_after_authorization": {"authorized"}},
    frozenset({"state", "consumed_at", "attempt_key"}): {"consuming": {"authorized"}},
}


class _File:
    """One locked, closed-validated read of the owner file and its single atomic replace."""

    def __init__(self, mesh: int, identity: tuple[int, int], data: dict | None, now):
        self.mesh, self.identity, self.data, self.now = mesh, identity, data, now

    def record(self, *, challenge_id=None, operation_id=None) -> dict | None:
        rows = [] if self.data is None else self.data["joins"]
        if challenge_id is not None:
            found = [row for row in rows if (row["root_effect"] or {}).get("challenge_id") == challenge_id]
        else:
            found = [row for row in rows if row["operation_id"] == operation_id]
        return found[0] if found else None

    def replace(self, record: dict | None = None) -> None:
        if record is not None:
            record.update(revision=record["revision"] + 1, updated_at=w.ts(self.now))
        self.data.update(registry_revision=self.data["registry_revision"] + 1, updated_at=w.ts(self.now))
        jr.validate(self.data, self.now)
        raw = w.canonical(self.data)
        w.require(len(raw) <= jr.MAX_BYTES, "authority_capacity")
        atomic_publish_file(self.mesh, jr.FILE, raw)


class _Handle:
    """The coordinator's view of one challenge's projection inside the owner file."""

    def __init__(self, file: _File, challenge_id: str):
        self._file, self._cid = file, challenge_id

    def _record(self):
        return self._file.record(challenge_id=self._cid)

    def read(self) -> dict | None:
        record = self._record()
        if record is None:
            return None
        return {**copy.deepcopy(record["root_effect"]), "target_source": copy.deepcopy(record["authorization"])}

    def create(self, reservation: dict) -> None:
        try:
            self._create(reservation)
        except (w.AuthorityRefusal, KeyError, TypeError, AttributeError):
            # Nothing was written; the coordinator's `preparing` row is removed by reconcile.
            raise w.AuthorityRefusal("operation_conflict") from None

    def _create(self, reservation: dict) -> None:
        from .root_effects import digest_effect

        file, now = self._file, self._file.now
        w.require(self._record() is None and file.data is not None)
        intent = w.exact(copy.deepcopy(reservation), _RESERVED)
        w.require((intent["version"], intent["owner_revision"], intent["state"], intent["challenge_id"],
                   intent["capability"]) == (1, 1, "awaiting_authorization", self._cid, join.JOIN))
        matches = [row for row in file.data["joins"] if row["operation_id"] == intent["operation_id"]]
        w.require(len(matches) == 1)
        record = matches[0]
        authorization = record["authorization"]
        w.require(record["operation_kind"] == "join" and record["root_effect"] is None
                  and record["state"] == "keys_bound" and authorization is not None
                  and now < w.timestamp(record["expires_at"]))
        w.require(w.canonical(intent.pop("target_source")) == w.canonical(authorization))
        w.require(join.not_before(authorization) <= now, "authorization_not_yet_valid")
        w.require(intent["effect_id"] == authorization["join_authorization_id"] == join.join_authorization_id(authorization)
                  and intent["payload_digest"] == join.join_payload_digest(authorization)
                  and intent["target_digest"] == join.join_target_digest({**intent, "target_source": authorization})
                  and intent["effect_digest"] == digest_effect(intent))
        record["root_effect"] = {**intent, **dict.fromkeys(("receipt_id", "consumed_at", "attempt_key", "canceled_at",
                                                            "result_digest"))}
        record["state"] = "awaiting_root"
        file.replace(record)

    def cas(self, expected_revision: int, **changes) -> None:
        record = self._record()
        w.require(record is not None, "effect_mismatch")
        projection = record["root_effect"]
        rule = _CHANGES.get(frozenset(changes), {}).get(changes.get("state"))
        w.require(rule is not None and projection["state"] in rule
                  and projection["owner_revision"] == expected_revision, "effect_mismatch")
        if changes["state"] == "consuming":
            w.require(changes["attempt_key"] == jr.attempt_key(projection), "effect_mismatch")
        projection.update(changes, owner_revision=projection["owner_revision"] + 1)
        if changes["state"] in {"canceled", "canceled_after_authorization"}:
            record["state"] = "cancellation_pending"
        try:
            self._file.replace(record)
        except w.AuthorityRefusal:
            raise w.AuthorityRefusal("effect_mismatch") from None


class DeviceJoinOwner:
    """Blocking. `lock` runs inside the coordinator's authority transaction; `recover` takes authority itself."""

    def __init__(self, home: Path, *, transaction, clock, certificate_window: timedelta):
        self._home = Path(home)
        self._transaction = transaction
        self._clock = clock
        self._window = certificate_window

    @classmethod
    def production(cls, home: Path) -> DeviceJoinOwner:
        from .policy import AuthorityPolicy

        policy = AuthorityPolicy(home)
        return cls(home, transaction=policy._transaction, clock=policy._now,
                   certificate_window=policy._windows.peer_certificate)

    @contextmanager
    def _locked(self):
        s.require_lock()
        directory = private_dir(self._home, create=False)
        w.require(not isinstance(directory, Absent), "state_unavailable")
        with directory:
            mesh = os.open("mesh", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory.fd)
            try:
                info = os.fstat(mesh)
                s._qualify(info, directory=True)
                identity = (info.st_dev, info.st_ino)
                lock = open_session_file(mesh, jr.LOCK, os.O_RDWR | os.O_CREAT)
                try:
                    s._qualify(os.fstat(lock), directory=False)
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    w.require(os.path.samestat(os.fstat(lock), os.stat(jr.LOCK, dir_fd=mesh, follow_symlinks=False))
                              and identity not in _QUARANTINED, "state_unavailable")
                    now = self._clock()
                    try:
                        data = s.read_mesh_json(mesh, jr.FILE, jr.MAX_BYTES)
                        if data is not None:
                            jr.validate(data, now)
                    except (w.AuthorityRefusal, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
                        raise w.AuthorityRefusal("state_unavailable") from None
                    yield _File(mesh, identity, data, now)
                finally:
                    os.close(lock)
            finally:
                os.close(mesh)

    @contextmanager
    def lock(self, challenge_id: str):
        with self._locked() as file:
            yield _Handle(file, challenge_id)

    def bind_authorization(self, authorization: dict, certificate_tbs: dict) -> None:
        """Bind J and its certificate TBS to a `keys_bound` record; an exact retry writes nothing."""
        with self._transaction() as tx:
            state = tx.read()
            w.require(feature_enabled(tx.epoch, StorageFeature.MESH_DEVICE_JOIN) and state is not None, "feature_disabled")
            with self._locked() as file:
                authorization = join.authorization(w.decode(authorization))
                certificate_tbs = w.decode(certificate_tbs)
                facts = authorization["confirmation_facts"]
                record = file.record(operation_id="device-join:" + authorization["join_id"])
                w.require(record is not None and record["operation_kind"] == "join", "operation_conflict")
                if record["authorization"] is not None:
                    exact = (w.canonical([record["authorization"], record["device_certificate_tbs"]])
                             == w.canonical([authorization, certificate_tbs]))
                    w.require(exact, "operation_conflict")
                    return
                now = file.now
                w.require(record["state"] == "keys_bound" and now < w.timestamp(record["expires_at"]),
                          "operation_conflict")
                w.require(join.not_before(authorization) <= now, "authorization_not_yet_valid")
                w.require(facts["device_id"] not in file.data["enrolled"], "operation_conflict")
                self._require_tbs(state, authorization, certificate_tbs)
                w.require(self._head_failure(state, authorization) is None, "security_head_changed")
                record.update(authorization=authorization, authorization_digest=authorization["join_authorization_id"],
                              node_manifest_digest=authorization["node_manifest_digest"],
                              device_certificate_tbs=copy.deepcopy(certificate_tbs),
                              device_certificate_id=authorization["device_certificate_tbs_digest"],
                              **{name: authorization[name] for name in jr.HEAD})
                file.replace(record)

    def _require_tbs(self, state: dict, authorization: dict, tbs: object) -> None:
        """r24-H.1: the join certificate TBS is fully determined by J and the active root, or it is refused."""
        from . import root_authorization as r

        facts = authorization["confirmation_facts"]
        try:
            r.validate_tbs("certificate", tbs)
        except w.AuthorityRefusal:
            raise w.AuthorityRefusal("effect_mismatch") from None
        root = s.active_root(state, "operator_root")
        start = w.timestamp(authorization["created_at"])
        limit = start + self._window
        _, root_end = s.root_bounds(root)
        w.require(w.object_digest("certificate", tbs) == authorization["device_certificate_tbs_digest"]
                  and (tbs["version"], tbs["kind"], tbs["principal"]) == (1, "device", "device")
                  and tbs["subject_key_id"] == facts["device_subject_key_id"]
                  and tbs["capability_ceiling"] == facts["certificate_capabilities"]
                  and tbs["target_ceiling"] == {"device_ids": [facts["device_id"]],
                                                "project_ids": facts["manifest_project_ids"]}
                  and tbs["not_before"] == authorization["created_at"]
                  and w.timestamp(tbs["not_after"]) <= (limit if root_end is None else min(limit, root_end))
                  and tbs["issuer_root_key_id"] == authorization["operator_root_key_id"] == root["key_id"],
                  "effect_mismatch")

    @staticmethod
    def _head_failure(state: dict, authorization: dict) -> str | None:
        policy = state["active_policy"]
        current = (s.active_root(state, "operator_root")["key_id"], s.security_head(state).digest,
                   None if policy is None else policy["tbs"]["policy_id"], state["policy_head"]["revision"],
                   state["policy_head"]["policy_digest"])
        bound = tuple(authorization[name] for name in ("operator_root_key_id", "authority_security_digest", "policy_id",
                                                       "policy_revision", "policy_digest"))
        return None if current == bound else "head_changed"

    @staticmethod
    def _certificate_tbs(record: dict) -> dict:
        # r25: the bound TBS is the only durable source of the certificate bytes.
        w.require(record["device_certificate_tbs"] is not None, "state_unavailable")
        return copy.deepcopy(record["device_certificate_tbs"])

    def recover(self, challenge_id: str) -> dict:
        """r24-B order: stored result; consuming check; existing admission first; else recheck and admit; one replace."""
        with self._transaction() as tx:
            state = tx.read()
            w.require(feature_enabled(tx.epoch, StorageFeature.MESH_DEVICE_JOIN) and state is not None, "feature_disabled")
            with self._locked() as file:
                record = file.record(challenge_id=challenge_id)
                w.require(record is not None, "effect_mismatch")
                projection = record["root_effect"]
                if projection["state"] == "complete":
                    return copy.deepcopy(record["owner_result"])
                w.require(projection["state"] == "consuming"
                          and projection["attempt_key"] == jr.attempt_key(projection), "effect_mismatch")
                try:
                    result = self._effect(tx, state, file, record)
                except w.AuthorityRefusal:
                    _QUARANTINED.add(file.identity)
                    raise w.AuthorityRefusal("effect_mismatch") from None
                self._complete(file, record, result)
                return copy.deepcopy(result)

    def _effect(self, tx, state: dict, file: _File, record: dict) -> dict:
        from .root_effects import consumed_receipt_digest

        cid, authorization = record["root_effect"]["challenge_id"], record["authorization"]
        row = next((item for item in state["root_authorizations"] if item["challenge_id"] == cid), None)
        w.require(row is not None and row["state"] in {"consumed", "complete"} and row["consumed_receipt"] is not None)
        challenge = row["challenge_tbs"]
        variant = {"kind": "root_effect", "challenge_id": cid, "receipt_id": row["receipt_id"],
                   "consumed_receipt_digest": consumed_receipt_digest(row["consumed_receipt"]),
                   "capability": challenge["capability"], "effect_kind": challenge["effect_kind"],
                   "effect_id": challenge["effect_id"], "root_key_id": challenge["root_key_id"], "supersedes": None}
        tbs = self._certificate_tbs(record)
        result = {"version": 1, "kind": join.EFFECT_KINDS[join.JOIN], "outcome": "activated",
                  "operation_id": record["operation_id"], "effect_id": authorization["join_authorization_id"],
                  "device_id": record["device_id"], "device_certificate_id": authorization["device_certificate_tbs_digest"],
                  "certificate_recorded_at": None, "failure": None}
        existing = s.effect_certificate(state, cid)
        if existing is None:
            failure = self._head_failure(state, authorization)
            if failure is None:
                try:
                    s.admit_effect_certificate(tx, state, tbs=tbs, proof_receipt=variant, now=file.now,
                                               max_duration=self._window)
                except w.AuthorityRefusal as refusal:
                    failure = _DRIFT.get(refusal.code)
                    if failure is None:
                        raise
                else:
                    existing = s.effect_certificate(state, cid)
            if failure is not None:
                return {**result, "outcome": "refused", "failure": failure}
        # The admission is fixed once committed: compare bytes, never recheck the moved head.
        w.require(existing["certificate_id"] == result["device_certificate_id"]
                  and w.canonical([existing["tbs"], existing["proof_receipt"]]) == w.canonical([tbs, variant]))
        return {**result, "certificate_recorded_at": existing["recorded_at"]}

    @staticmethod
    def _complete(file: _File, record: dict, result: dict) -> None:
        projection, stamp = record["root_effect"], w.ts(file.now)
        projection.update(state="complete", result_digest=join.join_result_digest(result),
                          owner_revision=projection["owner_revision"] + 1)
        record["owner_result"] = result
        if result["outcome"] == "refused":
            record.update(state="invalidated", failure=result["failure"], terminal_at=stamp)
        else:
            authorization = record["authorization"]
            facts = authorization["confirmation_facts"]
            reservation = file.data["reservations"].pop(record["operation_id"])
            # r25: the relay identity is recorded later, once, from the verified relay safe receipt.
            file.data["enrolled"][record["device_id"]] = {
                "device_id": record["device_id"], "join_id": record["join_id"],
                "join_authorization_id": authorization["join_authorization_id"],
                "subject_key_id": facts["device_subject_key_id"], "key_generation": record["staged_key_generation"],
                "certificate_id": result["device_certificate_id"], "relay_machine_id": None,
                "relay_credential_generation": None, "device_class": facts["device_class"],
                "join_profile_id": reservation["join_profile_id"],
                "certificate_capabilities": facts["certificate_capabilities"],
                "scope_digest": jr.scope_digest(jr.join_scope(facts, reservation["join_profile_id"])),
                "state": "enrolled", "enrolled_at": stamp, "rotated_at": None,
                "last_operation_id": record["operation_id"]}
            record.update(state="complete", completed_at=stamp, completed_join_presentation_retained_until=w.ts(
                file.now + jr.PRESENTATION_RETENTION))
        file.replace(record)
