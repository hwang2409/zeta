"""Upgrade checks and exact crash recovery for the root authorization migration."""

from __future__ import annotations

import os
import stat
from datetime import UTC, datetime
from pathlib import Path

from ..core.session_files import atomic_publish_file
from ..storage_format import FEATURE_EPOCHS, ROOT_AUTHORIZATION_EPOCH, StorageFeature
from . import root_authorization as r
from . import store as s
from . import wire as w

STAGE = "authority-upgrade.v1.json"
_LIMIT = 65 << 20
_SOURCE = b"zeta.mesh.authority-upgrade.source.v1\0"
_TARGET = b"zeta.mesh.authority-upgrade.target.v1\0"


def _digest(domain: bytes, value: dict) -> str:
    return w.sha(domain + w.canonical(value))


def _validate(state: dict, *, target: bool) -> None:
    w.require(len(w.canonical(state)) <= s._MAX_BYTES, "authority_capacity")
    s.validate(state, witnessed=True, status_facts=True, rooted=target)
    if target:
        w.require(state["root_authorizations"] == [] and state["active_policy"] is None
                  and all(cert["status"] == "retired" for cert in state["certificates"]))


def _stage(store: s.Transaction) -> dict | None:
    stage = store.read_json(STAGE, _LIMIT)
    if stage is None:
        return None
    w.exact(stage, "version from_epoch to_epoch source_authority_digest target_authority_digest target_authority")
    w.require(tuple(w.integer(stage[key]) for key in ("version", "from_epoch", "to_epoch")) == (1, 27, 28))
    w.digest(stage["source_authority_digest"])
    target = stage["target_authority"]
    _validate(target, target=True)
    w.require(stage["target_authority_digest"] == _digest(_TARGET, target))
    return stage


def _input(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        limit = 32 << 10
        info = os.fstat(stream.fileno())
        w.require(stat.S_ISREG(info.st_mode) and info.st_size <= limit, "invalid_schema")
        value = stream.read(limit + 1)
    w.require(len(value) <= limit, "invalid_schema")
    return value


def _target(source: dict, migration: bytes, now: datetime) -> dict:
    recovery = s.active_root(source, "recovery_root")
    tbs, replacement, _proof = r.recovery_bundle(migration, recovery, now)
    w.require(tbs["reason"] == "rotation"
              and tbs["expected_state_revision"] == source["state_revision"]
              and tbs["expected_security_digest"] == s.security_head(source).digest,
              "state_revision_conflict")
    replacement_id = replacement["key_id"]
    w.require(all(root["key_id"] != replacement_id for root in source["roots"])
              and all(cert["tbs"]["subject_key_id"] != replacement_id for cert in source["certificates"]),
              "role_key_conflict")
    receipts = {receipt["receipt_id"]: receipt for receipt in source["receipts"]}
    stamp = w.ts(now)
    replay = []
    for row in source["replay"]:
        receipt = receipts[row["receipt_id"]]
        if receipt["principal"] == "operator" and row["capability"] != "root.recover":
            # A generic acceptance has no durable domain finalization witness.
            w.require(row["state"] == "denied", "root_effect_not_terminal")
            del receipts[row["receipt_id"]]
        else:
            replay.append(row)
            if row["capability"] == "root.recover":
                receipts[row["receipt_id"]] = {**receipt, "reason": "offline_recovery"}
    certs = []
    for cert in source["certificates"]:
        public = {key: value for key, value in cert.items() if key != "signature"}
        proof = {"legacy_signature_digest": w.sha(w.binary(cert["signature"], 64))}
        certs.append({**public, "status": "retired", "status_at": stamp, "proof_receipt": proof})
    return {**source, "version": 2, "state_revision": source["state_revision"] + 1, "updated_at": stamp,
            "roots": [recovery, replacement], "certificates": certs, "active_policy": None,
            "replay": replay, "receipts": list(receipts.values()), "root_authorizations": []}


def require_clean_upgrade_state(fd: int, observed: int, target: int) -> None:
    """Other epoch advances must not bypass an unfinished root migration."""
    store = s.Transaction(fd, observed)
    if store.stage_present():
        raise w.AuthorityRefusal("root_migration_inconsistent")
    state = store.read()
    if observed < ROOT_AUTHORIZATION_EPOCH and state is not None:
        raise w.AuthorityRefusal("root_migration_inconsistent")
    # Epoch-31 root rows have a new closed shape and no migration: refuse while any older row exists.
    if observed < FEATURE_EPOCHS[StorageFeature.MESH_DEVICE_JOIN] <= target and state and state["root_authorizations"]:
        raise w.AuthorityRefusal("root_authorizations_present")


def publish(fd: int, observed: int, migration: Path | None, commit_manifest) -> None:
    """The caller pins the exclusive idle-home lease throughout this operation."""
    with s._locked_fd(fd, observed, False) as store:
        try:
            stage = _stage(store)
            source = store.read_json("authority.json", s._MAX_BYTES)
            w.require(source is not None, "root_migration_inconsistent")
            if observed == 27 or source.get("version") == 1:
                _validate(source, target=False)
            elif stage is None:
                s.validate(source, witnessed=True, status_facts=True, rooted=True)
            else:
                _validate(source, target=True)
        except (OSError, w.AuthorityRefusal, TypeError, KeyError, OverflowError, RecursionError):
            raise w.AuthorityRefusal("root_migration_inconsistent") from None
        if observed == 27:
            w.require(migration is not None, "root_migration_required")
            source_digest = _digest(_SOURCE, source)
            # On exact pre-fence retry, preserve the original generation time.
            # The input's proofs must still be current, so also validate at now.
            now = datetime.now(UTC)
            bundle = _input(migration)
            target = _target(source, bundle, now)
            if stage is not None and source_digest == stage["source_authority_digest"]:
                staged_time = w.timestamp(stage["target_authority"]["updated_at"])
                if staged_time <= now:
                    try:
                        previous = _target(source, bundle, staged_time)
                    except w.AuthorityRefusal:
                        pass
                    else:
                        if _digest(_TARGET, previous) == stage["target_authority_digest"]:
                            target = previous
            _validate(target, target=True)
            replacement = {"version": 1, "from_epoch": 27, "to_epoch": 28,
                           "source_authority_digest": source_digest,
                           "target_authority_digest": _digest(_TARGET, target), "target_authority": target}
            raw = w.canonical(replacement)
            w.require(len(raw) <= _LIMIT, "authority_capacity")
            with store._mesh(False) as mesh:
                if replacement != stage:
                    atomic_publish_file(mesh, STAGE, raw)
                else:
                    os.fsync(mesh)
            stage = replacement
            commit_manifest(fd, 28)
        else:
            w.require(migration is None, "root_migration_input_unused")
            if stage is None:
                w.require(source["version"] == 2, "root_migration_inconsistent")
                os.fsync(fd)
                return
            # The prior process may have failed after rename but before fsync.
            os.fsync(fd)
        assert stage is not None
        with store._mesh(False) as mesh:
            if source["version"] == 1:
                w.require(_digest(_SOURCE, source) == stage["source_authority_digest"], "root_migration_inconsistent")
                atomic_publish_file(mesh, "authority.json", w.canonical(stage["target_authority"]))
            else:
                w.require(_digest(_TARGET, source) == stage["target_authority_digest"], "root_migration_inconsistent")
            published = store.read_json("authority.json", s._MAX_BYTES)
            w.require(published is not None and _digest(_TARGET, published) == stage["target_authority_digest"],
                      "root_migration_inconsistent")
            os.fsync(mesh)
            os.unlink(STAGE, dir_fd=mesh)
            os.fsync(mesh)
