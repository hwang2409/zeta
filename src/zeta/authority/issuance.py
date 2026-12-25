"""Authority-side device certificate issuance, issuer cache, and SE root setup."""

from __future__ import annotations

import fcntl
import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

from .._unix_permissions import (
    PrivateDir,
    UnsafeDirectory,
    open_directory,
    open_file,
    private_dir,
    publish,
)
from ..relay.address import SLUG, valid_address
from ..storage_format import (
    ACCEPTED_KEY_SETS,
    StorageFeature,
    feature_enabled,
    offline_home,
    verify,
)
from . import root_authorization as r
from . import store as s
from . import wire as w
from .autonomy_source import _read_source, _secure_enclave_adapter, _source_tbs
from .policy import AuthorityPolicy, AuthorityProjection, TrustedRootPins

ISSUER_FILENAME = "issuer.json"
MAX_POLICIES = 2
MAX_POLICY_BYTES = 60 << 10
MAX_ISSUED = 128
MAX_CERT_BYTES = 32 << 10
MAX_ISSUER_BYTES = 5 << 20
RESEND_MIN_REMAINING = timedelta(days=7)
_ISSUER_KEYS = ACCEPTED_KEY_SETS["zeta.mesh_issuer.v1"]
_ISSUED_KEYS = ACCEPTED_KEY_SETS["zeta.mesh_issuer.issued.v1"]


class _UnsafeIssuer(ValueError):
    pass


class _RootSigner(Protocol):
    def sign(self, root_descriptor: dict, expected: r.RootProofExpectation) -> dict: ...


class _RootEnroller(_RootSigner, Protocol):
    def enroll(self, *, not_before: str, not_after: str) -> dict: ...


@dataclass(frozen=True, slots=True)
class DeviceCertificateIssuance:
    certificate_id: str
    certificate: dict
    resent: bool


def _empty_issuer() -> dict:
    return {"version": 1, "status_recipient": None, "policies": {}, "issued": []}


def validate_issued_entry(entry: object) -> dict:
    w.require(type(entry) is dict and entry.keys() == _ISSUED_KEYS)
    row = entry
    cert = r.rooted_object("certificate", row["certificate"])
    w.require(type(cert["root_proof"]) is dict)
    w.require(cert["tbs"]["kind"] == "device")
    w.require(len(w.canonical(cert)) <= MAX_CERT_BYTES, "object_too_large")
    w.timestamp(row["issued_at"])
    return row


def validate_issuer(data: object) -> dict:
    w.require(type(data) is dict and data.keys() == _ISSUER_KEYS)
    row = data
    w.require(w.integer(row["version"]) == 1)
    recipient = row["status_recipient"]
    if recipient is not None:
        w.require(type(recipient) is str and valid_address(recipient))
    policies = row["policies"]
    w.require(type(policies) is dict)
    w.require(len(policies) <= MAX_POLICIES, "issuer_capacity")
    for digest, policy in policies.items():
        w.digest(digest)
        rooted = r.rooted_object("policy", policy)
        w.require(type(rooted["root_proof"]) is dict)
        w.require(len(w.canonical(rooted)) <= MAX_POLICY_BYTES, "object_too_large")
        w.require(w.object_digest("policy", rooted["tbs"]) == digest)
    issued = row["issued"]
    w.require(type(issued) is list)
    w.require(len(issued) <= MAX_ISSUED, "issuer_capacity")
    seen: set[str] = set()
    for item in issued:
        validate_issued_entry(item)
        cid = w.object_digest("certificate", item["certificate"]["tbs"])
        w.require(cid not in seen)
        seen.add(cid)
    w.require(len(w.canonical(row)) <= MAX_ISSUER_BYTES, "issuer_capacity")
    return row


def _prune_issuer(data: dict, now: datetime) -> None:
    data["policies"] = {
        digest: policy
        for digest, policy in data["policies"].items()
        if (expires := policy["tbs"]["expires_at"]) is None or w.timestamp(expires) > now
    }
    data["issued"] = [
        item
        for item in data["issued"]
        if w.timestamp(item["certificate"]["tbs"]["not_after"]) > now
    ]


def _read_raw_issuer(mesh_fd: int) -> bytes | None:
    try:
        with open_file(mesh_fd, ISSUER_FILENAME, label=ISSUER_FILENAME, error=_UnsafeIssuer,
                       owner_uid=os.geteuid()) as stream:
            info = os.fstat(stream.fileno())
            if info.st_size > MAX_ISSUER_BYTES:
                raise _UnsafeIssuer("issuer cache too large")
            raw = stream.read(MAX_ISSUER_BYTES + 1)
            if len(raw) != info.st_size:
                raise _UnsafeIssuer("issuer cache changed during read")
            try:
                current = os.stat(ISSUER_FILENAME, dir_fd=mesh_fd, follow_symlinks=False)
            except FileNotFoundError:
                raise _UnsafeIssuer("issuer cache disappeared") from None
            if not os.path.samestat(info, current) or (
                info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            ) != (current.st_size, current.st_mtime_ns, current.st_ctime_ns):
                raise _UnsafeIssuer("issuer cache changed during read")
            return raw
    except FileNotFoundError:
        return None


def _parse_issuer(raw: bytes) -> dict:
    data = w.decode(raw)
    w.require(w.canonical(data) == raw, "issuer_unavailable")
    return validate_issuer(data)


def _require_issuer_epoch(home: Path) -> None:
    w.require(feature_enabled(verify(home).writer_epoch, StorageFeature.MESH_DEVICE_ISSUER), "feature_disabled")


def _check_safe_issuer(home_fd: int) -> None:
    try:
        with open_directory("mesh", label="mesh", error=_UnsafeIssuer, parent_fd=home_fd) as mesh_fd:
            _read_raw_issuer(mesh_fd)
    except FileNotFoundError:
        return
    except (OSError, _UnsafeIssuer):
        raise w.AuthorityRefusal("issuer_unavailable") from None


def read_issuer(home: Path) -> dict:
    """Read and validate $ZETA_HOME/mesh/issuer.json; fail closed on missing, unsafe, or invalid."""
    _require_issuer_epoch(home)
    try:
        directory = private_dir(home, create=False)
        w.require(isinstance(directory, PrivateDir), "issuer_unavailable")
        with directory, open_directory("mesh", label="mesh", error=_UnsafeIssuer, parent_fd=directory.fd) as mesh_fd:
            raw = _read_raw_issuer(mesh_fd)
    except (OSError, UnsafeDirectory, _UnsafeIssuer):
        raise w.AuthorityRefusal("issuer_unavailable") from None
    if raw is None:
        raise w.AuthorityRefusal("issuer_unavailable")
    try:
        return _parse_issuer(raw)
    except w.AuthorityRefusal:
        raise w.AuthorityRefusal("issuer_unavailable") from None


def _read_issuer_for_issuance(home: Path) -> dict:
    """Read issuer cache for issuance: refuse unsafe files, treat missing or corrupt content as empty."""
    try:
        directory = private_dir(home, create=False)
        w.require(isinstance(directory, PrivateDir), "issuer_unavailable")
        with directory, open_directory("mesh", label="mesh", error=_UnsafeIssuer, parent_fd=directory.fd) as mesh_fd:
            raw = _read_raw_issuer(mesh_fd)
    except FileNotFoundError:
        return _empty_issuer()
    except (OSError, UnsafeDirectory, _UnsafeIssuer):
        raise w.AuthorityRefusal("issuer_unavailable") from None
    if raw is None:
        return _empty_issuer()
    try:
        return _parse_issuer(raw)
    except w.AuthorityRefusal:
        return _empty_issuer()


def _update_issuer(home: Path, mutator: Callable[[dict], None], *, now: datetime) -> dict:
    _require_issuer_epoch(home)
    try:
        directory = private_dir(home, create=False)
        w.require(isinstance(directory, PrivateDir), "issuer_unavailable")
        with directory:
            try:
                os.mkdir("mesh", 0o700, dir_fd=directory.fd)
                os.fsync(directory.fd)
            except FileExistsError:
                pass
            with open_directory("mesh", label="mesh", error=_UnsafeIssuer, parent_fd=directory.fd) as mesh_fd:
                fcntl.flock(mesh_fd, fcntl.LOCK_EX)
                raw = _read_raw_issuer(mesh_fd)
                if raw is None:
                    data = _empty_issuer()
                else:
                    try:
                        data = _parse_issuer(raw)
                    except w.AuthorityRefusal:
                        data = _empty_issuer()
                _prune_issuer(data, now)
                mutator(data)
                _prune_issuer(data, now)
                validate_issuer(data)
                encoded = w.canonical(data)
                w.require(len(encoded) <= MAX_ISSUER_BYTES, "issuer_capacity")
                publish(mesh_fd, ISSUER_FILENAME, encoded)
                return data
    except w.AuthorityRefusal:
        raise
    except (OSError, UnsafeDirectory, _UnsafeIssuer):
        raise w.AuthorityRefusal("issuer_unavailable") from None


def cache_policy_candidate(home: Path, rooted_policy: dict, *, keep_digest: str | None, now: datetime) -> dict:
    """Write the candidate rooted policy to mesh/issuer.json before activate_policy."""
    rooted = r.rooted_object("policy", rooted_policy)
    w.require(len(w.canonical(rooted)) <= MAX_POLICY_BYTES, "object_too_large")
    digest = w.object_digest("policy", rooted["tbs"])

    def mutate(data: dict) -> None:
        kept = {k: v for k, v in data["policies"].items() if keep_digest is not None and k == keep_digest}
        kept[digest] = rooted
        data["policies"] = kept

    return _update_issuer(home, mutate, now=now)


def prune_policies_to_head(home: Path, *, head_digest: str, now: datetime) -> dict:
    """Prune mesh/issuer.json policies to keep only the active head digest."""
    w.digest(head_digest)

    def mutate(data: dict) -> None:
        data["policies"] = {k: v for k, v in data["policies"].items() if k == head_digest}

    return _update_issuer(home, mutate, now=now)


def _record_issued(home: Path, rooted_cert: dict, *, now: datetime, status_recipient: str | None = None) -> dict:
    cid = w.object_digest("certificate", rooted_cert["tbs"])
    stamp = w.ts(now)

    def mutate(data: dict) -> None:
        if status_recipient is not None:
            data["status_recipient"] = status_recipient
        if not any(w.object_digest("certificate", item["certificate"]["tbs"]) == cid for item in data["issued"]):
            w.require(len(data["issued"]) < MAX_ISSUED, "issuer_capacity")
            data["issued"].append({"certificate": rooted_cert, "issued_at": stamp})

    return _update_issuer(home, mutate, now=now)


def _update_status_recipient(home: Path, status_recipient: str, *, now: datetime) -> dict:
    def mutate(data: dict) -> None:
        data["status_recipient"] = status_recipient

    return _update_issuer(home, mutate, now=now)


def build_device_certificate_tbs(
    *,
    device_id: str,
    project_id: str,
    subject_public_key: str,
    operator_key_id: str,
    operator_bounds: tuple[datetime, datetime | None],
    now: datetime,
    window: timedelta = timedelta(days=30),
) -> dict:
    w.require(type(device_id) is str and SLUG.fullmatch(device_id) is not None)
    w.device(device_id)
    w.project(project_id)
    subject_key_id = w.sha(w.binary(subject_public_key, 32))
    w.digest(operator_key_id)
    root_not_before, root_not_after = operator_bounds
    not_before = max(now - timedelta(seconds=w.REMOTE_CLOCK_SKEW_SECONDS), root_not_before)
    not_after = not_before + window
    if root_not_after is not None:
        not_after = min(not_after, root_not_after)
    w.require(not_before < not_after, "outside_validity")
    w.valid_at((not_before, not_after), now)
    tbs = {
        "version": 1,
        "kind": "device",
        "principal": "device",
        "subject_key_id": subject_key_id,
        "subject_public_key": subject_public_key,
        "authority_ceiling": ["trusted_agent"],
        "source_ceiling": ["mesh_device"],
        "capability_ceiling": ["status.publish"],
        "target_ceiling": {"device_ids": [device_id], "project_ids": [project_id]},
        "not_before": w.ts(not_before),
        "not_after": w.ts(not_after),
        "issuer_root_key_id": operator_key_id,
    }
    r.validate_tbs("certificate", tbs)
    return tbs


def _subject_revoked(subject_key_id: str, certificates: tuple[dict, ...], revocations: dict[tuple[str, str], str]) -> bool:
    if ("subject_key", subject_key_id) in revocations:
        return True
    return any(
        row["tbs"]["subject_key_id"] == subject_key_id
        and (row["status"] == "revoked" or bool(s.matched_revocations(row, revocations)))
        for row in certificates
    )


def _matches_resend_shape(
    tbs: dict,
    *,
    subject_key_id: str,
    subject_public_key: str,
    operator_key_id: str,
    device_id: str,
    project_id: str,
    operator_bounds: tuple[datetime, datetime | None],
    now: datetime,
) -> bool:
    if (
        tbs["kind"] != "device"
        or tbs["principal"] != "device"
        or tbs["subject_key_id"] != subject_key_id
        or tbs["subject_public_key"] != subject_public_key
        or tbs["issuer_root_key_id"] != operator_key_id
        or tbs["authority_ceiling"] != ["trusted_agent"]
        or tbs["source_ceiling"] != ["mesh_device"]
        or tbs["capability_ceiling"] != ["status.publish"]
        or tbs["target_ceiling"] != {"device_ids": [device_id], "project_ids": [project_id]}
    ):
        return False
    bounds = s.root_bounds(tbs)
    if bounds[1] is None or bounds[1] - now < RESEND_MIN_REMAINING:
        return False
    try:
        w.valid_at(bounds, now)
        w.within(bounds, operator_bounds)
    except w.AuthorityRefusal:
        return False
    return True


def _device_has_other_live_cert(
    device_id: str,
    subject_key_id: str,
    operator_key_id: str,
    certificates: tuple[dict, ...],
    revocations: dict[tuple[str, str], str],
    now: datetime,
) -> bool:
    for row in certificates:
        tbs = row["tbs"]
        if (
            row["status"] == "active"
            and tbs["kind"] == "device"
            and tbs["issuer_root_key_id"] == operator_key_id
            and tbs["subject_key_id"] != subject_key_id
            and device_id in tbs["target_ceiling"]["device_ids"]
            and not s.matched_revocations(row, revocations)
            and (tbs["not_after"] is None or w.timestamp(tbs["not_after"]) > now)
        ):
            return True
    return False


def _find_resend(
    policy: AuthorityPolicy,
    *,
    issuer: dict,
    snapshot,
    certs_by_id: dict[str, dict],
    subject_key_id: str,
    subject_public_key: str,
    device_id: str,
    project_id: str,
    status_recipient: str | None,
    now: datetime,
) -> DeviceCertificateIssuance | None:
    candidates = sorted(
        issuer["issued"],
        key=lambda item: (item["certificate"]["tbs"]["not_after"], item["issued_at"]),
        reverse=True,
    )
    for item in candidates:
        cert = item["certificate"]
        tbs = cert["tbs"]
        if not _matches_resend_shape(
            tbs,
            subject_key_id=subject_key_id,
            subject_public_key=subject_public_key,
            operator_key_id=snapshot.operator_key_id,
            device_id=device_id,
            project_id=project_id,
            operator_bounds=snapshot.operator_bounds,
            now=now,
        ):
            continue
        cid = w.object_digest("certificate", tbs)
        if ("certificate", cid) in snapshot.revocations:
            raise w.AuthorityRefusal("key_revoked")
        row = certs_by_id.get(cid)
        if row is None:
            # Write-ahead recovery: install the cached cert before resending.
            policy.install_certificate(cert)
            refreshed = policy.prepare_device_issuance()
            w.require(not _subject_revoked(subject_key_id, refreshed.certificates, refreshed.revocations),
                      "key_revoked")
            row = next((r_row for r_row in refreshed.certificates if r_row["certificate_id"] == cid), None)
            revocations = refreshed.revocations
        else:
            revocations = snapshot.revocations
        if (
            row is not None
            and row["status"] == "active"
            and not s.matched_revocations(row, revocations)
        ):
            if status_recipient is not None and issuer["status_recipient"] != status_recipient:
                _update_status_recipient(policy.home, status_recipient, now=now)
            return DeviceCertificateIssuance(certificate_id=cid, certificate=cert, resent=True)
    return None


def issue_device_certificate(
    policy: AuthorityPolicy,
    *,
    device_id: str,
    project_id: str,
    subject_public_key: str,
    renew: bool = False,
    status_recipient: str | None = None,
    adapter_factory: Callable[[], _RootSigner] = _secure_enclave_adapter,
) -> DeviceCertificateIssuance:
    """Issue or resend a rooted device certificate according to slice-7B section 5."""
    w.require(type(device_id) is str and SLUG.fullmatch(device_id) is not None)
    w.device(device_id)
    w.project(project_id)
    subject_key_id = w.sha(w.binary(subject_public_key, 32))
    w.require(type(renew) is bool)
    if status_recipient is not None:
        w.require(type(status_recipient) is str and valid_address(status_recipient))

    now = policy._now()
    snapshot = policy.prepare_device_issuance()
    w.require(subject_key_id not in snapshot.root_key_ids, "role_key_conflict")
    w.require(not _subject_revoked(subject_key_id, snapshot.certificates, snapshot.revocations), "key_revoked")

    issuer = _read_issuer_for_issuance(policy.home)
    certs_by_id = {row["certificate_id"]: row for row in snapshot.certificates}

    if not renew:
        resent = _find_resend(
            policy,
            issuer=issuer,
            snapshot=snapshot,
            certs_by_id=certs_by_id,
            subject_key_id=subject_key_id,
            subject_public_key=subject_public_key,
            device_id=device_id,
            project_id=project_id,
            status_recipient=status_recipient,
            now=now,
        )
        if resent is not None:
            return resent

        w.require(
            not _device_has_other_live_cert(
                device_id, subject_key_id, snapshot.operator_key_id,
                snapshot.certificates, snapshot.revocations, now,
            ),
            "renew_required",
        )

    unexpired = [
        item for item in issuer["issued"]
        if w.timestamp(item["certificate"]["tbs"]["not_after"]) > now
    ]
    w.require(len(unexpired) < MAX_ISSUED, "issuer_capacity")

    tbs = build_device_certificate_tbs(
        device_id=device_id,
        project_id=project_id,
        subject_public_key=subject_public_key,
        operator_key_id=snapshot.operator_key_id,
        operator_bounds=snapshot.operator_bounds,
        now=now,
        window=policy._windows.peer_certificate,
    )
    proof = adapter_factory().sign(snapshot.operator_root, r.expectation("certificate", tbs))
    rooted = r.rooted_object("certificate", w.decode(w.canonical({"tbs": tbs, "root_proof": proof})))
    r.verify_root_proof(snapshot.operator_root, "certificate", tbs, rooted["root_proof"], now)
    _record_issued(policy.home, rooted, now=now, status_recipient=status_recipient)
    cid = policy.install_certificate(rooted)
    return DeviceCertificateIssuance(certificate_id=cid, certificate=rooted, resent=False)


def _read_recovery_public_key(path: Path) -> tuple[str, str]:
    with path.open("rb") as stream:
        raw = stream.read(44)
    try:
        public_key = raw.decode("ascii")
    except UnicodeDecodeError:
        raise w.AuthorityRefusal("invalid_schema") from None
    return public_key, w.sha(w.binary(public_key, 32))


def setup_root(
    policy: AuthorityPolicy,
    recovery_public_key_file: Path,
    *,
    adapter_factory: Callable[[], _RootEnroller] = _secure_enclave_adapter,
) -> AuthorityProjection:
    """Enroll a local Secure Enclave root, bootstrap rev-1 policy offline, and seed issuer.json."""
    recovery_public_key, recovery_key_id = _read_recovery_public_key(recovery_public_key_file)
    now = policy._now()
    data = _read_source(policy.home)
    policy_tbs = _source_tbs(data, now, minimum_revision=1)
    w.require(policy_tbs["revision"] == 1 and not policy_tbs["revocations"], "policy_chain_conflict")
    w.require(len(w.canonical(policy_tbs)) <= MAX_POLICY_BYTES, "policy_too_large_for_relay")

    with offline_home(policy.home) as (epoch, fd):
        w.require(feature_enabled(epoch, StorageFeature.MESH_DEVICE_ISSUER), "feature_disabled")
        w.require(s.Transaction(fd, epoch).read() is None, "already_initialized")
        _check_safe_issuer(fd)

    adapter = adapter_factory()
    descriptor = adapter.enroll(
        not_before=w.ts(now),
        not_after=w.ts(now + policy._windows.operator_root),
    )
    operator_key_id = descriptor["root_key_id"]
    w.require(operator_key_id != recovery_key_id, "pin_mismatch")
    recovery = {
        "role": "recovery_root",
        "key_id": recovery_key_id,
        "public_key": recovery_public_key,
        "not_before": w.ts(now),
        "not_after": None,
    }
    w.root(recovery, "recovery_root")

    policy_proof = adapter.sign(descriptor, r.expectation("policy", policy_tbs))
    rooted_policy = r.rooted_object("policy", w.decode(w.canonical({"tbs": policy_tbs, "root_proof": policy_proof})))
    w.require(len(w.canonical(rooted_policy)) <= MAX_POLICY_BYTES, "policy_too_large_for_relay")

    possession_now = policy._now()
    possession_tbs = {
        "version": 2,
        "purpose": "initial_bootstrap",
        "operator_root_digest": operator_key_id,
        "recovery_root_key_id": recovery_key_id,
        "initial_policy_digest": w.object_digest("policy", policy_tbs),
        "created_at": w.ts(possession_now),
        "nonce": r.b64(secrets.token_bytes(32)),
    }
    possession_proof = adapter.sign(descriptor, r.expectation("bootstrap_possession", possession_tbs))
    bundle = {
        "version": 2,
        "operator_root": descriptor,
        "recovery_root": recovery,
        "policy": rooted_policy,
        "bootstrap_possession": {"tbs": possession_tbs, "root_proof": possession_proof},
    }
    pins = TrustedRootPins(operator_key_id, recovery_key_id)
    with policy._offline_setup(pins) as auth:
        projection = policy.bootstrap_inactive(bundle, pins, auth)
    cache_policy_candidate(policy.home, rooted_policy, keep_digest=None, now=policy._now())
    return projection
