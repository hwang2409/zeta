"""The session owner's signing and exact-wrapper commit seam."""

from __future__ import annotations

import os
from base64 import urlsafe_b64encode
from datetime import UTC, datetime
from uuid import uuid4

from ..authority import store as authority_store
from ..authority import wire as w
from ..authority.policy import AuthorityPolicy
from . import schema, store, wake_facts
from .receiver import EVENT_CHANGED, enqueue


class MeshStatus:
    def __init__(self, home, epoch, directory_fd, *, device_id, certificate_id, signer,
                 clock=lambda: datetime.now(UTC)):
        self.home, self.epoch, self.directory_fd = home, epoch, directory_fd
        self.device_id, self.certificate_id, self.signer = device_id, certificate_id, signer
        self.clock = clock
        self.authority = AuthorityPolicy(home)
        self.delivery = "not_joined"

    def _read(self):
        try:
            raw = store.read_bytes(self.directory_fd, store.LOCAL, schema.MAX_WRAPPER)
            signed = schema.decode(raw)
            signer = signed["tbs"]["signer"]
            with authority_store.locked(self.home, self.epoch) as tx:
                state = tx.read()
                w.require(state is not None, "setup_required")
                certificate = next((r for r in state["certificates"] if r["certificate_id"] == signer["certificate_id"]), None)
                w.require(certificate is not None and certificate["tbs"]["subject_key_id"] == signer["key_id"])
                w.verify("status", signed, certificate["tbs"]["subject_public_key"])
            return signed, "ready"
        except FileNotFoundError:
            return None, "absent"
        except (OSError, ValueError):
            return None, "corrupt"

    def get_local(self):
        with store.status_transaction(self.home, self.epoch):
            signed, state = self._read()
            w.require(state != "corrupt", "local_state_corrupt")
            return {"state": state if self.signer is not None else "setup_required",
                    "delivery": self.delivery, "status": signed["tbs"] if signed else None}

    def publish(self, declared, expected_revision, *, facts, cancelled=lambda: False):
        return self._change("publish", expected_revision, declared, facts, cancelled)

    def refresh(self, reason, *, facts, cancelled=lambda: False):
        w.enum(reason, ("heartbeat", "facts_changed"))
        return self._change("refresh", None, None, facts, cancelled)

    def rotate_controlled(self, expected_revision, *, facts, cancelled=lambda: False):
        return self._change("controlled", expected_revision, None, facts, cancelled)

    def recover_without_control(self, expected_state, *, facts, cancelled=lambda: False):
        return self._change("no_control", expected_state, None, facts, cancelled)

    def _permit(self, project, now, session_id=None):
        w.require(self.signer is not None and self.certificate_id is not None and self.device_id is not None,
                  "setup_required")
        try:
            key = self.signer.key_id
            w.require(self.signer.healthy(), "unhealthy")
        except Exception:  # noqa: BLE001 - external signer errors never leave the adapter
            raise w.AuthorityRefusal("unhealthy") from None
        return key, self.authority.status_permit(key, self.device_id, project, now,
                                                 certificate_id=self.certificate_id, epoch=self.epoch, session_id=session_id)

    def retry(self, *, facts):
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            signed, state = self._read()
            w.require(state != "corrupt", "local_state_corrupt")
            if signed is None:
                return None
            tbs = signed["tbs"]
            if schema.expired(w.timestamp(tbs["expires_at"]), now):
                return None
            if callable(facts):
                facts = facts(now)
            key, permit = self._permit(facts["project_id"], now)
            w.require(self._bound(tbs, facts, key, permit), "status_outside_authority")
            schema.validate_time(tbs, now, permit.certificate_bounds, permit.policy_bounds)
            w.verify("status", signed, permit.subject_public_key)
            os.fsync(self.directory_fd)
            return signed

    def _policy_view(self, permit):
        return {"id": permit.policy_id, "revision": permit.policy_revision, "hash": permit.policy_hash,
                "source": "standing"}

    def _bound(self, tbs, facts, key, permit):
        return (tbs["mesh_id"] == permit.mesh_id and tbs["device_id"] == self.device_id
                and tbs["project_id"] == facts["project_id"] and tbs["relay_address"] == facts["relay_address"]
                and tbs["signer"] == {"key_id": key, "certificate_id": self.certificate_id}
                and tbs["observed"]["policy"] == self._policy_view(permit))

    def _change(self, operation, expected, declarations, facts, cancelled):
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            signed, state = self._read()
            old = signed["tbs"] if signed else None
            rotation = None
            if operation == "no_control":
                w.require(w.enum(expected, ("absent", "corrupt")) == state, "local_state_conflict")
                rotation = {"kind": "no_control"}
            else:
                w.require(state != "corrupt", "local_state_corrupt")
                if operation in ("publish", "controlled"):
                    w.require(w.integer(expected) == (old["revision"] if old else 0), "revision_conflict")
                if operation != "publish":
                    w.require(old is not None, "local_state_absent")
                if old and old["rotation"] == {"kind": "no_control"} and operation != "controlled":
                    w.require(operation == "refresh" and schema.expired(w.timestamp(old["expires_at"]), now),
                              "recovery_pending")
                    rotation = {"kind": "no_control"}
                if operation == "controlled":
                    w.valid_at(schema.status_interval(old), now)
                    rotation = {"kind": "controlled", "retires_orchestrator_id": old["orchestrator_id"],
                                "retired_revision": old["revision"], "retired_digest": w.sha(w.canonical(signed))}
            if callable(facts):
                facts = facts(now)
            key, permit = self._permit(facts["project_id"], now, facts["session_id"])
            if old is not None:
                w.require(old["device_id"] == self.device_id, "local_state_corrupt")
                if operation == "controlled":
                    w.require(self._bound(old, facts, key, permit), "status_outside_authority")
            identity, revision = (old["orchestrator_id"], old["revision"] + 1) if old and rotation is None else (uuid4().hex, 1)
            expires = min(bound for bound in (now + schema.LIFETIME, permit.certificate_bounds[1],
                                               permit.policy_bounds[1]) if bound is not None)
            w.require(expires > now, "status_outside_authority")
            if declarations is None:
                declarations = old["declared"] if old else {"lanes": [], "blockers": [], "recent_merges": []}
            observed = facts["observed"] | {"policy": self._policy_view(permit)}
            observed["budgets"] = observed["budgets"] | {"assignments": permit.assignments}
            schema.declared(declarations)
            previous = old if rotation is None else None
            wake = facts["wake_facts"] | {"tap_operation_ids": [op for op, _ in permit.taps],
                                         "tap_expiries": [expiry for _, expiry in permit.taps], "blockers": wake_facts.declared_occurrences(
                declarations["blockers"], previous, identity, w.ts(now))}
            tbs = {"schema": "mesh_status.v1", "mesh_id": permit.mesh_id, "device_id": self.device_id,
                   "orchestrator_id": identity, "project_id": facts["project_id"], "relay_address": facts["relay_address"],
                   "revision": revision, "observed_at": w.ts(now), "expires_at": w.ts(expires),
                   "signer": {"key_id": key, "certificate_id": self.certificate_id}, "rotation": rotation,
                   "observed": observed, "declared": declarations, "wake_facts": wake}
            schema.validate_tbs(tbs)
            if previous is not None:
                wake_facts.check_continuity(previous["wake_facts"], wake)
            w.require(len(w.canonical({"tbs": tbs, "signature": "A" * 86})) <= schema.MAX_WRAPPER, "object_too_large")
            schema.validate_time(tbs, now, permit.certificate_bounds, permit.policy_bounds)
            w.require(not cancelled(), "cancelled")
            assert self.signer is not None
            try:
                signature = urlsafe_b64encode(self.signer.sign(w.signing_bytes("status", tbs))).rstrip(b"=").decode("ascii")
                signed = schema.decode({"tbs": tbs, "signature": signature})
                w.verify("status", signed, permit.subject_public_key)
            except Exception:  # noqa: BLE001 - external signer errors never leave the adapter
                raise w.AuthorityRefusal("unhealthy") from None
            w.require(not cancelled(), "cancelled")
            store.write(self.directory_fd, store.LOCAL, signed, schema.MAX_WRAPPER)
            self.delivery = "pending" if tbs["relay_address"] else "not_joined"
            enqueue(self.home, EVENT_CHANGED, {"session_id": facts["session_id"], "status": tbs, "delivery": self.delivery})
            return signed

    def delivered(self, result, signed, session_id):
        w.enum(result, ("failed", "sent", "not_joined"))
        with store.status_transaction(self.home, self.epoch):
            current, _ = self._read()
            if current == signed and result != self.delivery:
                self.delivery = result
                enqueue(self.home, EVENT_CHANGED, {"session_id": session_id, "status": signed["tbs"], "delivery": result})
