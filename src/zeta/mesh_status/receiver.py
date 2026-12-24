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
from . import history, projection, schema, store, wake, wake_facts

MAX_HEADS = history.MAX_IDENTITIES
MAX_TOMBSTONES = MAX_HEADS * history.MAX_DAYS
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
                 "revision digest expires_at state invalidated_reason invalidated_authority_revision generation tap_deadlines")
    _validate_identity(row)
    for field in ("certificate_id", "subject_key_id", "digest"):
        w.digest(row[field])
    w.oid(row["policy_id"])
    w.integer(row["policy_revision"], 1)
    w.integer(row["revision"], 1)
    w.timestamp(row["expires_at"])
    wake.validate_generation(row["generation"])
    deadlines = row["tap_deadlines"]
    w.require(type(deadlines) is dict and len(deadlines) <= 32)
    for key, deadline in deadlines.items():
        w.digest("sha256:" + key)
        w.timestamp(deadline)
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
    history.validate(row["history_days"], row["history_observed_since"])
    if row["authority_generation"] is not None:
        wake.validate_generation(row["authority_generation"])
        w.require(row["authority_generation"]["digest"] == row["authority_digest"])
    if row["authority_changed_at"] is not None:
        w.timestamp(row["authority_changed_at"])
    def current(unit):
        w.exact(unit, "mesh_id device_id orchestrator_id episodes")
        history.validate_identity(unit)
        w.require(_identity(unit) in shells and bool(unit["episodes"]))
        w.sequence(unit["episodes"], wake.validate, wake.MAX_EPISODES, order=wake.episode_key)
    w.sequence(row["current_episodes"], current, MAX_HEADS, order=_identity)
    def tombstone(item):
        w.exact(item, "mesh_id device_id orchestrator_id authority_generation utc_day")
        history.validate_identity(item)
        wake.validate_generation(item["authority_generation"])
        w.day(item["utc_day"])
    w.sequence(row["tombstones"], tombstone, MAX_TOMBSTONES, order=_tombstone_key)
    return row


def _tombstone_key(row):
    generation = row["authority_generation"]
    return (*_identity(row), generation["state_revision"], generation["digest"])


def _day(state, now, candidate=None):
    # Initial bootstrap has an independent wall clock. A receiver refusing a
    # regressed clock never writes history before its observation boundary.
    w.require(w.ts(now) >= state["history_observed_since"], "history_clock_regressed")
    history.admit(state["history_days"], now, state["shells"], candidate)


def _episodes(state, owner):
    return next((row["episodes"] for row in state["current_episodes"] if _identity(row) == _identity(owner)), [])


def _replace_episodes(state, now, owner, episodes, *, security=False):
    wake.transition(state["history_days"], now, owner, _episodes(state, owner), episodes, security=security)
    units = [row for row in state["current_episodes"] if _identity(row) != _identity(owner)]
    if episodes:
        units.append(history.identity(owner) | {"episodes": episodes})
    state["current_episodes"] = sorted(units, key=_identity)


def _security(state, now, owner, *, retained):
    generation = owner.get("generation", state["authority_generation"])
    if generation is None:
        return
    tombstones = state["tombstones"]
    floor = history.list_days([], state["history_observed_since"], "0001-01-01", now)["completeness"]["since"][:10]
    tombstones[:] = [row for row in tombstones if row["utc_day"] >= floor]
    row = history.identity(owner) | {"authority_generation": generation, "utc_day": w.ts(now)[:10]}
    unseen = all(_tombstone_key(row) != _tombstone_key(prior) for prior in tombstones)
    if unseen:
        w.require(len(tombstones) < MAX_TOMBSTONES, "receiver_tombstone_capacity")
        tombstones.append(row)
        tombstones.sort(key=_tombstone_key)
    episodes = wake.current(owner, generation, generation["state_revision"], now,
                            _episodes(state, owner), security=True) if retained else []
    _replace_episodes(state, now, owner, episodes, security=unseen)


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
    prior = state["authority_generation"]
    generation_changed = prior is None or (prior["digest"] != head.digest and head.state_revision >= prior["state_revision"])
    rollback = prior is not None and prior["digest"] != head.digest and head.state_revision <= prior["state_revision"]
    shells = {_identity(shell): shell for shell in state["shells"]}
    removed = {key for key, shell in shells.items()
               if shell["enrollment_certificate_id"] not in head.active_enrollments}
    # Seed before removal; a rejected import discards this tentative state.
    due = any(schema.expired(w.timestamp(row["expires_at"]), now) for row in state["heads"])
    stamp = w.ts(now)
    taps_due = any(expiry <= stamp for row in state["heads"] if row["state"] == "active"
                   for expiry in row["tap_deadlines"].values())
    if not (generation_changed or removed or due or taps_due or invalid_authority or rollback):
        return False, changes
    # With no source shells, this only reconciles authority metadata.
    if shells:
        _day(state, now)
    retained = []
    for row in state["heads"]:
        key = _identity(row)
        shell = shells[key]
        if key in removed:
            _security(state, now, row, retained=False)
            changes.setdefault("authority_changed", set()).add(key)
            continue
        if row["state"] == "active" and (generation_changed or invalid_authority or rollback):
            _security(state, now, row, retained=True)
            changes.setdefault("authority_changed", set()).add(_invalidate(row, "authority_changed", head))
            shell["presentation_state"] = "security_invalidated"
        elif schema.expired(w.timestamp(row["expires_at"]), now):
            if row["state"] == "active":
                _replace_episodes(state, now, row, [])
                changes.setdefault("expired", set()).add(key)
                shell["presentation_state"] = "offline"
            continue
        elif row["state"] == "active":
            deadlines = row["tap_deadlines"]
            expired = {subject for subject, expiry in deadlines.items() if expiry <= stamp}
            if expired:
                _replace_episodes(state, now, row, [episode for episode in _episodes(state, row)
                    if episode["reason"] != "one_way_tap" or episode["subject_id"] not in expired])
                row["tap_deadlines"] = {subject: expiry for subject, expiry in deadlines.items() if subject not in expired}
        retained.append(row)
    for key in removed:
        if not any(_identity(row) == key for row in state["heads"]):
            _security(state, now, shells[key], retained=False)
    if generation_changed and not rollback:
        state["authority_generation"] = {"state_revision": head.state_revision, "digest": head.digest}
        if prior is not None and state["shells"]:
            state["authority_changed_at"] = w.ts(now)
    state.update(heads=retained, authority_digest=state["authority_generation"]["digest"],
                 shells=[shell for key, shell in shells.items() if key not in removed])
    return generation_changed or bool(removed or changes) or due or taps_due, changes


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

    def _read_unit(self, select, *, unavailable, reconcile=True):
        with store.status_transaction(self.home, self.epoch):
            now = self.clock()
            head, valid = self._head(now) if reconcile else (None, False)
            with store.receiver_locked() as mesh:
                state, _ = _read(mesh)
                if state is None:
                    return {"code": unavailable}
                if not reconcile:
                    return select(state, now)
                if not head.state_revision and state["shells"]:
                    return {"code": unavailable}
                changed, changes = _reconcile(state, head, now, invalid_authority=not valid)
                if changed:
                    _write(mesh, state)
                result = select(state, now)
            _notify(self.home, state if valid else None, head, changes)
            return result

    @staticmethod
    def _unit(state, shell, head):
        shell = {k: v for k, v in shell.items() if k != "wake_anchors"}
        view = None if head is None else {k: head[k] for k in ("revision", "expires_at", "digest")}
        unit = {"identity": history.identity(shell), "shell": shell,
                "head": view, "current_episodes": _episodes(state, shell)}
        return unit | {"identity_revision": history.revision(unit)}

    def metadata(self):
        def select(state, _now):
            shells = state["shells"]
            heads = {_identity(row): row for row in state["heads"] if row["state"] == "active"}
            names = [history.identity(row) for row in shells]
            return {"membership_revision": history.revision(names), "identities": [
                identity | {"identity_revision": self._unit(state, shell, heads.get(_identity(shell)))["identity_revision"]}
                for identity, shell in zip(names, shells, strict=True)
            ]}
        return self._read_unit(select, unavailable="receiver_unavailable")

    def verified_unit(self, identity, expected):
        w.exact(identity, "mesh_id device_id orchestrator_id")
        history.validate_identity(identity)
        w.digest("sha256:" + expected if isinstance(expected, str) else "")
        key = _identity(identity)

        def select(state, _now):
            shell = next((row for row in state["shells"] if _identity(row) == key), None)
            if shell is None:
                return {"code": "identity_unavailable", "identity": identity}
            head = next((row for row in state["heads"] if _identity(row) == key and row["state"] == "active"), None)
            unit = self._unit(state, shell, head)
            if unit["identity_revision"] != expected:
                return {"code": "stale_identity_revision", "identity": identity,
                        "expected_identity_revision": expected, "current_identity_revision": unit["identity_revision"]}
            del unit["identity"]
            return unit
        return self._read_unit(select, unavailable="receiver_unavailable")

    def history_metadata(self, since_day):
        w.day(since_day)
        return self._read_unit(lambda state, now: history.list_days(
            state["history_days"], state["history_observed_since"], since_day, now), unavailable="history_unavailable", reconcile=False)

    def history_day(self, day):
        w.day(day)
        def select(state, now):
            meta = history.list_days(state["history_days"], state["history_observed_since"], day, now)
            if any(row["utc_day"] == day for row in meta["days"]):
                return history.get_day(state["history_days"], day)
            return {"code": "day_unavailable", "utc_day": day}
        return self._read_unit(select, unavailable="history_unavailable", reconcile=False)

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
                generation = state["authority_generation"]
                with permanent_status_checks():
                    w.require(generation["digest"] == head.digest, "status_generation_conflict")
                    cutover = state["authority_changed_at"]
                    w.require(cutover is None or w.timestamp(tbs["observed_at"]) > w.timestamp(cutover) + schema.SKEW,
                              "status_generation_unproven")
                before = next((row.copy() for row in state["heads"] if _identity(row) == key), None)
                before_episodes = _episodes(state, candidate)
                if (before and before["state"] == "active" and before["generation"] == generation
                        and before["revision"] == candidate["revision"] and before["digest"] != digest):
                    _day(state, now)
                    _security(state, now, before, retained=True)
                    actual = next(row for row in state["heads"] if _identity(row) == key)
                    changes.setdefault("authority_changed", set()).add(_invalidate(actual, "authority_changed", head))
                    next(row for row in state["shells"] if _identity(row) == key)["presentation_state"] = "security_invalidated"
                    _write(mesh, state)
                    _notify(self.home, state, head, changes)
                    return "verification_conflict"
                duplicate, invalidated, updated = self._accept(state, candidate, tbs, now, ingress, head)
                if invalidated:
                    changes.setdefault("rotated", set()).add(invalidated)
                if changed or updated:
                    _write(mesh, state)
                else:
                    # A former rename may have succeeded before fsync failed.
                    os.fsync(mesh)
            _PROJECTIONS[self.home][key] = (digest, tbs)
            _notify(self.home, state, head, changes)
            if not duplicate:
                shell = next(row for row in state["shells"] if _identity(row) == key)
                unit = self._unit(state, shell, candidate)
                hints = wake.dispositions(candidate, before, candidate, before_episodes, _episodes(state, candidate), now)
                enqueue(self.home, EVENT_VERIFIED, projection.verified_hint(unit, hints))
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
                w.require(exact["invalidated_reason"] != "authority_changed"
                          or state["authority_generation"]["state_revision"] > exact["generation"]["state_revision"],
                          "invalidated_status")
                if exact["digest"] == candidate["digest"]:
                    w.require(exact["state"] == "active", "invalidated_status")
                    stamp = w.ts(now)
                    if stamp > shell["last_verified_at"]:
                        _day(state, now)
                        shell["last_verified_at"] = stamp
                        _write_duplicate = True
                    else:
                        _write_duplicate = False
                    return True, None, _write_duplicate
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
                generation = state["authority_generation"]
                prior_security = (row for row in _episodes(state, candidate) if row["reason"] == "security_event")
                w.require(all(row["authority_generation"]["state_revision"] < generation["state_revision"]
                              for row in prior_security), "invalidated_status")
                wake_facts.check_anchors(shell["wake_anchors"], anchors)
            w.require(shell is not None or len(shells) < MAX_HEADS, "receiver_identity_capacity")
            _day(state, now, candidate)
        generation = state["authority_generation"]
        candidate["generation"] = generation
        candidate["tap_deadlines"] = {subject: expiry for subject, expiry in wake.tap_deadlines(tbs["wake_facts"]).items()
                                      if expiry > w.ts(now)}
        episodes = wake.current(candidate, generation, candidate["revision"], now,
                                _episodes(state, candidate), facts=tbs["wake_facts"])
        _replace_episodes(state, now, candidate, episodes)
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
            _replace_episodes(state, now, old, [])
            retired = _invalidate(old, "rotated", head)
            next(row for row in shells if _identity(row) == retired)["presentation_state"] = "offline"
        heads.append(candidate)
        heads.sort(key=_identity)
        state.update(state="ready", rebuild_started_at=None)
        return False, retired, True
