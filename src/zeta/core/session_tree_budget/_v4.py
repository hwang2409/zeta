"""Version 4 generation-aware ledger model for durable root budget mutation."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal

from ...storage_format import ACCEPTED_KEY_SETS
from ._receipts import derive_change_id, is_hex64

# from_legacy stores the migrated v1/v2 budget as generation 1 on lineage 1.
LEGACY_GENERATION_ID = 1


def _owned(row: Mapping[str, Any], incarnation: str, source: Any) -> bool:
    return (row["owner_incarnation"], row["source_session_id"], row["source_kind"]) == (
        incarnation, source.session_id, source.kind)


def window_event_id_v2(
    root: str, generation_id: int, window: str, transition: str, detail: Mapping[str, Any],
) -> str:
    identity = (
        root, generation_id, window, transition,
        detail.get("metric"), detail.get("threshold_percent"), detail.get("previous_window_id"),
    )
    return hashlib.sha256(
        b"zeta.session_tree_budget_windows_v2\0"
        + json.dumps(identity, separators=(",", ":")).encode()
    ).hexdigest()


def validate_committed_result(
    value: object,
    root_session_id: str,
    *,
    max_generation_id: int | None = None,
) -> dict[str, Any]:
    """Validate closed zeta.session_tree_budget_v4.committed object."""
    from . import (
        _MAX_LIMIT,
        BudgetSnapshot,
        BudgetWindowSnapshot,
        _count,
        _invalid,
        _object,
        _timestamp,
    )

    row = _object(value, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4.committed"])
    if (
        row["session_id"] != root_session_id
        or row["duplicate"] is not False
        or not is_hex64(row["change_id"])
        or not _count(row["configuration_revision"], 1, _MAX_LIMIT)
        or row["prior_state"] not in ("active", "cleared")
        or row["state"] not in ("active", "cleared")
        or not _timestamp(row["committed_at"])
    ):
        raise _invalid()
    state = row["state"]
    gen_id = row["generation_id"]
    cum = row["session_tree_budget"]
    win = row["session_tree_budget_window"]
    if state == "cleared":
        if gen_id is not None or cum is not None or win is not None:
            raise _invalid()
        return row
    if gen_id is None:
        # A version-3 resident ceiling change: no generation, assignments kept.
        if (row["prior_state"] != "active" or cum is not None or win is None
                or BudgetWindowSnapshot.from_wire(win).assignments is None
                or win["root_session_id"] != root_session_id):
            raise _invalid()
        return row
    if not _count(gen_id, 1, _MAX_LIMIT):
        raise _invalid()
    if max_generation_id is not None and gen_id >= max_generation_id:
        raise _invalid()
    if (cum is None) == (win is None):
        raise _invalid()
    if cum is not None:
        if BudgetSnapshot.from_wire(cum).root_session_id != root_session_id:
            raise _invalid()
    else:
        if BudgetWindowSnapshot.from_wire(win).root_session_id != root_session_id:
            raise _invalid()
    return row


@dataclass(slots=True)
class _V4Lineage:
    id: int
    mode: Literal["cumulative", "utc_day"]
    used: dict[str, int] | None = None
    updated_at: str | None = None
    current_window_id: str | None = None
    windows: dict[str, Any] | None = None

    def to_stored(self) -> dict[str, Any]:
        if self.mode == "cumulative":
            assert self.used is not None and self.updated_at is not None
            return {
                "id": self.id,
                "mode": "cumulative",
                "used": self.used,
                "updated_at": self.updated_at,
            }
        assert self.current_window_id is not None and self.windows is not None
        return {
            "id": self.id,
            "mode": "utc_day",
            "current_window_id": self.current_window_id,
            "windows": {k: v.to_stored() for k, v in sorted(self.windows.items())},
        }


@dataclass(slots=True)
class _V4Generation:
    id: int
    lineage_id: int
    status: Literal["active", "settlement_only"]
    limits: dict[str, int]
    policy: Any  # BudgetWindowPolicy | None
    admitted_turns: list[dict[str, Any]]
    in_flight_attempts: list[dict[str, Any]]
    outbox: list[dict[str, Any]]
    created_at: str

    def to_stored(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "lineage_id": self.lineage_id,
            "status": self.status,
            "limits": self.limits,
            "policy": None if self.policy is None else self.policy.to_wire(),
            "admitted_turns": sorted(self.admitted_turns, key=lambda item: item["id"]),
            "in_flight_attempts": sorted(self.in_flight_attempts, key=lambda item: item["id"]),
            "outbox": sorted(self.outbox, key=lambda item: item["event_id"]),
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class _V4Ledger:
    root: str
    state: Literal["active", "cleared"]
    configuration_revision: int
    active_generation_id: int | None
    continuation_lineage_id: int | None
    next_generation_id: int
    next_lineage_id: int
    lineages: list[_V4Lineage]
    generations: list[_V4Generation]
    last_mutation: dict[str, Any] | None
    updated_at: str
    dirty: bool = field(init=False, default=False)

    @classmethod
    def from_legacy(cls, legacy: Any, now: datetime) -> _V4Ledger:
        from . import _Bucket, _Ledger, _stamp

        if isinstance(legacy, _Ledger):
            lineage = _V4Lineage(
                id=1, mode="cumulative", used=dict(legacy.used), updated_at=legacy.updated_at,
            )
            markers = sorted(
                (
                    {
                        "id": m["id"],
                        "generation_id": 1,
                        "owner_incarnation": m["owner_incarnation"],
                        "source_session_id": m["source_session_id"],
                        "source_kind": m["source_kind"],
                        "created_at": m["created_at"],
                        "window_id": None,
                    }
                    for m in legacy.markers
                ),
                key=lambda item: item["id"],
            )
            gen = _V4Generation(
                id=1, lineage_id=1, status="active", limits=dict(legacy.limits), policy=None,
                admitted_turns=[], in_flight_attempts=markers, outbox=[], created_at=legacy.updated_at,
            )
            ledger = cls(
                root=legacy.root, state="active", configuration_revision=0,
                active_generation_id=1, continuation_lineage_id=1,
                next_generation_id=2, next_lineage_id=2,
                lineages=[lineage], generations=[gen], last_mutation=None, updated_at=legacy.updated_at,
            )
            ledger.dirty = True
            return ledger
        # _WindowLedger (v2). A resident version-3 ledger never becomes a generation ledger.
        if legacy.version != 2:
            from . import BudgetError

            raise BudgetError("resident session tree budget cannot migrate to version 4")
        buckets = {k: _Bucket(dict(b.used), b.updated_at) for k, b in legacy.windows.items()}
        updated_at = max((b.updated_at for b in buckets.values()), default=_stamp(now))
        lineage = _V4Lineage(
            id=1, mode="utc_day", current_window_id=legacy.current, windows=buckets,
        )
        markers = sorted(
            (
                {
                    "id": m["id"],
                    "generation_id": 1,
                    "owner_incarnation": m["owner_incarnation"],
                    "source_session_id": m["source_session_id"],
                    "source_kind": m["source_kind"],
                    "created_at": m["created_at"],
                    "window_id": m["window_id"],
                }
                for m in legacy.markers
            ),
            key=lambda item: item["id"],
        )
        outbox = []
        for row in legacy.outbox:
            converted = {**row, "generation_id": 1}
            converted["event_id"] = window_event_id_v2(
                legacy.root, 1, row["window_id"], row["transition"], converted,
            )
            outbox.append(converted)
        outbox.sort(key=lambda item: item["event_id"])
        gen = _V4Generation(
            id=1, lineage_id=1, status="active", limits=dict(legacy.limits), policy=legacy.policy,
            admitted_turns=[], in_flight_attempts=markers, outbox=outbox, created_at=updated_at,
        )
        ledger = cls(
            root=legacy.root, state="active", configuration_revision=0,
            active_generation_id=1, continuation_lineage_id=1,
            next_generation_id=2, next_lineage_id=2,
            lineages=[lineage], generations=[gen], last_mutation=None, updated_at=updated_at,
        )
        ledger.dirty = True
        return ledger

    @classmethod
    def parse(cls, value: object, root: str) -> _V4Ledger:
        from . import (
            _MAX_ATTEMPT_TOKENS,
            _MAX_LIMIT,
            _METRICS,
            _UUID,
            BudgetCounters,
            BudgetSource,
            BudgetWindowPolicy,
            _attempt_slot,
            _Bucket,
            _count,
            _invalid,
            _matches,
            _object,
            _timestamp,
            _window_date,
            parse_window_event,
        )

        data = _object(value, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4"])
        if (
            not _count(data["version"], 4, 4)
            or data["root_session_id"] != root
            or data["state"] not in ("active", "cleared")
            or not _count(data["configuration_revision"], 0, _MAX_LIMIT)
            or not _count(data["next_generation_id"], 1, _MAX_LIMIT)
            or not _count(data["next_lineage_id"], 1, _MAX_LIMIT)
            or not _timestamp(data["updated_at"])
            or type(data["lineages"]) is not list
            or type(data["generations"]) is not list
        ):
            raise _invalid()
        state: Literal["active", "cleared"] = data["state"]
        config_rev: int = data["configuration_revision"]
        next_gen_id: int = data["next_generation_id"]
        next_lin_id: int = data["next_lineage_id"]
        active_gen_id = data["active_generation_id"]
        cont_lin_id = data["continuation_lineage_id"]
        updated_at: str = data["updated_at"]

        last_mut = data["last_mutation"]
        if config_rev == 0:
            if last_mut is not None:
                raise _invalid()
        else:
            if last_mut is None:
                raise _invalid()
            lm = _object(last_mut, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4.last_mutation"])
            if not is_hex64(lm["operation_digest"]) or not is_hex64(lm["request_identity_digest"]):
                raise _invalid()
            committed = validate_committed_result(
                lm["committed"], root, max_generation_id=next_gen_id,
            )
            if (
                committed["configuration_revision"] != config_rev
                or committed["state"] != state
                or committed["generation_id"] != active_gen_id
            ):
                raise _invalid()

        # Parse lineages sorted strictly ascending by numeric id.
        lineages: list[_V4Lineage] = []
        lineage_map: dict[int, _V4Lineage] = {}
        prev_lid = 0
        for raw_lin in data["lineages"]:
            if type(raw_lin) is not dict:
                raise _invalid()
            mode = raw_lin.get("mode")
            if mode == "cumulative":
                lin = _object(raw_lin, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4.lineage_cumulative"])
                lid = lin["id"]
                used = _object(lin["used"], *_METRICS)
                if (
                    not _count(lid, 1, next_lin_id - 1)
                    or lid <= prev_lid
                    or not _timestamp(lin["updated_at"])
                ):
                    raise _invalid()
                parsed_lin = _V4Lineage(id=lid, mode="cumulative", used=used, updated_at=lin["updated_at"])
            elif mode == "utc_day":
                lin = _object(raw_lin, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4.lineage_utc_day"])
                lid = lin["id"]
                cur = lin["current_window_id"]
                raw_windows = lin["windows"]
                _window_date(cur)
                if (
                    not _count(lid, 1, next_lin_id - 1)
                    or lid <= prev_lid
                    or type(raw_windows) is not dict
                    or cur not in raw_windows
                ):
                    raise _invalid()
                buckets: dict[str, _Bucket] = {}
                for w_id, w_val in raw_windows.items():
                    _window_date(w_id)
                    if w_id > cur:
                        raise _invalid()
                    b_row = _object(w_val, "used", "updated_at")
                    buckets[w_id] = _Bucket(_object(b_row["used"], *_METRICS), b_row["updated_at"])
                parsed_lin = _V4Lineage(id=lid, mode="utc_day", current_window_id=cur, windows=buckets)
            else:
                raise _invalid()
            prev_lid = lid
            lineages.append(parsed_lin)
            lineage_map[lid] = parsed_lin

        # Parse generations sorted strictly ascending by numeric id.
        generations: list[_V4Generation] = []
        gen_map: dict[int, _V4Generation] = {}
        prev_gid = 0
        active_gens: list[_V4Generation] = []
        global_turn_ids: set[str] = set()
        global_marker_ids: set[str] = set()
        global_slots: set[tuple[str, str]] = set()
        global_event_ids: set[str] = set()

        # Track per-lineage in-flight counts and referenced windows.
        cum_in_flight: dict[int, int] = {}
        win_in_flight: dict[tuple[int, str], int] = {}
        win_latest_marker: dict[tuple[int, str], str] = {}
        win_referenced: dict[int, set[str]] = {
            lid: set() for lid, lin in lineage_map.items() if lin.mode == "utc_day"
        }

        for raw_gen in data["generations"]:
            gen_row = _object(raw_gen, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4.generation"])
            gid = gen_row["id"]
            lid = gen_row["lineage_id"]
            g_status = gen_row["status"]
            limits = _object(gen_row["limits"], *_METRICS)
            raw_policy = gen_row["policy"]
            turns = gen_row["admitted_turns"]
            markers = gen_row["in_flight_attempts"]
            outbox = gen_row["outbox"]
            created_at = gen_row["created_at"]
            if (
                not _count(gid, 1, next_gen_id - 1)
                or gid <= prev_gid
                or lid not in lineage_map
                or g_status not in ("active", "settlement_only")
                or not all(_count(v, 1, _MAX_LIMIT) for v in limits.values())
                or type(turns) is not list
                or type(markers) is not list
                or type(outbox) is not list
                or not _timestamp(created_at)
            ):
                raise _invalid()
            lin = lineage_map[lid]
            if raw_policy is None:
                if lin.mode != "cumulative" or outbox:
                    raise _invalid()
                policy = None
            else:
                if lin.mode != "utc_day":
                    raise _invalid()
                policy = BudgetWindowPolicy.from_mapping(raw_policy)

            # Validate admitted_turns (sorted by hex id).
            prev_tid = ""
            for raw_turn in turns:
                t = _object(raw_turn, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4.admitted_turn"])
                tid = t["id"]
                BudgetSource(t["source_session_id"], t["source_kind"])
                if (
                    not _matches(tid, _UUID)
                    or tid <= prev_tid
                    or tid in global_turn_ids
                    or t["generation_id"] != gid
                    or t["lineage_id"] != lid
                    or not _matches(t["owner_incarnation"], _UUID)
                    or not _timestamp(t["created_at"])
                ):
                    raise _invalid()
                prev_tid = tid
                global_turn_ids.add(tid)

            # Validate in_flight_attempts markers (sorted by hex id).
            prev_mid = ""
            for raw_marker in markers:
                m = _object(raw_marker, *ACCEPTED_KEY_SETS["zeta.session_tree_budget_v4.marker"])
                mid = m["id"]
                src = BudgetSource(m["source_session_id"], m["source_kind"])
                slot = _attempt_slot(src.session_id, src.kind)
                if (
                    not _matches(mid, _UUID)
                    or mid <= prev_mid
                    or mid in global_marker_ids
                    or m["generation_id"] != gid
                    or not _matches(m["owner_incarnation"], _UUID)
                    or not _timestamp(m["created_at"])
                    or slot in global_slots
                ):
                    raise _invalid()
                w_id = m["window_id"]
                if policy is None:
                    if w_id is not None or m["created_at"] > lin.updated_at:
                        raise _invalid()
                    cum_in_flight[lid] = cum_in_flight.get(lid, 0) + 1
                else:
                    assert lin.windows is not None
                    _window_date(w_id)
                    if w_id not in lin.windows or m["created_at"][:10] != w_id:
                        raise _invalid()
                    win_in_flight[(lid, w_id)] = win_in_flight.get((lid, w_id), 0) + 1
                    win_latest_marker[(lid, w_id)] = max(win_latest_marker.get((lid, w_id), ""), m["created_at"])
                    win_referenced[lid].add(w_id)
                prev_mid = mid
                global_marker_ids.add(mid)
                global_slots.add(slot)

            # Validate outbox rows (v2 only, sorted by event_id).
            prev_eid = ""
            renewals: set[str] = set()
            for event in outbox:
                if type(event) is not dict or "generation_id" not in event:
                    raise _invalid()
                snap = parse_window_event(event)
                eid = event["event_id"]
                w_id = snap.window_id
                assert lin.windows is not None and policy is not None
                bucket = lin.windows.get(w_id)
                if (
                    event["generation_id"] != gid
                    or eid <= prev_eid
                    or eid in global_event_ids
                    or bucket is None
                    or snap.root_session_id != root
                    or snap.limits != BudgetCounters(**limits)
                    or snap.warning_percents != policy.warning_percents
                    or snap.updated_at > bucket.updated_at
                    or any(getattr(snap.used, metric) > bucket.used[metric] for metric in _METRICS)
                ):
                    raise _invalid()
                if event["transition"] == "renewal":
                    if w_id in renewals:
                        raise _invalid()
                    renewals.add(w_id)
                prev_eid = eid
                global_event_ids.add(eid)
                win_referenced[lid].add(w_id)

            gen = _V4Generation(
                id=gid, lineage_id=lid, status=g_status, limits=limits, policy=policy,
                admitted_turns=turns, in_flight_attempts=markers, outbox=outbox, created_at=created_at,
            )
            prev_gid = gid
            generations.append(gen)
            gen_map[gid] = gen
            if g_status == "active":
                active_gens.append(gen)

        # Validate active/cleared invariants & continuation_lineage_id.
        if state == "active":
            if len(active_gens) != 1 or active_gen_id != active_gens[0].id:
                raise _invalid()
            if cont_lin_id != active_gens[0].lineage_id:
                raise _invalid()
        else:
            if active_gens or active_gen_id is not None:
                raise _invalid()
            if cont_lin_id is None:
                if lineages:
                    raise _invalid()
            elif cont_lin_id not in lineage_map:
                raise _invalid()

        # Every lineage must be referenced by a generation or be continuation_lineage_id.
        referenced_lineages = {g.lineage_id for g in generations}
        if cont_lin_id is not None:
            referenced_lineages.add(cont_lin_id)
        if set(lineage_map) != referenced_lineages:
            raise _invalid()

        # Validate lineage counters and utc_day bucket retention.
        for lin in lineages:
            if lin.mode == "cumulative":
                assert lin.used is not None
                in_flight = cum_in_flight.get(lin.id, 0)
                if (
                    not _count(lin.used["requests"], in_flight, _MAX_LIMIT)
                    or not _count(lin.used["provider_turns"], 0, _MAX_LIMIT)
                    or not _count(
                        lin.used["tokens"], 0, (lin.used["requests"] - in_flight) * _MAX_ATTEMPT_TOKENS
                    )
                ):
                    raise _invalid()
            else:
                assert lin.current_window_id is not None and lin.windows is not None
                expected_windows = {lin.current_window_id, *win_referenced[lin.id]}
                if set(lin.windows) != expected_windows:
                    raise _invalid()
                for w_id, bucket in lin.windows.items():
                    in_flight = win_in_flight.get((lin.id, w_id), 0)
                    bucket.validate(
                        w_id, lin.current_window_id, None, in_flight, allow_over_limit=True,
                    )
                    if in_flight and bucket.updated_at < win_latest_marker[(lin.id, w_id)]:
                        raise _invalid()

        return cls(
            root=root, state=state, configuration_revision=config_rev,
            active_generation_id=active_gen_id, continuation_lineage_id=cont_lin_id,
            next_generation_id=next_gen_id, next_lineage_id=next_lin_id,
            lineages=lineages, generations=generations,
            last_mutation=last_mut, updated_at=updated_at,
        )

    def lineage(self, lineage_id: int) -> _V4Lineage | None:
        return next((lin for lin in self.lineages if lin.id == lineage_id), None)

    def generation(self, generation_id: int) -> _V4Generation | None:
        return next((gen for gen in self.generations if gen.id == generation_id), None)

    def active_generation(self) -> _V4Generation | None:
        if self.active_generation_id is None:
            return None
        return self.generation(self.active_generation_id)

    def all_outbox(self) -> tuple[dict[str, Any], ...]:
        rows: list[dict[str, Any]] = []
        for gen in self.generations:
            rows.extend(gen.outbox)
        return tuple(rows)

    def _lineage_in_flight(self, lineage_id: int, window_id: str | None = None) -> int:
        count = 0
        for gen in self.generations:
            if gen.lineage_id != lineage_id:
                continue
            if window_id is None:
                count += len(gen.in_flight_attempts)
            else:
                count += sum(1 for m in gen.in_flight_attempts if m["window_id"] == window_id)
        return count

    def generation_snapshot(self, gen: _V4Generation, window: str | None = None) -> Any:
        from . import (
            _DAY,
            _METRICS,
            _WARNING_PERCENT,
            BudgetCounters,
            BudgetSnapshot,
            BudgetWindowSnapshot,
            _crossed,
            _window_date,
        )

        lin = self.lineage(gen.lineage_id)
        assert lin is not None
        if gen.policy is None:
            assert lin.used is not None and lin.updated_at is not None
            crossed = _crossed(lin.used, gen.limits)
            exhausted = tuple(crossed["exhausted"])
            return BudgetSnapshot(
                self.root,
                "exhausted" if exhausted else "warning" if crossed["warning"] else "active",
                _WARNING_PERCENT,
                BudgetCounters(**gen.limits),
                BudgetCounters(**lin.used),
                BudgetCounters(**{m: max(0, gen.limits[m] - lin.used[m]) for m in _METRICS}),
                exhausted,
                self._lineage_in_flight(lin.id),
                lin.updated_at,
            )
        assert lin.current_window_id is not None and lin.windows is not None
        w_id = window or lin.current_window_id
        bucket = lin.windows[w_id]
        used = bucket.used
        exhausted = tuple(m for m in _METRICS if used[m] >= gen.limits[m])
        percent = max(used[m] * 100 // gen.limits[m] for m in _METRICS)
        start, end = w_id, (_window_date(w_id) + _DAY).isoformat()
        return BudgetWindowSnapshot(
            self.root,
            "exhausted" if exhausted else "warning" if percent >= gen.policy.warning_percents[0] else "active",
            gen.policy.kind,
            w_id,
            f"{start}T00:00:00Z",
            f"{end}T00:00:00Z",
            gen.policy.warning_percents,
            BudgetCounters(**gen.limits),
            BudgetCounters(**used),
            BudgetCounters(**{m: max(0, gen.limits[m] - used[m]) for m in _METRICS}),
            exhausted,
            self._lineage_in_flight(lin.id, w_id),
            bucket.updated_at,
            next((p for p in gen.policy.warning_percents if p > percent), None) if not exhausted else None,
        )

    def active_snapshot(self) -> Any:
        gen = self.active_generation()
        return None if gen is None else self.generation_snapshot(gen)

    def advance(self, now: datetime) -> None:
        from . import _METRICS, _Bucket, _stamp, _window_date

        observed = _stamp(now)
        day = now.date().isoformat()
        _window_date(day)
        active = self.active_generation()
        for lin in self.lineages:
            if lin.mode != "utc_day":
                continue
            assert lin.current_window_id is not None and lin.windows is not None
            if day <= lin.current_window_id:
                continue
            skipped = (_window_date(day) - _window_date(lin.current_window_id)).days - 1
            previous = lin.current_window_id
            lin.current_window_id = day
            stamp = max(self.updated_at, observed)
            self.updated_at = stamp
            lin.windows[day] = _Bucket(dict.fromkeys(_METRICS, 0), stamp)
            self.dirty = True
            if active is not None and active.lineage_id == lin.id:
                snap = self.generation_snapshot(active, day)
                self._emit_outbox(active, "renewal", snap, previous_window_id=previous, skipped_windows=skipped)

    def _emit_outbox(self, gen: _V4Generation, transition: str, snapshot: Any, **detail: Any) -> None:
        row = {
            "generation_id": gen.id,
            "transition": transition,
            "event_id": window_event_id_v2(self.root, gen.id, snapshot.window_id, transition, detail),
            "window_id": snapshot.window_id,
            "session_tree_budget_window": snapshot.to_wire(),
            **detail,
        }
        gen.outbox.append(row)
        gen.outbox.sort(key=lambda item: item["event_id"])

    def tick(self, lineage_id: int, now: datetime, *, window: str | None = None) -> str:
        from . import _stamp

        self.dirty = True
        observed = _stamp(now)
        lin = self.lineage(lineage_id)
        assert lin is not None
        if lin.mode == "cumulative":
            assert lin.updated_at is not None
            lin.updated_at = max(lin.updated_at, observed)
            self.updated_at = max(self.updated_at, lin.updated_at)
            return lin.updated_at
        assert lin.current_window_id is not None and lin.windows is not None
        w_id = window or lin.current_window_id
        bucket = lin.windows[w_id]
        bucket.updated_at = max(bucket.updated_at, observed)
        self.updated_at = max(self.updated_at, bucket.updated_at)
        return bucket.updated_at

    def charge(
        self, gen: _V4Generation, metric: str, amount: int, source: Any, now: datetime,
        *, window: str | None = None,
    ) -> Any:
        from . import _CROSSINGS, _METRICS, BudgetCrossing, BudgetUpdate, _crossed

        lin = self.lineage(gen.lineage_id)
        assert lin is not None
        if gen.policy is None:
            assert lin.used is not None
            self.tick(lin.id, now)
            before = _crossed(lin.used, gen.limits)
            lin.used[metric] += amount
            after = _crossed(lin.used, gen.limits)
            gen_snap = self.generation_snapshot(gen)
            crossings = tuple(
                BudgetCrossing(m, kind, source, snapshot=gen_snap)
                for m in _METRICS for kind in _CROSSINGS
                if m in after[kind] and m not in before[kind]
            )
            return BudgetUpdate(self.active_snapshot(), crossings, configuration_revision=self.configuration_revision)
        assert lin.current_window_id is not None and lin.windows is not None
        w_id = window or lin.current_window_id
        self.tick(lin.id, now, window=w_id)
        used = lin.windows[w_id].used
        limit = gen.limits[metric]
        before_val = used[metric]
        used[metric] += amount
        snap = self.generation_snapshot(gen, w_id)
        detail = {"metric": metric, "source_session_id": source.session_id, "source_kind": source.kind}
        for threshold in gen.policy.warning_percents:
            if before_val * 100 < limit * threshold <= used[metric] * 100:
                self._emit_outbox(gen, "warning", snap, threshold_percent=threshold, **detail)
        if before_val < limit <= used[metric]:
            self._emit_outbox(gen, "exhausted", snap, **detail)
        return BudgetUpdate(self.active_snapshot(), (), configuration_revision=self.configuration_revision)

    def used_for(self, gen: _V4Generation) -> dict[str, int]:
        lin = self.lineage(gen.lineage_id)
        assert lin is not None
        if lin.mode == "cumulative":
            assert lin.used is not None
            return lin.used
        assert lin.current_window_id is not None and lin.windows is not None
        return lin.windows[lin.current_window_id].used

    def all_markers(self) -> list[dict[str, Any]]:
        markers: list[dict[str, Any]] = []
        for gen in self.generations:
            markers.extend(gen.in_flight_attempts)
        return markers

    # Per-operation accounting. Leases issued before from_legacy carry no IDs:
    # their markers moved into LEGACY_GENERATION_ID, and their turns have no
    # stored reference, so they stay on that generation while it exists.

    def admit_turn(self, owner: Any, source: Any, now: datetime) -> Any:
        from . import BudgetRefusal, BudgetUpdate, TurnLease

        if self.state == "cleared":
            return TurnLease(owner, source, BudgetUpdate(None, configuration_revision=self.configuration_revision))
        gen = self.active_generation()
        assert gen is not None
        used = self.used_for(gen)
        if any(used[m] >= gen.limits[m] for m in ("tokens", "provider_turns")):
            raise BudgetRefusal("exhausted", self.generation_snapshot(gen))
        update = self.charge(gen, "provider_turns", 1, source, now)
        ref_id = uuid.uuid4().hex
        gen.admitted_turns.append({
            "id": ref_id, "generation_id": gen.id, "lineage_id": gen.lineage_id,
            "owner_incarnation": owner._incarnation, "source_session_id": source.session_id,
            "source_kind": source.kind, "created_at": self.updated_at,
        })
        gen.admitted_turns.sort(key=lambda item: item["id"])
        return TurnLease(owner, source, update, turn_ref_id=ref_id, generation_id=gen.id, lineage_id=gen.lineage_id)

    def _turn_generation(self, turn: Any, incarnation: str) -> _V4Generation | None:
        """The generation that admitted ``turn``; None for a disabled lease."""
        from . import BudgetError, BudgetGenerationRetiredError

        if turn.turn_ref_id is None:
            if turn.update.snapshot is None:
                return None
            gen = self.generation(LEGACY_GENERATION_ID)
            if gen is None:
                raise BudgetGenerationRetiredError("legacy turn admission generation was retired")
            return gen
        gen = self.generation(turn.generation_id)
        if gen is None or gen.lineage_id != turn.lineage_id:
            raise BudgetError("admitted turn generation missing or mismatched")
        ref = next((item for item in gen.admitted_turns if item["id"] == turn.turn_ref_id), None)
        if ref is None or not _owned(ref, incarnation, turn.source) or (
            ref["generation_id"], ref["lineage_id"]) != (turn.generation_id, turn.lineage_id):
            raise BudgetError("admitted turn reference missing or mismatched")
        return gen

    def admit_attempt(self, owner: Any, turn: Any, now: datetime) -> Any:
        from . import AttemptLease, BudgetRefusal, BudgetUpdate, _attempt_slot

        gen = self._turn_generation(turn, owner._incarnation)
        if gen is None:
            return AttemptLease(owner, None, turn.source, BudgetUpdate(None, configuration_revision=self.configuration_revision))
        used = self.used_for(gen)
        if any(used[m] >= gen.limits[m] for m in ("tokens", "requests")):
            raise BudgetRefusal("exhausted", self.generation_snapshot(gen))
        slot = _attempt_slot(turn.source.session_id, turn.source.kind)
        if any(_attempt_slot(m["source_session_id"], m["source_kind"]) == slot for m in self.all_markers()):
            raise BudgetRefusal("in_flight", self.generation_snapshot(gen))
        lin = self.lineage(gen.lineage_id)
        assert lin is not None
        window_id = None if lin.mode == "cumulative" else lin.current_window_id
        attempt_id = uuid.uuid4().hex
        gen.in_flight_attempts.append({
            "id": attempt_id, "generation_id": gen.id, "owner_incarnation": owner._incarnation,
            "source_session_id": turn.source.session_id, "source_kind": turn.source.kind,
            "created_at": self.tick(lin.id, now, window=window_id), "window_id": window_id,
        })
        gen.in_flight_attempts.sort(key=lambda item: item["id"])
        update = self.charge(gen, "requests", 1, turn.source, now, window=window_id)
        return AttemptLease(owner, attempt_id, turn.source, update, generation_id=gen.id, lineage_id=gen.lineage_id)

    def settle(self, lease: Any, incarnation: str, tokens: int, error: Exception | None, now: datetime) -> Any:
        """Charge and remove the lease's marker; a lease without IDs predates migration."""
        from . import BudgetError, BudgetUpdate

        if lease.generation_id is None:
            gen = next((g for g in self.generations if any(m["id"] == lease._id for m in g.in_flight_attempts)), None)
        else:
            gen = self.generation(lease.generation_id)
            if gen is None or gen.lineage_id != lease.lineage_id:
                raise BudgetError("attempt lease generation mismatch")
        for index, marker in enumerate(gen.in_flight_attempts if gen is not None else ()):
            if marker["id"] == lease._id:
                assert gen is not None
                if not _owned(marker, incarnation, lease.source) or (
                        lease.generation_id is not None and marker["generation_id"] != lease.generation_id):
                    raise BudgetError("attempt lease marker mismatch")
                del gen.in_flight_attempts[index]
                update = self.charge(gen, "tokens", tokens, lease.source, now, window=marker["window_id"])
                self.collect()
                if error is not None:
                    raise error
                return update
        if any(m["id"] == lease._id for m in self.all_markers()):
            raise BudgetError("attempt lease marker belongs to another generation")
        return BudgetUpdate(self.active_snapshot(), configuration_revision=self.configuration_revision)

    def retire_turn(self, turn: Any, incarnation: str, now: datetime) -> None:
        from . import BudgetError, _stamp

        gen = self.generation(turn.generation_id)
        if gen is None or gen.lineage_id != turn.lineage_id:
            raise BudgetError("turn lease generation mismatch")
        for index, ref in enumerate(gen.admitted_turns):
            if ref["id"] == turn.turn_ref_id:
                if not _owned(ref, incarnation, turn.source) or (
                        ref["generation_id"], ref["lineage_id"]) != (turn.generation_id, turn.lineage_id):
                    raise BudgetError("turn lease reference mismatch")
                del gen.admitted_turns[index]
                self.updated_at = max(self.updated_at, _stamp(now))
                self.dirty = True
                self.collect()
                return
        raise BudgetError("turn lease reference not found")

    def foreign_incarnations(self, incarnation: str) -> frozenset[str]:
        return frozenset(
            item["owner_incarnation"]
            for gen in self.generations
            for item in (*gen.in_flight_attempts, *gen.admitted_turns)
            if item["owner_incarnation"] != incarnation
        )

    def retire_dead(self, dead: frozenset[str], now: datetime) -> Any:
        from . import _stamp

        changed = False
        for gen in self.generations:
            live_turns = [t for t in gen.admitted_turns if t["owner_incarnation"] not in dead]
            live_markers = [m for m in gen.in_flight_attempts if m["owner_incarnation"] not in dead]
            removed_markers = [m for m in gen.in_flight_attempts if m["owner_incarnation"] in dead]
            if len(live_turns) != len(gen.admitted_turns) or removed_markers:
                changed = True
                lin = self.lineage(gen.lineage_id)
                if lin is not None and lin.mode == "utc_day":
                    for window in {m["window_id"] for m in removed_markers if m["window_id"] is not None}:
                        self.tick(lin.id, now, window=window)
                elif lin is not None and removed_markers:
                    self.tick(lin.id, now)
                gen.admitted_turns = live_turns
                gen.in_flight_attempts = live_markers
        if changed:
            self.updated_at = max(self.updated_at, _stamp(now))
            self.dirty = True
            self.collect()
        return self.active_snapshot()

    def collect(self) -> None:
        kept_gens = [
            gen for gen in self.generations
            if gen.status == "active" or gen.admitted_turns or gen.in_flight_attempts or gen.outbox
        ]
        if len(kept_gens) != len(self.generations):
            self.generations = kept_gens
            self.dirty = True
        referenced = {gen.lineage_id for gen in self.generations}
        if self.continuation_lineage_id is not None:
            referenced.add(self.continuation_lineage_id)
        kept_lineages = [lin for lin in self.lineages if lin.id in referenced]
        if len(kept_lineages) != len(self.lineages):
            self.lineages = kept_lineages
            self.dirty = True

    def prune(self) -> None:
        for lin in self.lineages:
            if lin.mode != "utc_day":
                continue
            assert lin.current_window_id is not None and lin.windows is not None
            keep = {lin.current_window_id}
            for gen in self.generations:
                if gen.lineage_id != lin.id:
                    continue
                keep.update(m["window_id"] for m in gen.in_flight_attempts if m["window_id"] is not None)
                keep.update(e["window_id"] for e in gen.outbox)
            lin.windows = {k: lin.windows[k] for k in sorted(keep)}

    def apply_config(
        self,
        request: Any,  # BudgetConfig | None
        operation_digest: str,
        request_identity_digest: str,
        now: datetime,
    ) -> dict[str, Any]:
        from . import _METRICS, _Bucket, _stamp, _window_date

        self.advance(now)
        prior_state = self.state
        stamp = max(self.updated_at, _stamp(now))
        self.updated_at = stamp
        new_rev = self.configuration_revision + 1

        for gen in self.generations:
            if gen.status == "active":
                gen.status = "settlement_only"

        if request is None:
            self.state = "cleared"
            self.active_generation_id = None
            new_gen_id: int | None = None
            cum_snap: dict[str, Any] | None = None
            win_snap: dict[str, Any] | None = None
        else:
            requested_mode = "utc_day" if request.window is not None else "cumulative"
            cont = self.lineage(self.continuation_lineage_id) if self.continuation_lineage_id is not None else None
            if cont is not None and cont.mode == requested_mode:
                lineage = cont
            else:
                lid = self.next_lineage_id
                self.next_lineage_id += 1
                if requested_mode == "cumulative":
                    lineage = _V4Lineage(
                        id=lid, mode="cumulative", used=dict.fromkeys(_METRICS, 0), updated_at=stamp,
                    )
                else:
                    day = now.date().isoformat()
                    _window_date(day)
                    lineage = _V4Lineage(
                        id=lid, mode="utc_day", current_window_id=day,
                        windows={day: _Bucket(dict.fromkeys(_METRICS, 0), stamp)},
                    )
                self.lineages.append(lineage)
                self.lineages.sort(key=lambda item: item.id)
            gid = self.next_generation_id
            self.next_generation_id += 1
            new_gen = _V4Generation(
                id=gid,
                lineage_id=lineage.id,
                status="active",
                limits=asdict(request.limits._counters()),
                policy=request.window,
                admitted_turns=[],
                in_flight_attempts=[],
                outbox=[],
                created_at=stamp,
            )
            self.generations.append(new_gen)
            self.generations.sort(key=lambda item: item.id)
            self.state = "active"
            self.active_generation_id = gid
            self.continuation_lineage_id = lineage.id
            new_gen_id = gid
            snap = self.generation_snapshot(new_gen)
            if request.window is None:
                cum_snap, win_snap = snap.to_wire(), None
            else:
                cum_snap, win_snap = None, snap.to_wire()

        self.collect()
        self.prune()
        change_id = derive_change_id(self.root, operation_digest, new_rev)
        committed = {
            "session_id": self.root,
            "duplicate": False,
            "change_id": change_id,
            "configuration_revision": new_rev,
            "prior_state": prior_state,
            "state": self.state,
            "generation_id": new_gen_id,
            "session_tree_budget": cum_snap,
            "session_tree_budget_window": win_snap,
            "committed_at": stamp,
        }
        self.configuration_revision = new_rev
        self.last_mutation = {
            "operation_digest": operation_digest,
            "request_identity_digest": request_identity_digest,
            "committed": committed,
        }
        self.dirty = True
        return committed

    def encode(self) -> bytes:
        from . import _ledger_bytes

        self.prune()
        payload = {
            "version": 4,
            "root_session_id": self.root,
            "state": self.state,
            "configuration_revision": self.configuration_revision,
            "active_generation_id": self.active_generation_id,
            "continuation_lineage_id": self.continuation_lineage_id,
            "next_generation_id": self.next_generation_id,
            "next_lineage_id": self.next_lineage_id,
            "lineages": [lin.to_stored() for lin in sorted(self.lineages, key=lambda item: item.id)],
            "generations": [gen.to_stored() for gen in sorted(self.generations, key=lambda item: item.id)],
            "last_mutation": self.last_mutation,
            "updated_at": self.updated_at,
        }
        return _ledger_bytes(payload, canonical=True)

    def encode_checked(self) -> tuple[bytes, int]:
        raw = self.encode()
        return raw, len(raw)
