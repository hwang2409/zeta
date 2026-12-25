"""Legacy v1/v2 and resident v3 (optionally signed) session-tree budget ledgers and event parsers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Literal

from ...storage_format import ACCEPTED_KEY_SETS
from ._receipts import is_hex64
from ._resident import (
    RESIDENT_ASSIGNMENT_LIMIT,
    ResidentAssignmentSnapshot,
    project_assignment_snapshot,
    project_publication_bytes,
    validate_assignment_ids,
    validate_reconciliation_list,
)
from ._v4 import window_event_id_v2

_DAY = timedelta(days=1)


def _window_date(value: object) -> date:
    from . import _invalid

    if type(value) is str and len(value) == 10:
        try:
            day = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            # Every admitted day must have a representable exclusive end.
            if day != date.max and day.isoformat() == value:
                return day
    raise _invalid()


def _window_event_id(root: str, window: str, transition: str, detail: dict) -> str:
    identity = (root, window, transition, detail.get("metric"),
                detail.get("threshold_percent"), detail.get("previous_window_id"))
    return hashlib.sha256(b"zeta.session_tree_budget_windows_v1\0" + json.dumps(
        identity, separators=(",", ":"),
    ).encode()).hexdigest()


def _crossed(used: dict, limits: dict) -> dict[str, list[Any]]:
    from . import _METRICS, _WARNING_PERCENT

    return {
        "warning": [m for m in _METRICS if used[m] * 100 >= limits[m] * _WARNING_PERCENT],
        "exhausted": [m for m in _METRICS if used[m] >= limits[m]],
    }


@dataclass(slots=True)
class _Ledger:
    root: str
    limits: dict[str, int]
    used: dict[str, int]
    markers: list[dict[str, str]]
    updated_at: str
    dirty: bool = field(init=False, default=False)

    @classmethod
    def parse(cls, value: object, root: str) -> _Ledger:
        from . import (
            _MAX_ATTEMPT_TOKENS,
            _MAX_LIMIT,
            _METRICS,
            _UUID,
            BudgetSource,
            _attempt_slot,
            _count,
            _invalid,
            _matches,
            _object,
            _timestamp,
        )

        data = _object(value, "version", "root_session_id", "limits", "used",
                       "in_flight_attempts", "crossed", "updated_at")
        updated_at = data["updated_at"]
        if (not _count(data["version"], 1, 1) or data["root_session_id"] != root
                or not _timestamp(updated_at)):
            raise _invalid()
        limits = _object(data["limits"], *_METRICS)
        used = _object(data["used"], *_METRICS)
        markers = data["in_flight_attempts"]
        if (not all(_count(v, 1, _MAX_LIMIT) for v in limits.values())
                or not _count(used["requests"], 0, limits["requests"])
                or not _count(used["provider_turns"], 0, limits["provider_turns"])
                or (used["requests"] and not used["provider_turns"])
                or type(markers) is not list or len(markers) > used["requests"]
                or not _count(used["tokens"], 0,
                              (used["requests"] - len(markers)) * _MAX_ATTEMPT_TOKENS)
                or data["crossed"] != _crossed(used, limits)):
            raise _invalid()
        slots, ids = set(), set()
        for marker in markers:
            item = _object(marker, "id", "owner_incarnation", "source_session_id",
                           "source_kind", "created_at")
            source = BudgetSource(item["source_session_id"], item["source_kind"])
            if (not _matches(item["id"], _UUID) or not _matches(item["owner_incarnation"], _UUID)
                    or not _timestamp(item["created_at"]) or item["created_at"] > updated_at
                    or _attempt_slot(source.session_id, source.kind) in slots or item["id"] in ids):
                raise _invalid()
            slots.add(_attempt_slot(source.session_id, source.kind))
            ids.add(item["id"])
        return cls(root, limits, used, markers, updated_at)

    def encode(self) -> bytes:
        from . import _ledger_bytes

        data = {
            "version": 1, "root_session_id": self.root, "limits": self.limits,
            "used": self.used, "in_flight_attempts": self.markers,
            "crossed": _crossed(self.used, self.limits), "updated_at": self.updated_at,
        }
        return _ledger_bytes(data)

    def encode_checked(self) -> tuple[bytes, int]:
        raw = self.encode()
        return raw, len(raw)

    def tick(self, now: datetime) -> str:
        from . import _stamp

        self.dirty = True
        self.updated_at = max(self.updated_at, _stamp(now))
        return self.updated_at

    def snapshot(self) -> Any:
        from . import _METRICS, _WARNING_PERCENT, BudgetCounters, BudgetSnapshot

        crossed = _crossed(self.used, self.limits)
        exhausted = tuple(crossed["exhausted"])
        return BudgetSnapshot(
            self.root, "exhausted" if exhausted else "warning" if crossed["warning"] else "active",
            _WARNING_PERCENT, BudgetCounters(**self.limits), BudgetCounters(**self.used),
            BudgetCounters(**{m: max(0, self.limits[m] - self.used[m]) for m in _METRICS}),
            exhausted, len(self.markers), self.updated_at,
        )

    def charge(self, metric: Any, amount: int, source: Any) -> Any:
        from . import _CROSSINGS, _METRICS, BudgetCrossing, BudgetUpdate

        before = _crossed(self.used, self.limits)
        self.used[metric] += amount
        after = _crossed(self.used, self.limits)
        return BudgetUpdate(self.snapshot(), tuple(
            BudgetCrossing(m, kind, source)
            for m in _METRICS for kind in _CROSSINGS
            if m in after[kind] and m not in before[kind]
        ))


_V2_KEYS = ACCEPTED_KEY_SETS["zeta.session_tree_budget_windows_v1"] - {"resident_reconciliation"}
_V3_KEYS = ACCEPTED_KEY_SETS["zeta.session_tree_budget_windows_v1"]
_RECONCILED_KEYS = ACCEPTED_KEY_SETS["zeta.session_tree_budget_v3"]
_SETTLEMENT_KEYS = (
    "attempt_id", "window_id", "observed_tokens", "daily_tokens_after", "lifetime_tokens_after", "settled_at",
)


@dataclass(slots=True)
class _Bucket:
    used: dict[str, int]
    updated_at: str
    assignment_ids: list[str] | None = None

    def validate(
        self, window: str, current: str, limits: dict | None, in_flight: int, *, allow_over_limit: bool = False,
    ) -> None:
        from . import _MAX_ATTEMPT_TOKENS, _MAX_LIMIT, _count, _invalid, _timestamp

        req_max = _MAX_LIMIT if allow_over_limit or limits is None else limits["requests"]
        turn_max = _MAX_LIMIT if allow_over_limit or limits is None else limits["provider_turns"]
        if (not _timestamp(self.updated_at) or not window <= self.updated_at[:10] <= current
                or not _count(self.used["requests"], in_flight, req_max)
                or not _count(self.used["provider_turns"], 0, turn_max)
                or not _count(self.used["tokens"], 0,
                              (self.used["requests"] - in_flight) * _MAX_ATTEMPT_TOKENS)):
            raise _invalid()

    def to_stored(self) -> dict[str, Any]:
        row: dict[str, Any] = {"used": self.used, "updated_at": self.updated_at}
        if self.assignment_ids is not None:
            row["assignment_ids"] = self.assignment_ids
        return row


@dataclass(slots=True)
class _WindowLedger:
    root: str
    limits: dict[str, int]
    policy: Any
    current: str
    windows: dict[str, _Bucket]
    markers: list[dict[str, str]]
    outbox: list[dict[str, Any]]
    version: int = 2
    assignment_limit: int | None = None
    reconciliation: list[dict[str, Any]] = field(default_factory=list)
    signed_config: dict[str, Any] | None = None
    lifetime: _Ledger | None = None
    last_token_settlement: dict[str, Any] | None = None
    dirty: bool = field(init=False, default=False)
    _observed_at: str = field(init=False, default="")

    @classmethod
    def initial(cls, root: str, limits: dict[str, int], policy: Any, now: datetime) -> _WindowLedger:
        from . import _METRICS, _stamp

        current = now.date().isoformat()
        _window_date(current)
        return cls(root, limits, policy, current,
                   {current: _Bucket(dict.fromkeys(_METRICS, 0), _stamp(now))}, [], [])

    @classmethod
    def initial_resident(cls, root: str, now: datetime) -> _WindowLedger:
        from . import _METRICS, _RESIDENT_LIMIT_DICT, RESIDENT_WINDOW_POLICY, _stamp

        current = now.date().isoformat()
        _window_date(current)
        return cls(
            root,
            dict(_RESIDENT_LIMIT_DICT),
            RESIDENT_WINDOW_POLICY,
            current,
            {current: _Bucket(dict.fromkeys(_METRICS, 0), _stamp(now), assignment_ids=[])},
            [],
            [],
            version=3,
            assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
            reconciliation=[],
        )

    @classmethod
    def parse(cls, value: object, root: str) -> _WindowLedger:
        from . import (
            _MAX_BYTES,
            _MAX_LIMIT,
            _METRICS,
            _RESIDENT_LIMIT_DICT,
            RESIDENT_WINDOW_POLICY,
            BudgetWindowPolicy,
            _count,
            _invalid,
            _object,
            _timestamp,
        )

        if type(value) is not dict:
            raise _invalid()
        version = value.get("version")
        reconciled = False
        if _count(version, 2, 2):
            data = _object(value, *_V2_KEYS)
        elif _count(version, 3, 3):
            reconciled = value.keys() == _RECONCILED_KEYS
            data = _object(value, *(_RECONCILED_KEYS if reconciled else _V3_KEYS))
        else:
            raise _invalid()
        if data["root_session_id"] != root:
            raise _invalid()
        if version == 2:
            config = _object(data["config"], "limits", "policy")
            assignment_limit = None
        else:
            extra = ("signed",) if reconciled else ()
            config = _object(data["config"], "limits", "policy", "assignment_limit", *extra)
            assignment_limit = config["assignment_limit"]
            if not _count(assignment_limit, RESIDENT_ASSIGNMENT_LIMIT, RESIDENT_ASSIGNMENT_LIMIT):
                raise _invalid()
        limits = _object(config["limits"], *_METRICS)
        policy = BudgetWindowPolicy.from_mapping(config["policy"])
        if version == 3 and (limits != _RESIDENT_LIMIT_DICT or policy != RESIDENT_WINDOW_POLICY):
            raise _invalid()
        current, windows, markers, outbox = (
            data[k] for k in ("current_window_id", "windows", "in_flight_attempts", "outbox")
        )
        _window_date(current)
        if (not all(_count(v, 1, _MAX_LIMIT) for v in limits.values())
                or type(windows) is not dict or current not in windows
                or type(markers) is not list or type(outbox) is not list):
            raise _invalid()
        buckets = {}
        for window, bucket in windows.items():
            _window_date(window)
            if window > current:
                raise _invalid()
            if version == 3 and window == current:
                row = _object(bucket, "used", "updated_at", "assignment_ids")
                try:
                    assignment_ids = validate_assignment_ids(row["assignment_ids"])
                except ValueError:
                    raise _invalid() from None
                buckets[window] = _Bucket(
                    _object(row["used"], *_METRICS), row["updated_at"], assignment_ids=list(assignment_ids),
                )
            else:
                row = _object(bucket, "used", "updated_at")
                buckets[window] = _Bucket(_object(row["used"], *_METRICS), row["updated_at"])
        reconciliation: list[dict[str, Any]] = []
        if version == 3:
            try:
                reconciliation = validate_reconciliation_list(
                    data["resident_reconciliation"], current, _timestamp,
                )
            except ValueError:
                raise _invalid() from None
        ledger = cls(
            root, limits, policy, current, buckets, markers, outbox,
            version=version, assignment_limit=assignment_limit, reconciliation=reconciliation,
        )
        counts, latest_marker = ledger._validate_markers()
        for window, bucket in buckets.items():
            bucket.validate(window, current, limits, counts.get(window, 0))
            if counts.get(window, 0) and bucket.updated_at < latest_marker[window]:
                raise _invalid()
        referenced = ledger._validate_outbox()
        if reconciled:
            ledger._parse_signed(config["signed"], data["total"], data["last_token_settlement"])
            if ledger.last_token_settlement is not None:
                referenced.add(ledger.last_token_settlement["window_id"])
        if buckets.keys() != {current, *counts, *referenced}:
            raise _invalid()
        if version == 3:
            raw, projected = ledger.encode_checked()
            if len(raw) > _MAX_BYTES or projected > _MAX_BYTES:
                raise _invalid()
        return ledger

    @staticmethod
    def _signed_limits(value: object) -> dict:
        from . import (
            _MAX_LIMIT,
            _METRICS,
            BudgetWindowPolicy,
            _count,
            _invalid,
            _object,
        )

        config = _object(value, "total_limits", "utc_day_limits", "utc_day_policy")
        total, daily = (_object(config[key], *_METRICS) for key in ("total_limits", "utc_day_limits"))
        BudgetWindowPolicy.from_mapping(config["utc_day_policy"])
        if (not all(_count(n, 1, _MAX_LIMIT) for limits in (total, daily) for n in limits.values())
                or any(total[m] != daily[m] for m in ("requests", "provider_turns"))):
            raise _invalid()
        return config

    def is_pristine(self) -> bool:
        return (not (self.markers or self.outbox or self.reconciliation or self.last_token_settlement)
                and self.windows.keys() == {self.current}
                and not any(self.used.values()) and not self.windows[self.current].assignment_ids
                and (self.lifetime is None or not any(self.lifetime.used.values())))

    def enable_signed(self, config: dict) -> None:
        from . import _METRICS

        self.signed_config = self._signed_limits(config)
        self.lifetime = _Ledger(self.root, config["total_limits"], dict.fromkeys(_METRICS, 0),
                                self.markers, self.windows[self.current].updated_at)

    def _parse_signed(self, config: object, total: object, settlement: object) -> None:
        from . import (
            _MAX_ATTEMPT_TOKENS,
            _METRICS,
            _UUID,
            _count,
            _invalid,
            _matches,
            _object,
            _timestamp,
        )

        self.signed_config = self._signed_limits(config)
        stored = _object(total, "used", "crossed", "updated_at")
        lifetime = _Ledger.parse({
            "version": 1, "root_session_id": self.root, "limits": self.signed_config["total_limits"],
            **stored, "in_flight_attempts": [
                {k: v for k, v in marker.items() if k != "window_id"} for marker in self.markers
            ],
        }, self.root)
        lifetime.markers = self.markers
        if (any(sum(bucket.used[m] for bucket in self.windows.values()) > lifetime.used[m] for m in _METRICS)
                or any(bucket.updated_at > lifetime.updated_at for bucket in self.windows.values())):
            raise _invalid()
        self.lifetime = lifetime
        if settlement is None:
            if lifetime.used["tokens"]:
                raise _invalid()
            return
        receipt = _object(settlement, *_SETTLEMENT_KEYS)
        window, attempt, stamp = (receipt[k] for k in ("window_id", "attempt_id", "settled_at"))
        _window_date(window)
        bucket = self.windows.get(window)
        if (bucket is None or not _matches(attempt, _UUID) or any(m["id"] == attempt for m in self.markers)
                or not _timestamp(stamp) or not (window <= stamp[:10] and stamp <= bucket.updated_at)
                or not _count(receipt["observed_tokens"], 0, _MAX_ATTEMPT_TOKENS)
                or not _count(receipt["daily_tokens_after"], receipt["observed_tokens"], bucket.used["tokens"])
                or not _count(receipt["lifetime_tokens_after"], receipt["daily_tokens_after"], lifetime.used["tokens"])
                or receipt["daily_tokens_after"] != bucket.used["tokens"]
                or receipt["lifetime_tokens_after"] != lifetime.used["tokens"]):
            raise _invalid()
        self.last_token_settlement = receipt

    def signed_daily(self) -> Any:
        from . import BudgetWindowPolicy

        assert self.signed_config is not None
        view = replace(self, limits=self.signed_config["utc_day_limits"],
                       policy=BudgetWindowPolicy.from_mapping(self.signed_config["utc_day_policy"]))
        bucket = self.windows[self.current]
        return view._snapshot(self.current, bucket.used,
                              sum(m["window_id"] == self.current for m in self.markers), bucket.updated_at)

    def settle_marker(self, index: int, tokens: int, source: Any) -> Any:
        marker = self.markers.pop(index)
        window = marker["window_id"]
        update = self.charge("tokens", tokens, source, window)
        if self.lifetime is not None:
            bucket = self.windows[window]
            self.last_token_settlement = {
                "attempt_id": marker["id"], "window_id": window, "observed_tokens": tokens,
                "daily_tokens_after": bucket.used["tokens"], "lifetime_tokens_after": self.lifetime.used["tokens"],
                "settled_at": bucket.updated_at,
            }
        return update

    def _validate_markers(self) -> tuple[dict[str, int], dict[str, str]]:
        from . import (
            _UUID,
            BudgetSource,
            _attempt_slot,
            _invalid,
            _matches,
            _object,
            _timestamp,
        )

        slots, ids = set(), set()
        counts, latest = {}, {}
        for marker in self.markers:
            item = _object(marker, "id", "owner_incarnation", "source_session_id",
                           "source_kind", "created_at", "window_id")
            source = BudgetSource(item["source_session_id"], item["source_kind"])
            window, created = item["window_id"], item["created_at"]
            _window_date(window)
            if (window not in self.windows or not _timestamp(created) or created[:10] != window
                    or not _matches(item["id"], _UUID) or not _matches(item["owner_incarnation"], _UUID)
                    or _attempt_slot(source.session_id, source.kind) in slots or item["id"] in ids):
                raise _invalid()
            slots.add(_attempt_slot(source.session_id, source.kind))
            ids.add(item["id"])
            counts[window] = counts.get(window, 0) + 1
            latest[window] = max(latest.get(window, ""), created)
        return counts, latest

    def _validate_outbox(self) -> set[str]:
        from . import _METRICS, BudgetCounters, _invalid

        ids, renewals, referenced = set(), set(), set()
        for event in self.outbox:
            if type(event) is not dict or "generation_id" in event:
                raise _invalid()
            snapshot = parse_window_event(event)
            window, event_id = snapshot.window_id, event["event_id"]
            bucket = self.windows.get(window)
            if (bucket is None or snapshot.root_session_id != self.root or snapshot.limits != BudgetCounters(**self.limits)
                    or snapshot.warning_percents != self.policy.warning_percents or event_id in ids
                    or not snapshot.updated_at <= bucket.updated_at
                    or any(getattr(snapshot.used, m) > bucket.used[m] for m in _METRICS)):
                raise _invalid()
            if event["transition"] == "renewal":
                if window in renewals:
                    raise _invalid()
                renewals.add(window)
            ids.add(event_id)
            referenced.add(window)
        return referenced

    def _payload(self) -> dict[str, Any]:
        config: dict[str, Any] = {"limits": self.limits, "policy": self.policy.to_wire()}
        if self.version == 3:
            assert self.assignment_limit is not None
            config["assignment_limit"] = self.assignment_limit
        payload: dict[str, Any] = {
            "version": self.version,
            "root_session_id": self.root,
            "config": config,
            "current_window_id": self.current,
            "windows": {k: v.to_stored() for k, v in self.windows.items()},
            "in_flight_attempts": self.markers,
            "outbox": self.outbox,
        }
        if self.version == 3:
            payload["resident_reconciliation"] = self.reconciliation
        if self.lifetime is not None:
            config["signed"] = self.signed_config
            payload["total"] = {"used": self.lifetime.used, "updated_at": self.lifetime.updated_at,
                                "crossed": _crossed(self.lifetime.used, self.lifetime.limits)}
            payload["last_token_settlement"] = self.last_token_settlement
        return payload

    def encode(self) -> bytes:
        from . import _ledger_bytes

        return _ledger_bytes(self._payload(), canonical=True)

    def encode_checked(self, *, extra_reconciliation: int = 0) -> tuple[bytes, int]:
        from . import _MAX_ATTEMPT_TOKENS, _MAX_LIMIT, _invalid, _raw_ledger_bytes

        if self.version != 3:
            raw = self.encode()
            return raw, len(raw)
        raw = _raw_ledger_bytes(self._payload(), canonical=True)
        projected = project_publication_bytes(
            self, raw, extra_reconciliation, max_attempt_tokens=_MAX_ATTEMPT_TOKENS, invalid=_invalid,
        )
        if self.lifetime is not None and self.markers:
            # The retained bucket is already in raw (or in rollover headroom).
            # Reserve growth of the fixed receipt, lifetime tokens, and crossings.
            max_tokens = _MAX_LIMIT * _MAX_ATTEMPT_TOKENS
            largest = dict(zip(_SETTLEMENT_KEYS, (
                "f" * 32, "9999-12-30", _MAX_ATTEMPT_TOKENS, max_tokens, max_tokens, "9999-12-30T23:59:59.999999Z",
            ), strict=True))
            projected += len(_raw_ledger_bytes(largest, canonical=True)) - len(
                _raw_ledger_bytes(self.last_token_settlement, canonical=True)
            )
            projected += len(str(max_tokens)) - len(str(self.lifetime.used["tokens"]))
            projected += len('"tokens","tokens",')  # a warning and exhaustion, at most
        return raw, projected

    def can_publish(self, *, extra_reconciliation: int) -> bool:
        from . import _MAX_BYTES, BudgetError

        try:
            raw, projected = self.encode_checked(extra_reconciliation=extra_reconciliation)
        except BudgetError:
            return False
        return len(raw) <= _MAX_BYTES and projected <= _MAX_BYTES

    def advance(self, now: datetime) -> None:
        from . import _METRICS, _stamp

        self._observed_at = _stamp(now)
        day = now.date().isoformat()
        if day <= self.current:
            return
        skipped = (_window_date(day) - _window_date(self.current)).days - 1
        previous, self.current = self.current, day
        if self.version == 3:
            self.windows[previous].assignment_ids = None
            self.windows[day] = _Bucket(dict.fromkeys(_METRICS, 0), self._observed_at, assignment_ids=[])
        else:
            self.windows[day] = _Bucket(dict.fromkeys(_METRICS, 0), self._observed_at)
        if self.lifetime is not None:
            self.lifetime.updated_at = max(self.lifetime.updated_at, self._observed_at)
        self.dirty = True
        self._emit("renewal", self.snapshot(), previous_window_id=previous, skipped_windows=skipped)

    def prune(self) -> None:
        keep = {self.current, *(m["window_id"] for m in self.markers),
                *(e["window_id"] for e in self.outbox)}
        if self.last_token_settlement is not None:
            keep.add(self.last_token_settlement["window_id"])
        self.windows = {key: self.windows[key] for key in keep}

    @property
    def used(self) -> dict[str, int]:
        return self.windows[self.current].used

    def tick(self, window: str) -> str:
        self.dirty = True
        bucket = self.windows[window]
        bucket.updated_at = max(bucket.updated_at, self._observed_at)
        if self.lifetime is not None:
            self.lifetime.updated_at = max(self.lifetime.updated_at, bucket.updated_at)
        return bucket.updated_at

    def snapshot(self, window: str | None = None) -> Any:
        window = window or self.current
        bucket = self.windows[window]
        assignments = project_assignment_snapshot(self) if self.version == 3 and window == self.current else None
        return self._snapshot(
            window,
            bucket.used,
            sum(m["window_id"] == window for m in self.markers),
            bucket.updated_at,
            assignments=assignments,
        )

    def _snapshot(
        self,
        window: str,
        used: dict,
        in_flight: int,
        stamp: str,
        *,
        assignments: ResidentAssignmentSnapshot | None = None,
    ) -> Any:
        from . import _METRICS, BudgetCounters, BudgetWindowSnapshot

        exhausted = tuple(m for m in _METRICS if used[m] >= self.limits[m])
        percent = max(used[m] * 100 // self.limits[m] for m in _METRICS)
        start, end = window, (_window_date(window) + _DAY).isoformat()
        return BudgetWindowSnapshot(
            self.root, "exhausted" if exhausted else "warning" if percent >= self.policy.warning_percents[0]
            else "active", self.policy.kind, window, f"{start}T00:00:00Z", f"{end}T00:00:00Z",
            self.policy.warning_percents, BudgetCounters(**self.limits), BudgetCounters(**used),
            BudgetCounters(**{m: max(0, self.limits[m] - used[m]) for m in _METRICS}),
            exhausted, in_flight, stamp,
            next((p for p in self.policy.warning_percents if p > percent), None) if not exhausted else None,
            assignments=assignments,
        )

    def _event_payload(self, transition: str, snapshot: Any, **detail: Any) -> dict[str, Any]:
        return {
            "transition": transition,
            "event_id": _window_event_id(self.root, snapshot.window_id, transition, detail),
            "window_id": snapshot.window_id,
            "session_tree_budget_window": snapshot.to_wire(),
            **detail,
        }

    def _emit(self, transition: str, snapshot: Any, **detail: Any) -> None:
        self.outbox.append(self._event_payload(transition, snapshot, **detail))

    def charge(self, metric: Any, amount: int, source: Any, window: str | None = None) -> Any:
        from . import BudgetUpdate

        window = window or self.current
        self.tick(window)
        used, limit = self.windows[window].used, self.limits[metric]
        before = used[metric]
        used[metric] += amount
        snapshot = self.snapshot(window)
        detail = {"metric": metric, "source_session_id": source.session_id, "source_kind": source.kind}
        for threshold in self.policy.warning_percents:
            if before * 100 < limit * threshold <= used[metric] * 100:
                self._emit("warning", snapshot, threshold_percent=threshold, **detail)
        if before < limit <= used[metric]:
            self._emit("exhausted", snapshot, **detail)
        daily = self.snapshot() if window != self.current else snapshot
        crossings = self.lifetime.charge(metric, amount, source).crossings if self.lifetime is not None else ()
        return BudgetUpdate(daily, crossings)


def parse_window_event(value: object) -> Any:
    from . import (
        _MAX_LIMIT,
        _METRICS,
        BudgetCounters,
        BudgetSource,
        BudgetWindowSnapshot,
        _count,
        _invalid,
        _object,
    )

    if type(value) is not dict:
        raise _invalid()
    is_v2 = "generation_id" in value
    allowed = (
        ACCEPTED_KEY_SETS["zeta.session_tree_budget_window_event_v2"]
        if is_v2
        else ACCEPTED_KEY_SETS["zeta.session_tree_budget_window_event_v1"]
    )
    if value.keys() - allowed:
        raise _invalid()
    transition = value.get("transition")
    match transition:
        case "renewal":
            extra = ("previous_window_id", "skipped_windows")
        case "warning":
            extra = ("metric", "threshold_percent", "source_session_id", "source_kind")
        case "exhausted":
            extra = ("metric", "source_session_id", "source_kind")
        case _:
            raise _invalid()
    base = ("generation_id",) if is_v2 else ()
    row = _object(value, *base, "transition", "event_id", "window_id", "session_tree_budget_window", *extra)
    if type(row["session_tree_budget_window"]) is dict and "assignments" in row["session_tree_budget_window"]:
        raise _invalid()
    snapshot = BudgetWindowSnapshot.from_wire(row["session_tree_budget_window"])
    window = snapshot.window_id
    if is_v2:
        gen_id = row["generation_id"]
        if not _count(gen_id, 1, _MAX_LIMIT):
            raise _invalid()
        expected_id = window_event_id_v2(snapshot.root_session_id, gen_id, window, transition, row)
    else:
        expected_id = _window_event_id(snapshot.root_session_id, window, transition, row)
    if row["window_id"] != window or row["event_id"] != expected_id:
        raise _invalid()
    if transition == "renewal":
        skipped = (_window_date(window) - _window_date(row["previous_window_id"])).days - 1
        if (not _count(row["skipped_windows"], 0, date.max.toordinal()) or row["skipped_windows"] != skipped
                or snapshot.used != BudgetCounters(0, 0, 0) or snapshot.updated_at[:10] != window):
            raise _invalid()
    else:
        BudgetSource(row["source_session_id"], row["source_kind"])
        metric, threshold = row["metric"], row.get("threshold_percent", 100)
        if (metric not in _METRICS or type(threshold) is not int
                or (transition == "warning" and threshold not in snapshot.warning_percents)
                or getattr(snapshot.used, metric) * 100 < getattr(snapshot.limits, metric) * threshold):
            raise _invalid()
    return snapshot


def parse_config_changed(value: object) -> tuple[Literal["active", "cleared"], Any]:
    from . import BudgetSnapshot, BudgetWindowSnapshot, _invalid, _object

    row = _object(value, "change_id", "state", "session_tree_budget", "session_tree_budget_window")
    state = row["state"]
    if not is_hex64(row["change_id"]) or state not in ("active", "cleared"):
        raise _invalid()
    cum, win = row["session_tree_budget"], row["session_tree_budget_window"]
    if state == "cleared":
        if cum is not None or win is not None:
            raise _invalid()
        return "cleared", None
    if (cum is None) == (win is None):
        raise _invalid()
    if cum is not None:
        return "active", BudgetSnapshot.from_wire(cum)
    return "active", BudgetWindowSnapshot.from_wire(win)


def parse_crossing(value: object) -> tuple[Any, Any]:
    from . import (
        _CROSSINGS,
        _METRICS,
        BudgetCrossing,
        BudgetSnapshot,
        BudgetSource,
        _invalid,
        _object,
    )

    row = _object(value, "transition", "metric", "source_session_id", "source_kind", "session_tree_budget")
    snapshot = BudgetSnapshot.from_wire(row["session_tree_budget"])
    transition, metric = row["transition"], row["metric"]
    if transition not in _CROSSINGS or metric not in _METRICS:
        raise _invalid()
    if metric not in _crossed(asdict(snapshot.used), asdict(snapshot.limits))[transition]:
        raise _invalid()
    return BudgetCrossing(metric, transition, BudgetSource(row["source_session_id"], row["source_kind"])), snapshot
