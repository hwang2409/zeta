"""Durable state for automatic project-memory reconciliation.

This module owns reconciliation identity, retry scheduling, terminal receipts,
and cursor publication. The scheduler executes the work that this module makes
ready; it does not interpret or reconstruct durable retry state.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.fsio import write_all
from ..locking import open_created
from ..providers.stream_diagnostics import write_stream_diagnostic
from ..storage_format import PatchRecords, SetValue, StorageFormatError, WriterLease

MAX_SCHEDULED_ATTEMPTS = 3
_MAX_RECENT_TERMINAL_RECEIPTS = 100
_MAX_RECEIPT_ARCHIVE_BYTES = 4 * 1024 * 1024


def _reconciliation_record_id(name: str, item: dict[str, Any]) -> str:
    if name == "completed_ranges":
        return json.dumps((item["seq_start"], item["seq_end"]), separators=(",", ":"))
    return str(item["key"])


@dataclass(frozen=True, slots=True)
class Missing:
    """A persisted reconciliation file does not exist yet."""


@dataclass(frozen=True, slots=True)
class Loaded:
    """A validated persisted reconciliation value."""

    value: Any


@dataclass(frozen=True, slots=True)
class Broken:
    """Persisted reconciliation bytes that need explicit repair."""

    path: Path
    reason: str
    recoverability: str
    bytes: bytes | None

    def status_line(self) -> str:
        return (
            "automatic project-memory reconciliation blocked: "
            f"{self.path}: {self.reason}; bytes preserved; {self.recoverability}."
        )


PersistedState = Missing | Loaded | Broken


def classify_reconciliation_records(
    cursor_payload: bytes | None, receipt_payload: bytes | None
) -> bool:
    """Return whether durable reconciliation state blocks retention."""
    cursor = ReconciliationState._decode_cursor_payload(
        Path("memory-reconcile.json"), cursor_payload
    )
    receipts = ReconciliationState._decode_receipt_payload(
        Path("memory-reconcile-receipts.jsonl"), receipt_payload
    )
    if isinstance(cursor, Broken) or isinstance(receipts, Broken):
        return True
    return isinstance(cursor, Loaded) and cursor.value["recovery_paused"] is True


@dataclass(frozen=True, slots=True)
class ReconciliationFailure:
    """The last sanitized reconciliation failure shown in session status."""

    occurred_at: str
    message: str
    seq_start: int
    seq_end: int
    terminal: bool

    def status_line(self) -> str:
        disposition = "terminal receipt" if self.terminal else "will retry"
        return (
            f"{self.occurred_at} {self.message} "
            f"(seq {self.seq_start}-{self.seq_end}; {disposition})"
        )


@dataclass(frozen=True, slots=True)
class ReconciliationWork:
    """One durable failed range that is ready for another scheduled attempt."""

    key: str
    seq_start: int
    seq_end: int
    reason: str
    attempt_count: int
    retry_after: float


@dataclass(frozen=True, slots=True)
class TerminalReceipt:
    """A content-free terminal receipt available for explicit retry."""

    key: str
    seq_start: int
    seq_end: int
    attempt_count: int
    validation_summary: str
    occurred_at: str
    # estimated provider calls to extract a resume-window skip; None for a failure
    skipped_calls: int | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationOutcome:
    """The durable result of one request unit within a keyed retry."""

    seq_start: int
    seq_end: int
    end_offset: int
    end_tokens: int
    usage: Mapping[str, int]
    entries: int | None = None
    validation_summary: str | None = None
    terminal: bool = False


class ReconciliationState:
    """Own one session's atomic reconciliation ledger."""

    def __init__(
        self,
        path: Path,
        *,
        project_id: str,
        session_id: str,
        diagnostics_path: Path,
        storage_lease: WriterLease,
    ) -> None:
        self.path = path
        self.project_id = project_id
        self.session_id = session_id
        self.diagnostics_path = diagnostics_path
        self.receipts_path = path.with_name("memory-reconcile-receipts.jsonl")
        self._storage_lease = storage_lease
        cursor = self._read()
        receipts = self._read_receipt_archive()
        self._broken = tuple(
            result for result in (cursor, receipts) if isinstance(result, Broken)
        )
        self._value = (
            cursor.value if isinstance(cursor, Loaded) else self._empty_value()
        )
        self._archived_receipts = (
            receipts.value if isinstance(receipts, Loaded) else ()
        )
        self._published_record_ids = {
            name: {_reconciliation_record_id(name, item) for item in self._value[name]}
            for name in ("pending_failures", "completed_ranges", "terminal_receipts")
        }
        self._bound_loaded_receipts()

    @property
    def broken(self) -> Broken | None:
        """Return the first persistence fault that blocks reconciliation."""
        return self._broken[0] if self._broken else None

    @property
    def seq(self) -> int:
        return int(self._value["seq"])

    @property
    def generation(self) -> int:
        return int(self._value.get("generation", 0))

    @property
    def recovery_quarantine_id(self) -> str | None:
        value = self._value.get("recovery_quarantine_id")
        return value if isinstance(value, str) and value else None

    @property
    def recovery_cutoff(self) -> int | None:
        value = self._value.get("recovery_cutoff")
        return value if type(value) is int and value >= 0 else None

    @property
    def paused_for_recovery(self) -> bool:
        return self._value.get("recovery_paused") is True

    def reset_for_recovery(
        self,
        *,
        generation: int,
        retained_last_sequence: int = 0,
        quarantine_id: str,
        paused: bool,
    ) -> None:
        """Forget byte evidence and rescan the repaired transcript from byte zero."""
        if type(generation) is not int or generation < 1:
            raise ValueError("invalid recovery generation")
        if type(retained_last_sequence) is not int or retained_last_sequence < 0:
            raise ValueError("invalid recovery cutoff")
        if not quarantine_id:
            raise ValueError("invalid recovery quarantine id")
        self._value["generation"] = generation
        self._value["recovery_quarantine_id"] = quarantine_id
        self._value["recovery_cutoff"] = retained_last_sequence
        self._value["recovery_paused"] = paused
        self._value["seq"] = retained_last_sequence
        self._value["transcript_bytes"] = 0
        self._value["transcript_tokens"] = 0
        self._value["early_trigger_seq"] = min(
            self.early_trigger_seq, retained_last_sequence
        )
        self._value["pending_failures"] = []
        self._value["completed_ranges"] = []
        self._value["terminal_receipts"] = []
        self._value["last_failure"] = None
        self._value["scanner_failure"] = None
        self._publish("transcript-recovery")

    def resume_recovery(self, quarantine_id: str) -> None:
        if self.recovery_quarantine_id != quarantine_id:
            raise ValueError("memory recovery quarantine does not match")
        self._value["recovery_paused"] = False
        self._publish("transcript-recovery-resumed")

    @property
    def transcript_bytes(self) -> int:
        return int(self._value["transcript_bytes"])

    @property
    def transcript_tokens(self) -> int:
        return int(self._value["transcript_tokens"])

    @property
    def covered_tokens(self) -> int:
        """Return the highest token position a completed or retry-scheduled range reaches."""
        return max(
            (
                self.transcript_tokens,
                *(
                    int(item.get("end_tokens", 0))
                    for name in ("pending_failures", "completed_ranges")
                    for item in self._value[name]
                ),
            )
        )

    @property
    def early_trigger_seq(self) -> int:
        """Highest completed assistant turn consumed by the early trigger."""
        return int(self._value["early_trigger_seq"])

    @property
    def last_failure(self) -> ReconciliationFailure | None:
        return self._parse_failure(self._value.get("last_failure"))

    @property
    def scanner_failure(self) -> tuple[int, str] | None:
        value = self._value.get("scanner_failure")
        if not isinstance(value, dict) or type(value.get("seq")) is not int:
            return None
        cause = value.get("cause")
        return (value["seq"], cause) if isinstance(cause, str) else None

    def record_scanner_failure(
        self, *, seq: int, cause: str, occurred_at: str
    ) -> ReconciliationFailure | None:
        if self.scanner_failure == (seq, cause):
            return None
        self._value["scanner_failure"] = {"seq": seq, "cause": cause}
        failure = ReconciliationFailure(occurred_at, cause, seq, seq, False)
        self._value["last_failure"] = self._failure_dict(failure)
        self._publish("transcript-scan")
        return failure

    def clear_scanner_failure(self) -> None:
        scanner_failure = self.scanner_failure
        if scanner_failure is None:
            return
        self._value["scanner_failure"] = None
        last_failure = self.last_failure
        if (
            last_failure is not None
            and last_failure.seq_start == scanner_failure[0]
            and last_failure.seq_end == scanner_failure[0]
            and last_failure.message == scanner_failure[1]
        ):
            self._value["last_failure"] = None
        self._publish("transcript-scan-recovered")

    def reconciliation_key(self, seq_start: int, seq_end: int) -> str:
        digest = hashlib.sha256()
        for value in (
            self.project_id,
            self.session_id,
            str(seq_start),
            str(seq_end),
        ):
            digest.update(value.encode())
            digest.update(b"\0")
        return digest.hexdigest()

    def ready_retries(self, now: float | None = None) -> tuple[ReconciliationWork, ...]:
        current = time.time() if now is None else now
        return tuple(
            self._parse_work(item)
            for item in self._value["pending_failures"]
            if float(item["retry_after"]) <= current
        )

    def next_retry_after(
        self, schedulable: Callable[[ReconciliationWork], bool]
    ) -> float | None:
        """Return the earliest retry time among the failed ranges `schedulable` accepts."""
        values = [
            work.retry_after
            for work in map(self._parse_work, self._value["pending_failures"])
            if schedulable(work)
        ]
        return min(values) if values else None

    def terminal_receipts(self) -> tuple[TerminalReceipt, ...]:
        """Return archived and recent receipts, newest record winning by key."""
        records = {
            str(item["key"]): item
            for item in (
                *self._archived_receipts,
                *self._value["terminal_receipts"],
            )
        }
        return tuple(self._parse_terminal(item) for item in records.values())

    def record_failure(
        self,
        *,
        seq_start: int,
        seq_end: int,
        validation_summary: str,
        reason: str,
        usage: Mapping[str, int],
        retry_backoff_seconds: float,
        now: float,
        occurred_at: str,
        end_offset: int = 0,
        end_tokens: int = 0,
        terminal: bool = False,
    ) -> ReconciliationFailure:
        """Persist one failed scheduled attempt and return its public summary."""
        summary = self._sanitize_summary(validation_summary)
        key = self.reconciliation_key(seq_start, seq_end)
        pending = self._value["pending_failures"]
        prior = next(
            (
                item
                for item in pending
                if item["key"] == key
                or (
                    int(item["seq_start"]) == seq_start
                    and int(item["seq_end"]) == seq_end
                )
            ),
            None,
        )
        if prior is not None:
            key = str(prior["key"])
        attempt_count = int(prior["attempt_count"]) + 1 if prior else 1
        if prior is not None:
            pending.remove(prior)
        aggregated_usage = self._valid_usage(usage)
        if prior is not None:
            for usage_key, value in self._valid_usage(prior.get("usage", {})).items():
                aggregated_usage[usage_key] = aggregated_usage.get(usage_key, 0) + value
        record = {
            "key": key,
            "seq_start": seq_start,
            "seq_end": seq_end,
            "attempt_count": attempt_count,
            "validation_summary": summary,
            "retry_after": now + retry_backoff_seconds * (2 ** (attempt_count - 1)),
            "reason": reason,
            "usage": aggregated_usage,
            "end_offset": end_offset,
            "end_tokens": end_tokens,
        }
        terminal = terminal or attempt_count >= MAX_SCHEDULED_ATTEMPTS
        if terminal:
            terminal_record = {
                **record,
                "retry_after": None,
                "occurred_at": occurred_at,
            }
            self._remove_archived_receipt(key)
            receipts = self._value["terminal_receipts"]
            receipts[:] = [item for item in receipts if item["key"] != key]
            receipts.append(terminal_record)
            self._archive_old_receipts()
            self._complete_unit(record)
        else:
            pending.append(record)
        failure = ReconciliationFailure(
            occurred_at=occurred_at,
            message=summary,
            seq_start=seq_start,
            seq_end=seq_end,
            terminal=terminal,
        )
        self._value["last_failure"] = self._failure_dict(failure)
        self._publish(reason)
        self._write_diagnostic(failure, attempt_count)
        return failure

    def record_success(
        self,
        *,
        seq_start: int,
        seq_end: int,
        reason: str,
        end_offset: int,
        end_tokens: int,
        usage: Mapping[str, int] | None = None,
        entries: int = 0,
        occurred_at: str | None = None,
    ) -> None:
        key = self.reconciliation_key(seq_start, seq_end)

        def matches(item: Mapping[str, Any]) -> bool:
            return item["key"] == key or (
                int(item["seq_start"]) == seq_start and int(item["seq_end"]) == seq_end
            )

        self._value["pending_failures"] = [
            item for item in self._value["pending_failures"] if not matches(item)
        ]
        self._value["terminal_receipts"] = [
            item for item in self._value["terminal_receipts"] if not matches(item)
        ]
        self._remove_archived_receipt(key, seq_start=seq_start, seq_end=seq_end)
        self._complete_unit(
            {
                "seq_start": seq_start,
                "seq_end": seq_end,
                "end_offset": end_offset,
                "end_tokens": end_tokens,
            }
        )
        self._publish(reason)
        if usage is not None and occurred_at is not None:
            self._write_success_diagnostic(
                seq_start=seq_start,
                seq_end=seq_end,
                entries=entries,
                occurred_at=occurred_at,
            )

    def record_pause(self, *, provider: str, occurred_at: str) -> None:
        """Publish one content-free login-required pause health row."""
        write_stream_diagnostic(
            self.diagnostics_path,
            {
                "timestamp": occurred_at,
                "project_id": self.project_id,
                "session_id": self.session_id,
                "outcome": "paused",
                "pause_code": "login_required",
                "provider": provider,
            },
        )

    def record_stall(self, *, stall_code: str, detail: str, occurred_at: str) -> None:
        """Publish one content-free health row for a stalled or held worker."""
        write_stream_diagnostic(
            self.diagnostics_path,
            {
                "timestamp": occurred_at,
                "project_id": self.project_id,
                "session_id": self.session_id,
                "outcome": "stalled",
                "stall_code": stall_code,
                "detail": detail,
            },
        )

    def record_skip(
        self,
        *,
        seq_start: int,
        seq_end: int,
        end_offset: int,
        end_tokens: int,
        summary: str,
        estimated_calls: int,
        occurred_at: str,
    ) -> None:
        """Close a range without extraction and keep a terminal receipt that names it."""
        self._value["pending_failures"] = [
            item for item in self._value["pending_failures"] if int(item["seq_start"]) > seq_end
        ]
        self._value["completed_ranges"] = [
            item for item in self._value["completed_ranges"] if int(item["seq_end"]) > seq_end
        ]
        record = {
            "key": self.reconciliation_key(seq_start, seq_end),
            "seq_start": seq_start,
            "seq_end": seq_end,
            "attempt_count": 0,
            "validation_summary": self._sanitize_summary(summary),
            "retry_after": None,
            "reason": "resume-window",
            "estimated_calls": estimated_calls,
            "usage": {},
            "end_offset": end_offset,
            "end_tokens": end_tokens,
            "occurred_at": occurred_at,
        }
        self._value["terminal_receipts"].append(record)
        self._archive_old_receipts()
        self._complete_unit(record)
        self._publish("resume-window")
        write_stream_diagnostic(
            self.diagnostics_path,
            {
                "timestamp": occurred_at,
                "project_id": self.project_id,
                "session_id": self.session_id,
                "seq_start": seq_start,
                "seq_end": seq_end,
                "outcome": "skipped",
            },
        )

    def record_retry_outcomes(
        self,
        key: str,
        outcomes: tuple[ReconciliationOutcome, ...],
        *,
        reason: str,
        retry_backoff_seconds: float,
        now: float,
        occurred_at: str,
    ) -> tuple[ReconciliationFailure, ...]:
        """Atomically complete or replace one durable keyed retry."""
        pending = self._value["pending_failures"]
        original = next((item for item in pending if item["key"] == key), None)
        if original is None:
            return ()
        original_start = int(original["seq_start"])
        original_end = int(original["seq_end"])
        cursor = original_start
        for outcome in outcomes:
            if outcome.seq_start != cursor or outcome.seq_end < outcome.seq_start:
                raise ValueError(
                    "retry outcomes do not exactly cover the durable range"
                )
            cursor = outcome.seq_end + 1
        if cursor != original_end + 1:
            raise ValueError("retry outcomes do not exactly cover the durable range")
        original_attempts = int(original["attempt_count"])
        original_usage = self._valid_usage(original.get("usage", {}))
        pending.remove(original)
        self._value["terminal_receipts"] = [
            item for item in self._value["terminal_receipts"] if item["key"] != key
        ]
        self._remove_archived_receipt(key)

        failures: list[ReconciliationFailure] = []
        diagnostics: list[tuple[ReconciliationFailure, int]] = []
        successes: list[ReconciliationOutcome] = []
        for outcome in outcomes:
            if outcome.validation_summary is None:
                self._complete_unit(
                    {
                        "seq_start": outcome.seq_start,
                        "seq_end": outcome.seq_end,
                        "end_offset": outcome.end_offset,
                        "end_tokens": outcome.end_tokens,
                    }
                )
                if outcome.entries is not None:
                    successes.append(outcome)
                continue

            outcome_key = (
                key
                if (outcome.seq_start, outcome.seq_end)
                == (original_start, original_end)
                else self.reconciliation_key(outcome.seq_start, outcome.seq_end)
            )
            attempt_count = original_attempts + 1
            usage = self._valid_usage(outcome.usage)
            for usage_key, value in original_usage.items():
                usage[usage_key] = usage.get(usage_key, 0) + value
            record = {
                "key": outcome_key,
                "seq_start": outcome.seq_start,
                "seq_end": outcome.seq_end,
                "attempt_count": attempt_count,
                "validation_summary": self._sanitize_summary(
                    outcome.validation_summary
                ),
                "retry_after": now + retry_backoff_seconds * (2 ** (attempt_count - 1)),
                "reason": reason,
                "usage": usage,
                "end_offset": outcome.end_offset,
                "end_tokens": outcome.end_tokens,
            }
            terminal = outcome.terminal or attempt_count >= MAX_SCHEDULED_ATTEMPTS
            if terminal:
                terminal_record = {
                    **record,
                    "retry_after": None,
                    "occurred_at": occurred_at,
                }
                self._value["terminal_receipts"] = [
                    item
                    for item in self._value["terminal_receipts"]
                    if item["key"] != outcome_key
                ]
                self._value["terminal_receipts"].append(terminal_record)
                self._complete_unit(record)
            else:
                pending.append(record)
            failure = ReconciliationFailure(
                occurred_at=occurred_at,
                message=str(record["validation_summary"]),
                seq_start=outcome.seq_start,
                seq_end=outcome.seq_end,
                terminal=terminal,
            )
            failures.append(failure)
            diagnostics.append((failure, attempt_count))

        if failures:
            self._value["last_failure"] = self._failure_dict(failures[-1])
        self._archive_old_receipts()
        self._publish(reason)
        self._write_outcome_diagnostics(successes, diagnostics, occurred_at)
        return tuple(failures)

    def retry_terminal(self, key: str, *, now: float | None = None) -> bool:
        """Re-queue one terminal receipt without deleting it before success."""
        receipt = next(
            (
                item
                for item in (
                    *self._value["terminal_receipts"],
                    *self._archived_receipts,
                )
                if item["key"] == key
            ),
            None,
        )
        if receipt is None:
            return False
        pending = self._value["pending_failures"]
        pending[:] = [item for item in pending if item["key"] != key]
        pending.append(
            {
                **receipt,
                "attempt_count": 0,
                "retry_after": time.time() if now is None else now,
                "reason": "explicit-retry",
            }
        )
        self._publish("explicit-retry")
        return True

    def consume_early_trigger(self, seq: int) -> bool:
        """Durably consume one completed turn for early-update scheduling."""
        if seq <= self.early_trigger_seq:
            return False
        self._value["early_trigger_seq"] = seq
        self._publish("early-trigger-consumed")
        return True

    def uncovered_ranges(
        self, start: int, end: int, *, in_flight: tuple[int, int] | None
    ) -> tuple[tuple[int, int], ...]:
        """Return ranges not in flight, pending, completed out of order, or terminal."""
        covered: list[tuple[int, int]] = [] if in_flight is None else [in_flight]
        for name in ("pending_failures", "completed_ranges", "terminal_receipts"):
            covered.extend(
                (int(item["seq_start"]), int(item["seq_end"]))
                for item in self._value[name]
            )
        covered.extend(
            (int(item["seq_start"]), int(item["seq_end"]))
            for item in self._archived_receipts
        )
        result: list[tuple[int, int]] = []
        cursor = max(start, self.seq + 1)
        for left, right in sorted(covered):
            if right < cursor or left > end:
                continue
            if left > cursor:
                result.append((cursor, min(end, left - 1)))
            cursor = max(cursor, right + 1)
            if cursor > end:
                break
        if cursor <= end:
            result.append((cursor, end))
        return tuple(result)

    def covered_ranges(self) -> list[tuple[int, int]]:
        """Return sorted ranges above the cursor that a completed range or receipt closes."""
        covered = [
            (int(item["seq_start"]), int(item["seq_end"]))
            for name in ("completed_ranges", "terminal_receipts")
            for item in self._value[name]
        ]
        covered.extend(
            (int(item["seq_start"]), int(item["seq_end"]))
            for item in self._archived_receipts
        )
        return sorted(item for item in covered if item[1] > self.seq)

    def unreconciled_rows(self, latest: int) -> int:
        """Count rows up to `latest` that no completed range or receipt covers."""
        rows = 0
        cursor = self.seq + 1
        for left, right in self.covered_ranges():
            if right < cursor:
                continue
            if left > latest:
                break
            rows += max(0, left - cursor)
            cursor = right + 1
        return rows + max(0, latest - cursor + 1)

    def position_before(self, start: int) -> tuple[int, int, int]:
        """Return the recorded `(seq, end_offset, end_tokens)` nearest below `start`."""
        best = (self.seq, self.transcript_bytes, self.transcript_tokens)
        if best[0] >= start:
            best = (0, 0, 0)
        for name in ("completed_ranges", "terminal_receipts"):
            for item in self._value[name]:
                end, offset = int(item["seq_end"]), item.get("end_offset")
                if best[0] < end < start and type(offset) is int and offset > 0:
                    best = (end, offset, int(item.get("end_tokens", 0)))
        return best

    def _complete_unit(self, item: Mapping[str, Any]) -> None:
        start, end = int(item["seq_start"]), int(item["seq_end"])
        if end <= self.seq:
            return
        # merge with every overlapping or adjacent range: one record per gap bounds the ledger.
        touching: list[Mapping[str, Any]] = []
        kept: list[Mapping[str, Any]] = []
        for value in self._value["completed_ranges"]:
            left, right = int(value["seq_start"]), int(value["seq_end"])
            (kept if right + 1 < start or end + 1 < left else touching).append(value)
        group = [*touching, item]
        last = max(group, key=lambda value: int(value["seq_end"]))
        kept.append(
            {
                "seq_start": min(int(value["seq_start"]) for value in group),
                "seq_end": int(last["seq_end"]),
                "end_offset": int(last.get("end_offset", 0)),
                "end_tokens": int(last.get("end_tokens", 0)),
            }
        )
        self._value["completed_ranges"] = kept
        self._collapse_ranges()

    def _collapse_ranges(self) -> None:
        completed = self._value["completed_ranges"]
        while True:
            item = next(
                (
                    value
                    for value in completed
                    if int(value["seq_start"]) <= self.seq + 1 <= int(value["seq_end"])
                ),
                None,
            )
            if item is None:
                break
            completed.remove(item)
            self._value["seq"] = max(self.seq, int(item["seq_end"]))
            self._value["transcript_bytes"] = max(
                self.transcript_bytes, int(item.get("end_offset", 0))
            )
            self._value["transcript_tokens"] = max(
                self.transcript_tokens, int(item.get("end_tokens", 0))
            )

    def _bound_loaded_receipts(self) -> None:
        if self.broken is not None:
            return
        receipts = self._value["terminal_receipts"]
        if len(receipts) <= _MAX_RECENT_TERMINAL_RECEIPTS:
            return
        overflow = receipts[:-_MAX_RECENT_TERMINAL_RECEIPTS]
        self._append_receipt_archive(overflow)
        self._value["terminal_receipts"] = receipts[-_MAX_RECENT_TERMINAL_RECEIPTS:]
        self._publish("receipt-compaction")

    def _archive_old_receipts(self) -> None:
        receipts = self._value["terminal_receipts"]
        if len(receipts) <= _MAX_RECENT_TERMINAL_RECEIPTS:
            return
        overflow = receipts[:-_MAX_RECENT_TERMINAL_RECEIPTS]
        self._append_receipt_archive(overflow)
        del receipts[:-_MAX_RECENT_TERMINAL_RECEIPTS]

    def _remove_archived_receipt(
        self,
        key: str,
        *,
        seq_start: int | None = None,
        seq_end: int | None = None,
    ) -> None:
        records = self._archived_receipts
        retained = tuple(
            item
            for item in records
            if item.get("key") != key
            and not (
                seq_start is not None
                and seq_end is not None
                and item.get("seq_start") == seq_start
                and item.get("seq_end") == seq_end
            )
        )
        if len(retained) != len(records):
            self._write_receipt_archive(retained)

    def _read_receipt_archive(self) -> PersistedState:
        try:
            payload = self.receipts_path.read_bytes()
        except FileNotFoundError:
            return Missing()
        except OSError as exc:
            return self._broken_read(self.receipts_path, exc)
        if payload and not payload.endswith(b"\n"):
            tail_offset = payload.rfind(b"\n") + 1
            try:
                self._truncate_receipt_tail(tail_offset)
            except OSError as exc:
                return Broken(
                    self.receipts_path,
                    f"torn final receipt could not be truncated: {self._os_reason(exc)}",
                    "restore write access and restart",
                    payload,
                )
            payload = payload[:tail_offset]
        return self._decode_receipt_payload(self.receipts_path, payload)

    @classmethod
    def _decode_receipt_payload(
        cls, path: Path, payload: bytes | None
    ) -> PersistedState:
        if payload is None:
            return Missing()
        if payload and not payload.endswith(b"\n"):
            return Broken(
                path,
                "torn final receipt",
                "back up the archive, restore or repair valid JSON lines, and restart",
                payload,
            )
        records: list[dict[str, Any]] = []
        offset = 0
        for line in payload.splitlines(keepends=True):
            try:
                value = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                return Broken(
                    path,
                    f"malformed receipt at byte offset {offset}: {cls._decode_reason(exc)}",
                    "back up the archive, restore or repair valid JSON lines, and restart",
                    payload,
                )
            if not isinstance(value, dict):
                return Broken(
                    path,
                    f"invalid receipt at byte offset {offset}: expected an object",
                    "back up the archive, restore or repair valid JSON lines, and restart",
                    payload,
                )
            try:
                cls._validate_terminal_record(value)
            except ValueError as exc:
                return Broken(
                    path,
                    f"invalid receipt at byte offset {offset}: {exc}",
                    "back up the archive, restore or repair valid JSON lines, and restart",
                    payload,
                )
            records.append(value)
            offset += len(line)
        return Loaded(tuple(records))

    def _truncate_receipt_tail(self, offset: int) -> None:
        fd = os.open(self.receipts_path, os.O_WRONLY | os.O_NOFOLLOW)
        try:
            os.ftruncate(fd, offset)
            os.fsync(fd)
        finally:
            os.close(fd)

    def _append_receipt_archive(self, records: list[Mapping[str, Any]]) -> None:
        if not records:
            return
        self._require_writable()
        self.receipts_path.parent.mkdir(parents=True, exist_ok=True)
        payload = b"".join(
            json.dumps(item, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            for item in records
        )
        archive_existed = self.receipts_path.exists()
        fd = open_created(
            self.receipts_path,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
            write_all(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        if not archive_existed:
            directory_fd = os.open(
                self.receipts_path.parent, os.O_RDONLY | os.O_DIRECTORY
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        self._archived_receipts = (
            *self._archived_receipts,
            *(dict(item) for item in records),
        )
        if self.receipts_path.stat().st_size > _MAX_RECEIPT_ARCHIVE_BYTES:
            self._write_receipt_archive(self._archived_receipts)

    def _write_receipt_archive(self, records: tuple[Mapping[str, Any], ...]) -> None:
        self._require_writable()
        deduplicated = {str(item["key"]): dict(item) for item in records}
        lines = [
            json.dumps(item, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            for item in deduplicated.values()
        ]
        total = 0
        retained: list[bytes] = []
        for line in reversed(lines):
            if retained and total + len(line) > _MAX_RECEIPT_ARCHIVE_BYTES:
                break
            if len(line) > _MAX_RECEIPT_ARCHIVE_BYTES:
                continue
            retained.append(line)
            total += len(line)
        payload = b"".join(reversed(retained))
        if not payload:
            try:
                self.receipts_path.unlink()
            except FileNotFoundError:
                pass
            self._archived_receipts = ()
            return
        self.receipts_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=".memory-reconcile-receipts-", dir=self.receipts_path.parent
        )
        try:
            os.fchmod(fd, 0o600)
            write_all(fd, payload)
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(temporary, self.receipts_path)
            directory_fd = os.open(
                self.receipts_path.parent, os.O_RDONLY | os.O_DIRECTORY
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        self._archived_receipts = tuple(
            json.loads(line) for line in reversed(retained)
        )

    def _publish(self, reason: str) -> None:
        self._require_writable()
        self._value["session_id"] = self.session_id
        self._value["project_id"] = self.project_id
        self._value["reason"] = reason
        record_names = ("pending_failures", "completed_ranges", "terminal_receipts")
        mutations = [
            SetValue((name,), value)
            for name, value in self._value.items()
            if name not in record_names
        ]
        for name in record_names:
            current_ids = {
                _reconciliation_record_id(name, item) for item in self._value[name]
            }
            identity: str | tuple[str, ...] = (
                ("seq_start", "seq_end") if name == "completed_ranges" else "key"
            )
            mutations.append(
                PatchRecords(
                    (name,),
                    tuple(self._value[name]),
                    identity,
                    tuple(self._published_record_ids[name] - current_ids),
                )
            )
            self._published_record_ids[name] = current_ids
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                self._storage_lease.publish_json(
                    directory_fd,
                    self.path.name,
                    mutations,
                    self._publish_bytes,
                )
            finally:
                os.close(directory_fd)
        except (OSError, StorageFormatError) as exc:
            # the in-memory value is now ahead of disk; refuse every later write.
            cause = self._os_reason(exc) if isinstance(exc, OSError) else str(exc)
            self._broken += (
                Broken(
                    self.path,
                    f"could not write: {cause}",
                    "fix the cause and restart",
                    None,
                ),
            )
            raise

    @staticmethod
    def _publish_bytes(directory_fd: int, name: str, payload: bytes) -> None:
        temporary = f".{name}.{uuid.uuid4().hex}.tmp"
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory_fd,
        )
        try:
            os.fchmod(fd, 0o600)
            write_all(fd, payload)
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(
                temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd
            )
            os.fsync(directory_fd)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temporary, dir_fd=directory_fd)
            except FileNotFoundError:
                pass

    @staticmethod
    def _recovery_fields(value: Mapping[str, Any]) -> dict[str, object]:
        fields: dict[str, object] = {
            "recovery_quarantine_id": None,
            "recovery_cutoff": None,
            "recovery_paused": False,
        }
        quarantine_id = value.get("recovery_quarantine_id")
        if quarantine_id is not None and not (
            isinstance(quarantine_id, str) and quarantine_id
        ):
            raise ValueError("invalid reconciliation cursor field: recovery_quarantine_id")
        fields["recovery_quarantine_id"] = quarantine_id
        cutoff = value.get("recovery_cutoff")
        if cutoff is not None and not (type(cutoff) is int and cutoff >= 0):
            raise ValueError("invalid reconciliation cursor field: recovery_cutoff")
        fields["recovery_cutoff"] = cutoff
        paused = value.get("recovery_paused", False)
        if type(paused) is not bool:
            raise ValueError("invalid reconciliation cursor field: recovery_paused")
        fields["recovery_paused"] = paused
        return fields

    @staticmethod
    def _empty_value() -> dict[str, Any]:
        return {
            "seq": 0,
            "generation": 0,
            "transcript_bytes": 0,
            "transcript_tokens": 0,
            "early_trigger_seq": 0,
            "pending_failures": [],
            "completed_ranges": [],
            "terminal_receipts": [],
            "last_failure": None,
            "scanner_failure": None,
            "recovery_quarantine_id": None,
            "recovery_cutoff": None,
            "recovery_paused": False,
        }

    def _read(self) -> PersistedState:
        try:
            payload = self.path.read_bytes()
        except FileNotFoundError:
            return Missing()
        except OSError as exc:
            return self._broken_read(self.path, exc)
        return self._decode_cursor_payload(self.path, payload)

    @classmethod
    def _decode_cursor_payload(
        cls, path: Path, payload: bytes | None
    ) -> PersistedState:
        if payload is None:
            return Missing()
        try:
            value = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return Broken(
                path,
                cls._decode_reason(exc),
                "back up the cursor, restore or repair valid JSON, and restart",
                payload,
            )
        if not isinstance(value, dict):
            return Broken(
                path,
                "invalid reconciliation cursor: expected an object",
                "back up the cursor, restore or repair valid JSON, and restart",
                payload,
            )
        try:
            return Loaded(cls._normalize_cursor(value))
        except ValueError as exc:
            return Broken(
                path,
                str(exc),
                "back up the cursor, restore or repair valid JSON, and restart",
                payload,
            )

    @classmethod
    def _normalize_cursor(cls, value: Mapping[str, Any]) -> dict[str, Any]:
        normalized = cls._empty_value()
        cls._normalize_cursor_scalars(value, normalized)
        cls._normalize_cursor_records(value, normalized)
        last_failure = value.get("last_failure")
        if last_failure is not None and cls._parse_failure(last_failure) is None:
            raise ValueError("invalid reconciliation cursor field: last_failure")
        normalized["last_failure"] = last_failure
        normalized.update(cls._recovery_fields(value))
        for key, item in value.items():
            if key not in normalized:
                normalized[key] = item
        scanner_failure = value.get("scanner_failure")
        if scanner_failure is not None:
            if not isinstance(scanner_failure, dict):
                raise ValueError("invalid reconciliation cursor field: scanner_failure")
            seq = scanner_failure.get("seq")
            cause = scanner_failure.get("cause")
            if type(seq) is not int or seq < 0 or not isinstance(cause, str):
                raise ValueError("invalid reconciliation cursor field: scanner_failure")
            normalized["scanner_failure"] = {"seq": seq, "cause": cause}
        return normalized

    @staticmethod
    def _normalize_cursor_scalars(
        value: Mapping[str, Any], normalized: dict[str, Any]
    ) -> None:
        for name in (
            "seq",
            "generation",
            "transcript_bytes",
            "transcript_tokens",
            "early_trigger_seq",
        ):
            candidate = value.get(name, 0)
            if type(candidate) is not int or candidate < 0:
                raise ValueError(f"invalid reconciliation cursor field: {name}")
            normalized[name] = candidate

    @classmethod
    def _normalize_cursor_records(
        cls, value: Mapping[str, Any], normalized: dict[str, Any]
    ) -> None:
        for name in (
            "pending_failures",
            "completed_ranges",
            "terminal_receipts",
        ):
            candidate = value.get(name, [])
            if not isinstance(candidate, list) or not all(
                isinstance(item, dict) for item in candidate
            ):
                raise ValueError(f"invalid reconciliation cursor field: {name}")
            for item in candidate:
                cls._validate_cursor_record(name, item)
            normalized[name] = candidate

    @classmethod
    def _validate_cursor_record(
        cls, name: str, item: Mapping[str, Any]
    ) -> None:
        if name == "pending_failures":
            required = {
                "key": str,
                "seq_start": int,
                "seq_end": int,
                "reason": str,
                "attempt_count": int,
            }
        elif name == "completed_ranges":
            required = {"seq_start": int, "seq_end": int}
        else:
            cls._validate_terminal_record(item)
            return
        for field, expected in required.items():
            candidate = item.get(field)
            if type(candidate) is not expected:
                raise ValueError(f"invalid reconciliation cursor field: {name}.{field}")
        start = item["seq_start"]
        end = item["seq_end"]
        if start < 0 or end < start:
            raise ValueError(f"invalid reconciliation cursor field: {name}.range")
        if name == "pending_failures" and (
            item["attempt_count"] < 0
            or type(item.get("retry_after")) not in (int, float)
        ):
            raise ValueError(f"invalid reconciliation cursor field: {name}.attempt")

    @staticmethod
    def _validate_terminal_record(item: Mapping[str, Any]) -> None:
        required = {
            "key": str,
            "seq_start": int,
            "seq_end": int,
            "attempt_count": int,
            "validation_summary": str,
            "occurred_at": str,
        }
        for field, expected in required.items():
            if type(item.get(field)) is not expected:
                raise ValueError(f"invalid terminal receipt field: {field}")
        if (
            item["seq_start"] < 0
            or item["seq_end"] < item["seq_start"]
            or item["attempt_count"] < 0
        ):
            raise ValueError("invalid terminal receipt counters")

    @staticmethod
    def _decode_reason(exc: json.JSONDecodeError | UnicodeDecodeError) -> str:
        if isinstance(exc, json.JSONDecodeError):
            return f"malformed JSON at byte offset {exc.pos}"
        return f"invalid UTF-8 at byte offset {exc.start}"

    @staticmethod
    def _os_reason(exc: OSError) -> str:
        return exc.strerror or type(exc).__name__

    @classmethod
    def _broken_read(cls, path: Path, exc: OSError) -> Broken:
        return Broken(
            path,
            f"could not read: {cls._os_reason(exc)}",
            "restore read access and restart",
            None,
        )

    def _require_writable(self) -> None:
        broken = self.broken
        if broken is not None:
            raise RuntimeError(broken.status_line())

    def _write_outcome_diagnostics(
        self,
        successes: list[ReconciliationOutcome],
        failures: list[tuple[ReconciliationFailure, int]],
        occurred_at: str,
    ) -> None:
        for outcome in successes:
            self._write_success_diagnostic(
                seq_start=outcome.seq_start,
                seq_end=outcome.seq_end,
                entries=outcome.entries or 0,
                occurred_at=occurred_at,
            )
        for failure, attempt_count in failures:
            self._write_diagnostic(failure, attempt_count)

    def _write_diagnostic(
        self,
        failure: ReconciliationFailure,
        attempt_count: int,
    ) -> None:
        write_stream_diagnostic(
            self.diagnostics_path,
            {
                "timestamp": failure.occurred_at,
                "project_id": self.project_id,
                "session_id": self.session_id,
                "seq_start": failure.seq_start,
                "seq_end": failure.seq_end,
                "attempt_count": attempt_count,
                "outcome": "failed",
            },
        )

    def _write_success_diagnostic(
        self,
        *,
        seq_start: int,
        seq_end: int,
        entries: int,
        occurred_at: str,
    ) -> None:
        record: dict[str, object] = {
            "timestamp": occurred_at,
            "project_id": self.project_id,
            "session_id": self.session_id,
            "seq_start": seq_start,
            "seq_end": seq_end,
            "outcome": "applied" if entries else "no_change",
        }
        if entries:
            record["entries"] = entries
        write_stream_diagnostic(self.diagnostics_path, record)

    @staticmethod
    def _sanitize_summary(message: str) -> str:
        return " ".join((message or "unknown reconciliation failure").split())[:240]

    @staticmethod
    def _valid_usage(usage: object) -> dict[str, int]:
        if not isinstance(usage, Mapping):
            return {}
        return {
            key: value
            for key, value in usage.items()
            if isinstance(key, str) and type(value) is int and value >= 0
        }

    @staticmethod
    def _failure_dict(failure: ReconciliationFailure) -> dict[str, object]:
        return {
            "occurred_at": failure.occurred_at,
            "message": failure.message,
            "seq_start": failure.seq_start,
            "seq_end": failure.seq_end,
            "terminal": failure.terminal,
        }

    @staticmethod
    def _parse_failure(value: object) -> ReconciliationFailure | None:
        if not isinstance(value, Mapping):
            return None
        occurred_at = value.get("occurred_at")
        message = value.get("message")
        seq_start = value.get("seq_start")
        seq_end = value.get("seq_end")
        terminal = value.get("terminal")
        if (
            not isinstance(occurred_at, str)
            or not isinstance(message, str)
            or type(seq_start) is not int
            or type(seq_end) is not int
            or type(terminal) is not bool
        ):
            return None
        return ReconciliationFailure(occurred_at, message, seq_start, seq_end, terminal)

    @staticmethod
    def _parse_work(value: Mapping[str, Any]) -> ReconciliationWork:
        return ReconciliationWork(
            key=str(value["key"]),
            seq_start=int(value["seq_start"]),
            seq_end=int(value["seq_end"]),
            reason=str(value["reason"]),
            attempt_count=int(value["attempt_count"]),
            retry_after=float(value["retry_after"]),
        )

    @staticmethod
    def _parse_terminal(value: Mapping[str, Any]) -> TerminalReceipt:
        return TerminalReceipt(
            key=str(value["key"]),
            seq_start=int(value["seq_start"]),
            seq_end=int(value["seq_end"]),
            attempt_count=int(value["attempt_count"]),
            validation_summary=str(value["validation_summary"]),
            occurred_at=str(value["occurred_at"]),
            skipped_calls=(
                int(value["estimated_calls"]) if value.get("reason") == "resume-window" else None
            ),
        )
