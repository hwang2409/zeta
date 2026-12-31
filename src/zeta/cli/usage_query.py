"""Owner-local retained usage; no writes, account lookup, or transcript output."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from ..attention_forks import AttentionFork, read_attention_fork
from ..core.checkpoints import ConversationEntry, load_session_json
from ..core.session_files import (
    child_directory,
    descend_directory,
    open_session_file,
    read_session_file,
    session_root,
)
from ..core.session_metadata import SessionMetadata
from ..protocol.types import ASSISTANT_RESPONSE_COMPLETED, ASSISTANT_RESPONSE_STATE
from ..protocol.usage import PERSISTED_USAGE_KEYS
from ..storage_format import open_reader
from ._usage_transcript import physical_entries

UsageGroup = Literal["session", "conversation", "project", "model", "account"]
# Only identifiers, never arbitrary display strings, URLs, or free text.
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_ROOT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_CHILD = re.compile(r"[1-9][0-9]{0,17}")
_DEFAULT_WINDOW = timedelta(days=7)
_MAX_DEPTH = 16
_META_BYTES = 64 * 1024


@dataclass(frozen=True)
class UsageLimits:
    directory_entries: int = 4096
    logs: int = 512
    log_bytes: int = 8 * 1024 * 1024
    total_log_bytes: int = 32 * 1024 * 1024

    def __post_init__(self) -> None:
        defaults = (4096, 512, 8 * 1024 * 1024, 32 * 1024 * 1024)
        values = self.directory_entries, self.logs, self.log_bytes, self.total_log_bytes
        for value, ceiling in zip(values, defaults, strict=True):
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError("invalid retained usage scan limit")


_DEFAULT_LIMITS = UsageLimits()


@dataclass(frozen=True)
class TokenStats:
    requests: int
    input_tokens: int | None
    cache_read_input_tokens: int | None
    cache_creation_input_tokens: int | None
    output_tokens: int | None
    reasoning_output_tokens: int | None
    observed_input_tokens: int | None
    total_tokens: int | None
    missing_input: int
    missing_output: int


@dataclass(frozen=True)
class UsageRow:
    # None means unknown, not the string "unknown" or today's selection.
    key: tuple[str | None, ...]
    stats: TokenStats


@dataclass(frozen=True)
class UsageCoverage:
    # Counters apply to the scan; missing dimensions apply to selected requests,
    # except undated, which also counts requests excluded from rolling windows.
    readable_logs: int
    unreadable_logs: int
    capped_logs: int
    directory_gaps: int
    metadata_gaps: int
    inherited_rows: int
    unverified_origin_rows: int
    undated: int
    unknown_model: int
    unknown_project: int
    unknown_account: int
    partial: bool


@dataclass(frozen=True)
class UsageResult:
    start: datetime | None
    as_of: datetime
    group: UsageGroup
    rows: tuple[UsageRow, ...]
    total: TokenStats
    coverage: UsageCoverage


@dataclass(frozen=True, slots=True)
class _Fact:
    started: datetime | None
    provider: str | None
    model: str | None
    tokens: tuple[int | None, ...]


@dataclass(frozen=True, slots=True)
class _Row:
    id: str
    parent: str | None
    fact: _Fact | None
    fork_marker: bool


@dataclass(frozen=True, slots=True)
class _Log:
    rows: tuple[_Row, ...]
    project: str | None
    parent: str | None
    fork: AttentionFork | None
    fork_unreadable: bool


def _label(value: object, pattern: re.Pattern[str] = _LABEL) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _request_time(value: object) -> datetime | None:
    if not isinstance(value, str) or len(value) > 48 or "T" not in value:
        return None
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.astimezone(UTC) if stamp.utcoffset() is not None else None
    except (ValueError, OverflowError):
        return None


def _project_row(entry: ConversationEntry) -> _Row:
    message = entry.data["message"] if entry.type == "message" else {}
    metadata = message.get("metadata", {})
    fact = None
    if message.get("role") == "assistant" and metadata.get(ASSISTANT_RESPONSE_STATE) == ASSISTANT_RESPONSE_COMPLETED:
        timing = metadata.get("request_timing")
        usage = metadata.get("provider_usage")
        usage = usage if isinstance(usage, Mapping) else {}
        fact = _Fact(
            _request_time(timing.get("started_at")) if isinstance(timing, Mapping) else None,
            _label(metadata.get("account_provider")),
            _label(metadata.get("model")),
            tuple(value if type(value := usage.get(key)) is int and value >= 0 else None
                  for key in PERSISTED_USAGE_KEYS),
        )
    return _Row(
        entry.id, entry.parent_id, fact,
        message.get("role") == "system" and metadata.get("origin") == "harness"
        and metadata.get("kind") == "attention_fork",
    )


def _identity(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_nlink


class _Capped(ValueError):
    pass


@dataclass
class _Scan:
    limits: UsageLimits
    entries: int = 0
    attempted: int = 0
    bytes: int = 0
    unreadable: int = 0
    capped: int = 0
    directory_gaps: int = 0
    metadata_gaps: int = 0
    logs: dict[str, _Log | None] = field(default_factory=dict)

    def names(self, fd: int, pattern: re.Pattern[str]) -> list[str]:
        names: list[str] = []
        with os.scandir(fd) as entries:
            for entry in entries:
                if self.entries >= self.limits.directory_entries:
                    # Do not take an arbitrary filesystem-order sample.
                    self.directory_gaps += 1
                    return []
                self.entries += 1
                if pattern.fullmatch(entry.name) and (
                    entry.is_dir(follow_symlinks=False) or entry.is_symlink()
                ):
                    names.append(entry.name)
        return sorted(names)

    def read(self, path: Path, fd: int, handle: str) -> _Log | None:
        if handle in self.logs:
            return self.logs[handle]
        log = None
        try:
            if self.attempted >= self.limits.logs:
                raise _Capped
            self.attempted += 1
            flags = os.O_RDONLY
            log_fd = open_session_file(fd, "conversation.jsonl", flags)
            try:
                source_stat = os.fstat(log_fd)
                size = source_stat.st_size
                if size > min(self.limits.log_bytes, self.limits.total_log_bytes - self.bytes):
                    raise _Capped
                self.bytes += size
                rows = tuple(map(_project_row, physical_entries(log_fd, source_stat, path.name)))
                current_fd = open_session_file(fd, "conversation.jsonl", flags)
                try:
                    if _identity(source_stat) != _identity(os.fstat(current_fd)):
                        raise ValueError("transcript changed")
                finally:
                    os.close(current_fd)
            finally:
                os.close(log_fd)
            project = parent = None
            try:
                meta = load_session_json(read_session_file(fd, "meta.json", limit=_META_BYTES))
                if not isinstance(meta, dict) or meta.get("session_id") != path.name:
                    raise ValueError("invalid retained metadata")
                owner = SessionMetadata.from_dict(meta, path=path / "meta.json")
                project = _label(owner.project_id)
                parent = _label(owner.parent_session_id, _ROOT)
            except FileNotFoundError:
                pass  # child stores need not publish owner metadata
            except (OSError, ValueError, TypeError):
                self.metadata_gaps += 1
            fork = None
            fork_unreadable = False
            if ":" not in handle:
                try:
                    fork = read_attention_fork(path, directory_fd=fd)
                except (OSError, ValueError, TypeError):
                    self.metadata_gaps += 1
                    fork_unreadable = True
            log = _Log(rows, project, parent, fork, fork_unreadable)
        except _Capped:
            self.capped += 1
        except (OSError, ValueError, TypeError, KeyError):
            self.unreadable += 1
        self.logs[handle] = log
        return log

    def walk(self, parent_fd: int, path: Path, handle: str, names: tuple[str, ...]) -> None:
        try:
            with descend_directory(parent_fd, names) as fd:
                self.read(path, fd, handle)
                try:
                    with child_directory(fd, "agents") as agents:
                        children = self.names(agents, _CHILD)
                        if children and handle.count(":") >= _MAX_DEPTH:
                            self.directory_gaps += 1
                            return
                        for name in children:
                            if self.attempted >= self.limits.logs:
                                self.directory_gaps += 1
                                break
                            self.walk(agents, path / "agents" / name, f"{handle}:{name}", (name,))
                except FileNotFoundError:
                    return
        except OSError:
            self.unreadable += 1
            self.directory_gaps += 1


def _verify_prefix(log: _Log, prefix: tuple[_Row, ...], source: _Log | None) -> bool:
    """A published fork copies a branch prefix, not a timestamp or text match."""
    if log.fork is None or source is None:
        return False
    by_id = {row.id: row for row in source.rows}
    anchor = by_id.get(log.fork.forked_at_entry)
    if anchor is None:
        return False
    end = prefix[-1]
    # Tool-call cuts can stop before the anchor or include following results.
    for descendant, ancestor in ((anchor, end), (end, anchor)):
        cursor = by_id.get(descendant.id)
        while cursor is not None and cursor.id != ancestor.id:
            cursor = by_id.get(cursor.parent) if cursor.parent is not None else None
        if cursor is not None:
            break
    else:
        return False
    parent = None
    for row in prefix:
        if row.parent != parent or by_id.get(row.id) != row:
            return False
        parent = row.id
    return True


@dataclass
class _Sum:
    requests: int = 0
    known: dict[str, int] = field(default_factory=dict)
    missing_input: int = 0
    missing_output: int = 0

    def add(self, fact: _Fact) -> None:
        self.requests += 1
        for key, value in zip(PERSISTED_USAGE_KEYS, fact.tokens, strict=True):
            if value is not None:
                self.known[key] = self.known.get(key, 0) + value
        # Cache fields are optional breakouts; a missing base input field is
        # incomplete even when a cache component is known.
        self.missing_input += fact.tokens[0] is None
        self.missing_output += fact.tokens[3] is None

    def finish(self, *, partial: bool) -> TokenStats:
        uncached, read, write, output, reasoning = (self.known.get(key) for key in PERSISTED_USAGE_KEYS)
        components = [value for value in (uncached, read, write) if value is not None]
        input_total = sum(components) if components else None
        total = None
        if not (partial or self.missing_input or self.missing_output) and input_total is not None and output is not None:
            total = input_total + output
        return TokenStats(self.requests, uncached, read, write, output, reasoning,
                          input_total, total, self.missing_input, self.missing_output)


def query_usage(
    home: Path, *, session: str | None = None, since: timedelta | None = _DEFAULT_WINDOW,
    as_of: datetime | None = None, group: UsageGroup = "session", limits: UsageLimits = _DEFAULT_LIMITS,
    roots: frozenset[str] | None = None,
) -> UsageResult:
    """Query retained native completions for an owner-authorized local home.

    A full root or child handle selects only that subtree. Lifetime (since=None)
    requires a handle and includes undated completions. This is bounded, blocking
    I/O, not a home-wide snapshot: run off the event loop. No account is known.
    ``roots``, when set, is the caller's authorized root set: only those roots
    are walked or read for fork lineage, and nothing else in the home is listed.
    """
    if group not in ("session", "conversation", "project", "model", "account"):
        raise ValueError("invalid retained usage group")
    parts = session.split(":") if session is not None else []
    if session is not None and (not _ROOT.fullmatch(parts[0]) or len(parts) > _MAX_DEPTH + 1
                                or any(not _CHILD.fullmatch(name) for name in parts[1:])):
        raise ValueError("invalid retained usage session handle")
    if roots is not None and (parts and parts[0] not in roots or not all(map(_ROOT.fullmatch, roots))):
        raise ValueError("retained usage session is outside the authorized roots")
    if as_of is not None and as_of.utcoffset() is None:
        raise ValueError("retained usage as_of must be timezone-aware")
    end = datetime.now(UTC) if as_of is None else as_of.astimezone(UTC)
    if since is None and session is None or since is not None and not timedelta(0) < since <= timedelta(days=365):
        raise ValueError("invalid retained usage window")
    start = None if since is None else end - since
    root = home / "sessions"
    scan = _Scan(limits)
    inherited = unverified = undated = unknown_model = unknown_project = 0
    total = _Sum()
    groups: dict[tuple[str | None, ...], _Sum] = {}
    try:
        with open_reader(home), session_root(root) as fd:
            if parts:
                components = (parts[0], *(part for child in parts[1:] for part in ("agents", child)))
                scan.walk(fd, root.joinpath(*components), ":".join(parts), components)
            else:
                for name in sorted(roots) if roots is not None else scan.names(fd, _ROOT):
                    if scan.attempted >= limits.logs:
                        scan.directory_gaps += 1
                        break
                    scan.walk(fd, root / name, name, (name,))
            selected = tuple(scan.logs.items())
            for handle, log in selected:
                if log is None:
                    continue
                root_id = handle.split(":", 1)[0]
                rows = log.rows
                # Each publication appends one marker after the copied prefix.
                # A nested fork can contain earlier markers from its source.
                if ":" not in handle:
                    marker = next((i for i in reversed(range(len(rows))) if rows[i].fork_marker), None)
                    if marker is not None or log.fork is not None or log.fork_unreadable or log.parent:
                        prefix = rows if marker is None else rows[:marker]
                        source_id = _label(log.fork.forked_from_session, _ROOT) if log.fork else None
                        source = None
                        if source_id is not None and source_id != root_id and prefix and (
                            roots is None or source_id in roots
                        ):
                            try:
                                with child_directory(fd, source_id) as source_fd:
                                    source = scan.read(root / source_id, source_fd, source_id)
                            except OSError:
                                pass  # unavailable lineage, not an extra charge
                        count = sum(row.fact is not None for row in prefix)
                        if marker is not None and prefix and _verify_prefix(log, prefix, source):
                            inherited += count
                        else:
                            unverified += count
                        rows = () if marker is None else rows[marker + 1:]
                for row in rows:
                    if (fact := row.fact) is None:
                        continue
                    undated += fact.started is None
                    if fact.started is None and start is not None:
                        continue
                    if fact.started is not None and (fact.started >= end or start is not None and fact.started < start):
                        continue
                    unknown_model += fact.model is None
                    unknown_project += log.project is None
                    key = {
                        "session": (root_id,), "conversation": (handle,), "project": (log.project,),
                        "model": (fact.provider, fact.model), "account": (None,),
                    }[group]
                    total.add(fact)
                    groups.setdefault(key, _Sum()).add(fact)
    except FileNotFoundError:
        if os.path.lexists(root):
            scan.directory_gaps += 1
        # A valid home with no sessions directory has no usage yet: no data, not a gap.
    except (OSError, ValueError):
        scan.directory_gaps += 1
    partial = bool(scan.unreadable or scan.capped or scan.directory_gaps or scan.metadata_gaps
                   or unverified or (start is not None and undated)
                   or total.missing_input or total.missing_output)
    coverage = UsageCoverage(
        sum(log is not None for log in scan.logs.values()), scan.unreadable, scan.capped,
        scan.directory_gaps, scan.metadata_gaps, inherited, unverified, undated,
        unknown_model, unknown_project, total.requests, partial,
    )
    return UsageResult(
        start, end, group,
        tuple(UsageRow(key, stats.finish(partial=partial)) for key, stats in
              sorted(groups.items(), key=lambda item: tuple(value or "" for value in item[0]))),
        total.finish(partial=partial), coverage,
    )
