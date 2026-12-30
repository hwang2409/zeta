"""Typed, durable CI observations. Only the local producer writes these facts."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from ..core import session_files
from ..core.session import read_session_metadata, validate_session_id
from ..core.store._child_runs import child_run_segments

_MAX_GENERATION = 2**63 - 1
MAX_CI_CHECKS = 256
_MAX_LINKS = 4
_FILE = 'fleet-ci-v1.json'
_LIMIT = 512 * 1024
_REPO = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9_.-]{1,100}', re.ASCII)
_HEAD = re.compile(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', re.ASCII)


class CiCheckState(StrEnum):
    QUEUED = 'queued'
    PENDING = 'pending'
    PASSED = 'passed'
    FAILED = 'failed'
    NEUTRAL = 'neutral'
    SKIPPED = 'skipped'
    CANCELED = 'canceled'

    @property
    def terminal(self) -> bool:
        return self not in (self.QUEUED, self.PENDING)


class CiCheckOrderError(ValueError):
    """A check run changed its terminal result without a new provider ID."""


class CiPublishResult(StrEnum):
    CURRENT = 'current'
    SUPERSEDED = 'superseded'
    STALE = 'stale'


def _number(value: object) -> bool:
    return type(value) is int and 0 < value <= _MAX_GENERATION


def _head(value: object) -> bool:
    return isinstance(value, str) and _HEAD.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class CiScope:
    root_session_id: str
    child_instance_id: str
    repository: str
    pr_number: int
    expected_head: str

    def __post_init__(self) -> None:
        validate_session_id(self.root_session_id)
        if ':' in self.root_session_id:
            raise ValueError('CI scope needs the root session ID')
        child_run_segments(self.root_session_id, self.child_instance_id)
        if not _REPO.fullmatch(self.repository) or self.repository.endswith(('/.', '/..')):
            raise ValueError('invalid CI repository')
        if not _number(self.pr_number) or not _head(self.expected_head):
            raise ValueError('invalid CI PR or expected head')
        object.__setattr__(self, 'repository', self.repository.lower())


@dataclass(frozen=True, slots=True)
class CiCheck:
    key: str  # Stable source-qualified identity, not command output or a URL.
    run_id: int  # Provider check-run ID (new per Actions job attempt) or legacy status ID.
    state: CiCheckState

    def __post_init__(self) -> None:
        if (not isinstance(self.key, str) or not 1 <= len(self.key.encode()) <= 128
                or not self.key.isprintable() or self.key.strip() != self.key
                or not _number(self.run_id)):
            raise ValueError('invalid CI check identity')
        object.__setattr__(self, 'state', CiCheckState(self.state))


@dataclass(frozen=True, slots=True)
class CiObservation:
    """Local reservation; pass it back unchanged after the fetch."""

    scope: CiScope
    generation: int
    _owner: tuple[int, int]


@dataclass(frozen=True, slots=True)
class CiSnapshot:
    scope: CiScope
    generation: int
    observed_head: str
    checks: tuple[CiCheck, ...]

    @property
    def superseded(self) -> bool:
        return self.scope.expected_head != self.observed_head


def child_components(root: str, child: str) -> tuple[str, ...]:
    return tuple(part for segment in child_run_segments(root, child) for part in ('agents', str(segment)))


def _owner(directory_fd: int) -> tuple[int, int]:
    stat = os.fstat(directory_fd)
    return stat.st_dev, stat.st_ino


@contextmanager
def _verified_child(home: Path, scope: CiScope) -> Iterator[int]:
    with session_files.session_directory(home / 'sessions', scope.root_session_id) as (_, root_fd):
        read_session_metadata(home / 'sessions', scope.root_session_id, directory_fd=root_fd)
        with session_files.descend_directory(
            root_fd, child_components(scope.root_session_id, scope.child_instance_id)
        ) as child_fd:
            lifecycle = json.loads(session_files.read_session_file(
                child_fd, 'agent_lifecycle.json', limit=_LIMIT,
            ))
            if not isinstance(lifecycle, dict) or lifecycle.get('handle') != scope.child_instance_id:
                raise ValueError('CI scope does not own the child directory')
            yield child_fd


def snapshots(child_fd: int, root: str, child: str) -> tuple[int, tuple[CiSnapshot, ...]]:
    """An absent ledger is unknown, not an empty successful check set."""
    try:
        raw = session_files.read_session_file(child_fd, _FILE, limit=_LIMIT)
    except FileNotFoundError:
        return 0, ()
    value = json.loads(raw)
    generation = value['generation']
    rows = value['links']
    if (value['root'] != root or value['child'] != child or not _number(generation)
            or not isinstance(rows, list) or len(rows) > _MAX_LINKS):
        raise ValueError('invalid CI ledger')
    result: dict[tuple[str, int], CiSnapshot] = {}
    for row in rows:
        scope = CiScope(root, child, row['repo'], row['pr'], row['expected'])
        generation_seen, head = row['generation'], row['head']
        if not _number(generation_seen) or generation_seen > generation or not _head(head):
            raise ValueError('invalid CI observation')
        raw_checks = row['checks']
        if not isinstance(raw_checks, list) or len(raw_checks) > MAX_CI_CHECKS:
            raise ValueError('invalid CI checks')
        checks = _check_set(tuple(CiCheck(**check) for check in raw_checks))
        key = _link(scope)
        if key in result or (head != scope.expected_head and checks):
            raise ValueError('invalid CI link')
        result[key] = CiSnapshot(scope, generation_seen, head, tuple(checks.values()))
    return generation, tuple(result[key] for key in sorted(result))


def _check_set(checks: tuple[CiCheck, ...]) -> dict[str, CiCheck]:
    if len(checks) > MAX_CI_CHECKS:
        raise ValueError('too many CI checks')
    result = {check.key: check for check in checks}
    if len(result) != len(checks):
        raise ValueError('too many CI checks or duplicate check identity')
    return result


def _link(scope: CiScope) -> tuple[str, int]:
    return scope.repository, scope.pr_number


def _save(fd: int, scope: CiScope, generation: int, rows: tuple[CiSnapshot, ...]) -> None:
    payload = json.dumps({
        'root': scope.root_session_id, 'child': scope.child_instance_id, 'generation': generation,
        'links': [
            {'repo': row.scope.repository, 'pr': row.scope.pr_number,
             'expected': row.scope.expected_head, 'head': row.observed_head,
             'generation': row.generation, 'checks': [asdict(check) for check in row.checks]}
            for row in rows
        ],
    }, ensure_ascii=False, separators=(',', ':')).encode()
    if len(payload) > _LIMIT:
        raise ValueError('CI ledger is too large')
    session_files.write_session_file(fd, _FILE, payload)


@contextmanager
def _write_child(home: Path, scope: CiScope) -> Iterator[int]:
    with _verified_child(home, scope) as child_fd:
        lock_fd = session_files.open_session_file(child_fd, f'{_FILE}.lock', os.O_CREAT | os.O_RDWR)
        try:
            if not session_files.flock_with_deadline(lock_fd):
                raise TimeoutError('CI ledger is busy')
            yield child_fd
        finally:
            os.close(lock_fd)


def reserve_ci(home: Path, scope: CiScope) -> CiObservation:
    """Reserve an ordered generation before loading PR/check data. Off-loop I/O."""
    with _write_child(home, scope) as fd:
        generation, rows = snapshots(fd, scope.root_session_id, scope.child_instance_id)
        if generation == _MAX_GENERATION:
            raise OverflowError('CI generation exhausted')
        if len(rows) == _MAX_LINKS and not any(_link(row.scope) == _link(scope) for row in rows):
            raise ValueError('too many CI links for child')
        _save(fd, scope, generation + 1, rows)
        return CiObservation(scope, generation + 1, _owner(fd))


def publish_ci(
    home: Path, observation: CiObservation, *, observed_head: str, checks: tuple[CiCheck, ...] = (),
) -> CiPublishResult:
    """Atomically publish one PR observation, with no effect on notification delivery."""
    scope = observation.scope
    if not _head(observed_head) or (observed_head != scope.expected_head and checks):
        raise ValueError('checks must belong to the expected head')
    incoming = _check_set(checks)
    with _write_child(home, scope) as fd:
        generation, rows = snapshots(fd, scope.root_session_id, scope.child_instance_id)
        if not _number(observation.generation) or observation.generation > generation or observation._owner != _owner(fd):
            raise ValueError('invalid CI reservation')
        links = {_link(row.scope): row for row in rows}
        key = _link(scope)
        old = links.get(key)
        same_head = old is not None and old.observed_head == observed_head == scope.expected_head
        newest = observation.generation
        if old is not None and old.generation >= newest:
            # Only head observations use the reservation order. A slow poll on
            # the still-current head may have seen a strictly newer check run.
            if not same_head or old.superseded or old.generation == newest:
                return CiPublishResult.STALE
            recorded = {check.key: check.run_id for check in old.checks}
            incoming = {name: check for name, check in incoming.items()
                        if check.run_id > recorded.get(name, 0)}
            if not incoming:
                return CiPublishResult.STALE
            newest = old.generation
        if same_head:
            for check in old.checks:
                new = incoming.get(check.key)
                if (new is not None and new.run_id == check.run_id
                        and check.key.startswith('check:') and check.state.terminal and new.state != check.state):
                    raise CiCheckOrderError('terminal check changed without a new check-run ID')
                if (new is None or new.run_id < check.run_id
                        or new.run_id == check.run_id and (check.state.terminal or
                            check.state is CiCheckState.PENDING and new.state is CiCheckState.QUEUED)):
                    incoming[check.key] = check
        if len(incoming) > MAX_CI_CHECKS or (key not in links and len(links) >= _MAX_LINKS):
            raise ValueError('CI link or check limit exceeded')
        links[key] = CiSnapshot(scope, newest, observed_head,
                                tuple(incoming[name] for name in sorted(incoming)))
        _save(fd, scope, generation, tuple(links.values()))
        return CiPublishResult.CURRENT if observed_head == scope.expected_head else CiPublishResult.SUPERSEDED


def read_ci(home: Path, scope: CiScope) -> CiSnapshot | None:
    """Read latest PR evidence, omitting checks not scoped to the requested head."""
    with _verified_child(home, scope) as fd:
        _, rows = snapshots(fd, scope.root_session_id, scope.child_instance_id)
        return next((CiSnapshot(scope, row.generation, row.observed_head,
                                row.checks if row.observed_head == scope.expected_head else ())
                     for row in rows if _link(row.scope) == _link(scope)), None)
