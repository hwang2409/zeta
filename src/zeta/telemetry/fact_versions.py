"""Digest only the redacted artifact supplied by its actual composition owner."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .facts import (
    Dimension,
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    Result,
    VersionFact,
)
from .recorder import ObservationRecorder
from .redaction import canonicalize


def artifact(dimension: Dimension, value: object) -> VersionFact:
    try:
        digest = canonicalize(value).hash.removeprefix('v2:')
        return VersionFact(dimension, digest)
    except Exception:  # noqa: BLE001 - redaction failure is not a failed load or commit
        return VersionFact(dimension, reason='unavailable')


def versions(recorder: ObservationRecorder, kind: Kind, values: Sequence[VersionFact]) -> None:
    op = recorder.begin_operation(Operation(kind))
    for fact in values:
        op.version(fact)
    op.finish(OperationOutcome(kind, Result.SUCCESS))


def publication(home: Path, spec: Operation, *, target: str | None = None) -> None:
    op = ObservationRecorder.begin_home_operation(home, spec)
    if target is not None:
        op.link(LinkFact('target', target))
    op.finish(OperationOutcome(Kind.PUBLICATION, Result.SUCCESS))
