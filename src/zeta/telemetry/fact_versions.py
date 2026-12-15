"""Digest only the redacted artifact supplied by its actual composition owner."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from .facts import (
    Decision,
    DecisionFact,
    Dimension,
    Kind,
    LinkFact,
    NotificationKind,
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


def versions(recorder: ObservationRecorder, kind: Kind, values: Sequence[VersionFact],
             *, result: Result = Result.SUCCESS) -> None:
    op = recorder.begin_operation(Operation(kind))
    for fact in values:
        op.version(fact)
    op.finish(OperationOutcome(kind, result))


def publication(home: Path, spec: Operation, *, target: str | None = None,
                force: bool = False, result: Result = Result.SUCCESS) -> None:
    op = ObservationRecorder.begin_home_operation(home, spec)
    if target is not None:
        op.link(LinkFact('target', target))
        op.decision(DecisionFact(Decision.NOT_OBSERVABLE))  # remote incarnation
    if force:
        op.decision(DecisionFact(Decision.FORCE))
    op.decision(DecisionFact(Decision.REPLACEMENT if spec.subject_owner is not None
                             and spec.current_owner is not None else Decision.PUBLISH))
    op.finish(OperationOutcome(Kind.PUBLICATION, result))


def decision(recorder: ObservationRecorder | None, kind: Kind, trigger: Decision,
             *, result: Result = Result.SUCCESS, before: int | None = None,
             after: int | None = None, link: LinkFact | None = None,
             notification_kind: NotificationKind | None = None,
             socket_path: Path | None = None, on_unavailable: Callable[[], None] | None = None) -> None:
    if recorder is not None:
        op = recorder.begin_operation(Operation(kind), socket_path=socket_path, on_unavailable=on_unavailable)
        if link is not None:
            op.link(link)
        op.decision(DecisionFact(trigger, before, after, notification_kind=notification_kind))
        op.finish(OperationOutcome(kind, result))
