"""Physical association ownership. No I/O, clock, or current-branch dependency."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ...checkpoints import ConversationIntegrityError
from .._delivery_fold import staged_notification_ids
from . import (
    _ROW,
    STAGED_CONTEXT,
    WorkIdentity,
    _eligible_work,
    _StoredRegistration,
    validate_matches,
    validate_registration,
)


@dataclass(frozen=True, slots=True)
class AssociationOwner:
    registration_row_id: str
    source_notification_id: str
    owner_row_id: str
    owner_kind: Literal['registration', 'staged_message', 'notification_ack']
    correlation_key: str
    work: WorkIdentity

    def item(self) -> dict[str, Any]:
        return {
            'correlation_key': self.correlation_key,
            'work': self.work.wire(),
            'source': {'notification_id': self.source_notification_id},
        }


class AssociationFold:
    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self.canonical_by_work: dict[WorkIdentity, tuple[str, _StoredRegistration]] = {}
        self.consumed_by_registration: dict[str, AssociationOwner] = {}
        self.association_by_source: dict[str, str] = {}
        self.parents: dict[str, str | None] = {}
        self._terminal: dict[str, WorkIdentity] = {}
        self._delivered: dict[str, tuple[str, ...]] = {}
        # Only the unchanged v1 registration refusal uses this physical work set.
        self.delivered_work: set[WorkIdentity] = set()

    def _ancestors(self, parent: str | None) -> Iterator[str]:
        while parent is not None:
            yield parent
            parent = self.parents[parent]

    def select_source(self, work: WorkIdentity, lineage: Iterable[str]) -> str | None:
        source = None
        for row_id in lineage:
            for candidate in self._delivered.get(row_id, ()):
                if self._terminal[candidate] == work:
                    if source is not None and source != candidate:
                        raise ConversationIntegrityError('multiple terminal sources on one lineage')
                    source = candidate
        return source

    def record_notification(self, row_id: str, parent: str | None, work: WorkIdentity | None) -> None:
        self.parents[row_id] = parent
        if work is not None:
            self._terminal[row_id] = work

    def _record_delivery(self, row_id: str, sources: Iterable[str]) -> None:
        eligible = tuple(source for source in sources if source in self._terminal)
        if eligible:
            self._delivered[row_id] = eligible
            self.delivered_work.update(self._terminal[source] for source in eligible)

    def _consume(
        self, row_id: str, kind: Literal['registration', 'staged_message', 'notification_ack'],
        ref: tuple[str, _StoredRegistration], source: str,
    ) -> None:
        registration_id, row = ref
        previous = self.consumed_by_registration.get(registration_id)
        if previous is not None:
            if kind == 'staged_message' and previous.source_notification_id != source:
                raise ConversationIntegrityError('conflicting staged notification context source')
            return
        if source in self.association_by_source:
            raise ConversationIntegrityError('duplicate notification context source')
        self.consumed_by_registration[registration_id] = AssociationOwner(
            registration_id, source, row_id, kind, row.request.correlation_key, row.request.work,
        )
        self.association_by_source[source] = registration_id

    def feed(self, row_id: str, parent: str | None, kind: str, data: Mapping[str, Any]) -> None:
        try:
            self._feed(row_id, parent, kind, data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ConversationIntegrityError(f'invalid notification context at {row_id}') from exc

    def _feed(self, row_id: str, parent: str | None, kind: str, data: Mapping[str, Any]) -> None:
        self.parents[row_id] = parent
        if kind == 'notification':
            work = _eligible_work(data.get('kind'), data.get('task_id'), data.get('child_instance_id'), data.get('display_only'))
            self.record_notification(row_id, parent, work)
        elif kind == _ROW:
            row = validate_registration(self._session_id, data)
            work = row.request.work
            if work in self.canonical_by_work:
                raise ConversationIntegrityError('duplicate notification context registration')
            ref = (row_id, row)
            self.canonical_by_work[work] = ref
            if (source := row.terminal_source) is not None:
                if source != self.select_source(work, self._ancestors(parent)):
                    raise ConversationIntegrityError('invalid registration terminal source')
                self._consume(row_id, 'registration', ref, source)
        elif kind == 'notification_ack':
            source = data['notification_id']
            self._record_delivery(row_id, (source,))
            if (ref := self.canonical_by_work.get(self._terminal.get(source))) is not None:
                self._consume(row_id, 'notification_ack', ref, source)
        elif kind == 'message':
            metadata = data['message'].get('metadata') or {}
            sources = staged_notification_ids(metadata)
            self._record_delivery(row_id, sources)
            if STAGED_CONTEXT not in metadata:
                return
            seen = set()
            for claim in validate_matches(self._session_id, metadata[STAGED_CONTEXT]):
                work = WorkIdentity.parse(self._session_id, claim['work'])
                ref = self.canonical_by_work.get(work)
                if (work in seen or ref is None or ref[0] != claim['registration_row_id']
                        or ref[1].request.correlation_key != claim['correlation_key']):
                    raise ConversationIntegrityError('invalid staged notification context registration')
                seen.add(work)
                for source in claim['notification_ids']:
                    if source not in sources or self._terminal.get(source) != work:
                        raise ConversationIntegrityError('invalid staged notification context source')
                    self._consume(row_id, 'staged_message', ref, source)
