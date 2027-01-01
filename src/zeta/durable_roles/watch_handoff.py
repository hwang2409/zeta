"""Read exact acknowledged input and route pending work via its original ledger."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..core.session_files import reference_publication
from ..core.store import ConversationStore
from ..session_incarnation import SessionOwner, current_owner
from ..watch.authority import GitHubProof, WatchAccessRefused
from ..watch.effects import ReferenceAudience, WatchEffects, external_selector
from ..watch.github import verify_selector
from ..watch.ledger import Ledger, Record, TransferDestination
from ..watch.polling import RateLimited
from ..watch.references import WatchOwner
from ..watch.service import bound_grant
from .records import RoleError, RoleRecord, RoleRef
from .references import Permit, authorize_roots, open_roots

if TYPE_CHECKING:
    from ..storage_format import WriterLease

_UNAVAILABLE = "role reference unavailable"


def watch_refs(record: RoleRecord) -> tuple[RoleRef, ...]:
    return tuple(ref for ref in record.handoff.refs if ref.incarnation is not None)


def strict_store(lease: WriterLease, root: str, fd: int) -> ConversationStore:
    return ConversationStore(
        lease.home / "sessions", session_id=root, _must_exist=True,
        _read_only=True, _strict_snapshot=True, _expected_directory=os.fstat(fd), _storage_lease=lease,
    )


def retired_transfers(previous: RoleRecord, successor: RoleRecord) -> tuple[RoleRef, ...]:
    return tuple(ref for ref in watch_refs(previous)
                 if ref.kind == "watch_transfer" and ref not in successor.handoff.refs)


def _require_closed(lease: WriterLease, project: str, previous: RoleRecord, ref: RoleRef, store: ConversationStore) -> None:
    """A transfer retires only after its ledger row is terminal and nothing remains to deliver."""
    target = current_owner(lease.home, previous.current_root)
    if ref.incarnation is None or target is None:
        raise RoleError(_UNAVAILABLE)
    stamp = TransferDestination(project, previous.role_id, previous.generation - 1, previous.handoff.switch_id,
                                previous.current_root, target.source_incarnation_id)
    with WatchOwner(SessionOwner(ref.source_root, ref.incarnation)).open(lease) as ledger:
        rows = ledger.records(lambda row: row.watch_id == ref.item_id)
    fold = store.delivery_fold
    delivered = fold.watch_results.get(ref.item_id)
    if len(rows) != 1 or rows[0].destination != stamp or rows[0].state != "settled":
        raise RoleError(_UNAVAILABLE)
    row = rows[0]
    if row.result is None:
        closed = delivered is None and row.admission == "watch_evidence_too_large"
    else:
        closed = (delivered is not None and row.admission is None and ref.item_id not in fold.active_notifications
                  and ref.item_id not in fold.staged_watch_inputs)
    if not closed:
        raise RoleError(_UNAVAILABLE)


def require_transfer_continuity(
    lease: WriterLease, project: str, previous: RoleRecord, successor: RoleRecord, store: ConversationStore,
) -> None:
    """Retire an incoming transfer only when closed; never supersede an interrupted CAS."""
    if any(ref.kind == "watch_transfer" for ref in watch_refs(previous) if ref in successor.handoff.refs):
        raise RoleError(_UNAVAILABLE)
    for ref in retired_transfers(previous, successor):
        _require_closed(lease, project, previous, ref, store)
    if not Ledger.present(store.directory_fd):
        return
    owner = current_owner(lease.home, previous.current_root)
    if owner is None:
        raise RoleError(_UNAVAILABLE)
    with WatchOwner(owner).open(lease) as ledger:
        armed = ledger.records(lambda row: row.destination is not None and
                               (row.destination.project, row.destination.role, row.destination.source_generation)
                               == (project, previous.role_id, previous.generation))
    for row in armed:
        stamp = row.destination
        assert stamp is not None
        ref = RoleRef("watch_transfer", previous.current_root, row.watch_id, owner.source_incarnation_id)
        if (stamp.switch, stamp.root) != (successor.handoff.switch_id, successor.current_root) or ref not in successor.handoff.refs:
            raise RoleError(_UNAVAILABLE)


@dataclass(frozen=True, slots=True)
class RoleWatches:
    """Exact role admission. The caller holds the role claim and root fences until join."""

    project: str
    record: RoleRecord
    permit: Permit
    effects: WatchEffects
    lease: WriterLease

    @property
    def root(self) -> str:
        return self.record.current_root

    def _authorize(self, ref: RoleRef) -> None:
        if ref not in self.record.handoff.refs:
            raise RoleError(_UNAVAILABLE)
        authorize_roots((self.root,), (ref,), self.permit)

    def _destination(self) -> WatchOwner:
        owner = current_owner(self.lease.home, self.root)
        if owner is None:
            raise RoleError(_UNAVAILABLE)
        return WatchOwner(owner)

    def _source(self, ref: RoleRef) -> WatchOwner:
        if ref.incarnation is None:
            raise RoleError(_UNAVAILABLE)
        return WatchOwner(SessionOwner(ref.source_root, ref.incarnation))

    def _candidate(self, ref: RoleRef) -> tuple[WatchOwner, Record]:
        self._authorize(ref)
        owner = self._source(ref)
        with owner.open(self.lease) as ledger:
            rows = ledger.records(lambda row: row.watch_id == ref.item_id)
        if len(rows) != 1:
            raise RoleError(_UNAVAILABLE)
        return owner, rows[0]

    def _receipt_row(self, ref: RoleRef, owner: WatchOwner, row: Record, store: ConversationStore) -> None:
        fold = store.delivery_fold
        accepted = fold.watch_results.get(ref.item_id)
        if (accepted is None or accepted.seq != ref.row_seq or ref.item_id in fold.active_notifications
            or ref.item_id in fold.staged_watch_inputs or row.result is None or row.destination is not None):
            raise RoleError(_UNAVAILABLE)
        coord = store.resident_refs()[accepted.seq - 1]
        if coord.id != ref.item_id or coord.type != "message" or coord.seq != ref.row_seq:
            raise RoleError(_UNAVAILABLE)
        original = store.entry(coord).data.get("watch_input")
        expected = {"session_id": ref.source_root, "incarnation_id": owner.root.source_incarnation_id, "run_id": None}
        if (not isinstance(original, dict) or original.get("owner") != expected
            or original.get("scope") != row.binding or original.get("result") != row.result):
            raise RoleError(_UNAVAILABLE)

    def _proof(
        self, ref: RoleRef, row: Record, owner: WatchOwner, *, generation: int,
        action: Literal["receipt", "transfer", "dispatch"],
    ) -> GitHubProof:
        selector = external_selector(row.spec)
        audience = ReferenceAudience(self.project, self.record.role_id, generation, owner, ref, action)
        with self.effects.open_reference(audience, selector, expected=bound_grant(row)) as (_, proof):
            verify_selector(selector, proof, row.result)
        return proof

    def _stamp(self, target: WatchOwner) -> TransferDestination:
        return TransferDestination(
            self.project, self.record.role_id, self.record.generation - 1, self.record.handoff.switch_id,
            self.root, target.root.source_incarnation_id,
        )

    @contextmanager
    def publish(self, previous: RoleRecord, store: ConversationStore, fds: dict[str, int]) -> Iterator[None]:
        """Publish pins and close original admission before CAS, after both roots joined.

        A crash between the ledger rename and role CAS reserves the row for
        this exact switch only. Neither runtime can dispatch during the gap.
        """
        refs = watch_refs(self.record)
        old_refs = set(watch_refs(previous))
        added = tuple(ref for ref in refs if ref not in old_refs)
        transfers = tuple(ref for ref in refs if ref.kind == "watch_transfer")
        if len(transfers) > 1 or any(ref in old_refs for ref in transfers):
            raise RoleError(_UNAVAILABLE)
        target = self._destination()
        with ExitStack() as effects:
            prepared = []
            for ref in added:
                if ref.source_root != previous.current_root:
                    raise RoleError(_UNAVAILABLE)
                source, row = self._candidate(ref)
                if ref.kind == "watch_receipt":
                    self._receipt_row(ref, source, row, store)
                    proof = self._proof(ref, row, target, generation=self.record.generation, action="receipt")
                    prepared.append((ref, source, row, proof, None))
                else:
                    with strict_store(self.lease, self.root, fds[self.root]) as destination:
                        if ref.item_id in destination.delivery_fold.watch_results:
                            raise RoleError(_UNAVAILABLE)
                    if (ref.item_id in store.delivery_fold.watch_results or row.state != "pending"
                        or row.destination not in {None, self._stamp(target)}):
                        raise RoleError(_UNAVAILABLE)
                    incoming = self._proof(ref, row, target, generation=self.record.generation, action="transfer")
                    outgoing = self._proof(ref, row, source, generation=previous.generation, action="transfer")
                    prepared.append((ref, source, row, incoming, outgoing))
            roots = tuple(sorted({self.root, *(ref.source_root for ref in added)}))
            gate = effects.enter_context(reference_publication(self.lease.home, self.lease, referenced_ids=roots))
            if prepared:
                gate.gate.bump_generation()
            for ref, source, row, incoming, outgoing in prepared:
                effects.enter_context(incoming.effect())
                if outgoing is not None:
                    effects.enter_context(outgoing.effect())
                self._authorize(ref)
                source.pin_handoff(self.lease, row)
                if outgoing is not None:
                    with source.open(self.lease) as ledger:
                        ledger.transfer(row, self._stamp(target))
            yield

    def receipts(self) -> tuple[dict[str, str], ...]:
        """Project only a bounded neutral value; missing and denied are identical."""
        result = []
        for ref in watch_refs(self.record):
            if ref.kind != "watch_receipt":
                continue
            try:
                with open_roots(self.lease.home, self.project, (self.root,), (ref,), self.permit) as fds:
                    source, row = self._candidate(ref)
                    source.require_handoff_pin(self.lease, row)
                    target = self._destination()
                    proof = self._proof(ref, row, target, generation=self.record.generation, action="receipt")
                    with strict_store(self.lease, ref.source_root, fds[ref.source_root]) as store, proof.effect():
                        self._receipt_row(ref, source, row, store)
                        self._authorize(ref)
                        if self._destination() == target and self._candidate(ref) == (source, row):
                            result.append({"state": "dispatched"})
            except (OSError, ValueError, RateLimited, RecursionError, TypeError):
                continue
        return tuple(result)

    def incoming(self) -> IncomingWatch | None:
        return next((IncomingWatch(self, ref) for ref in watch_refs(self.record) if ref.kind == "watch_transfer"), None)


@dataclass(frozen=True, slots=True)
class IncomingWatch:
    handoff: RoleWatches
    ref: RoleRef

    def _match(self, row: Record) -> bool:
        return row.watch_id == self.ref.item_id and row.destination == self.handoff._stamp(self.handoff._destination())

    @contextmanager
    def open(self) -> Iterator[Ledger]:
        self.handoff._authorize(self.ref)
        with self.handoff._source(self.ref).open(self.handoff.lease) as ledger:
            yield ledger

    def row(self) -> Record:
        owner, row = self.handoff._candidate(self.ref)
        if not self._match(row):
            raise WatchAccessRefused(_UNAVAILABLE)
        owner.require_handoff_pin(self.handoff.lease, row)
        return row

    def proof(self, row: Record, result: dict | None) -> GitHubProof:
        if self.row() != row:
            raise WatchAccessRefused(_UNAVAILABLE)
        selector = external_selector(row.spec)
        with self.handoff.effects.open_reference(self.audience(), selector, expected=bound_grant(row)) as (_, proof):
            verify_selector(selector, proof, result)
        return proof

    def audience(self) -> ReferenceAudience:
        return ReferenceAudience(self.handoff.project, self.handoff.record.role_id, self.handoff.record.generation,
                                 self.handoff._destination(), self.ref, "dispatch")

    @contextmanager
    def collection_effect(self, proof: GitHubProof, evidence: GitHubProof) -> Iterator[None]:
        with proof.effect_with(evidence):
            self.handoff._authorize(self.ref)
            yield

    def prepare(self, row: Record) -> AbstractContextManager[None] | None:
        try:
            return self.proof(row, row.result).effect()
        except (OSError, ValueError, RateLimited):
            return None
