"""One authenticated snapshot for reads and actions on launcher inbox work."""

from contextlib import ExitStack, contextmanager

from ..authority import store, wire
from ..core.session_files import SessionError
from ..project_inbox_provenance import is_launcher_publication
from ..storage_format import StorageFeature, feature_enabled
from . import storage
from .custody import ControlOwner
from .reservation import SpawnReservation, _checked
from .state import Publication


class Publications:
    def __init__(self):
        self.candidates = {}
        self.prove = None

    def reserved(self, record):
        return is_launcher_publication(record) or record['id'] in self.candidates

    def receipt(self, inbox, dirs, record):
        candidates = self.candidates.get(record['id'], ())
        if self.prove is None or len(candidates) != 1:
            return None
        try:
            return self.prove(inbox, dirs, *candidates[0])
        except (OSError, ValueError, SessionError):
            return None

    def allows(self, inbox, dirs, record):
        return not self.reserved(record) or self.receipt(inbox, dirs, record) is not None


@contextmanager
def publications(inbox, project):
    snapshot = Publications()
    if not feature_enabled(inbox.observed_epoch, StorageFeature.ORCHESTRATOR_LAUNCHER):
        yield snapshot
        return
    home = inbox.registry.root.parent
    with ExitStack() as stack:
        try:
            lease = getattr(inbox.registry, '_storage_lease', None)
            pinned = None if lease is None else lease.directory_fd
            current = stack.enter_context(storage._existing_home(home, write=False, expected_home_fd=pinned))
            wire.require(current.epoch == inbox.observed_epoch, 'state_unavailable')
            transaction = stack.enter_context(store.locked(home, current.epoch, pinned_fd=current.fd))
            _, active, retired = stack.enter_context(storage.locked(home, None, expected_home_fd=transaction.fd))
            device = active['device_id']
            for op, row in active['records'].items():
                life = _checked(row, op)
                if row['project_id'] != project or row['initial_work'] is None:
                    continue
                mid = row['initial_work']['id']
                snapshot.candidates.setdefault(mid, []).append((op, row, life.publication))
            for row in retired['entries'].values():
                wire.require(type(row) is dict, 'invalid_store')
                op = row.get('launcher_operation_digest')
                if op in active['records']:
                    active_row = active['records'][op]
                    if active_row['project_id'] == project and active_row['initial_work'] is not None:
                        snapshot.candidates[active_row['initial_work']['id']].append(None)
            owner = ControlOwner(transaction)
            _, controls = stack.enter_context(owner.locked())
            state = transaction.read()
            owner.require_exact_rows(state, controls)

            def prove(inbox, dirs, op, row, stage):
                wire.require(stage == Publication.COMMITTED, 'effect_conflict')
                return SpawnReservation(home, device, op).join_publication(state, owner, controls, row, inbox, dirs)[2]

            snapshot.prove = prove
        except (OSError, ValueError, SessionError):
            stack.close()
        yield snapshot
