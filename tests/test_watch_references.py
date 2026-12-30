"""Root deletion meets the same references published before watch admission."""

from pathlib import Path

import pytest

from zeta.core.session import SessionManager
from zeta.core.session_files import SessionInUseError
from zeta.core.store import ConversationStore
from zeta.session_incarnation import current_owner
from zeta.storage_format import open_writer
from zeta.watch.collector import WatchCollector
from zeta.watch.ledger import new_operation_id
from zeta.watch.references import WatchOwner


def test_child_watch_protects_root_on_disk_until_terminal_dispatch_settlement(tmp_path: Path):
    home = tmp_path / "home"
    manager = SessionManager(home)
    parent = manager.create(provider="codex", model="offline", cwd=tmp_path)
    sid, path = parent.metadata.session_id, parent.store.session_dir
    parent.store.close()
    root = current_owner(home, sid)
    assert root is not None
    handle = f"{sid}:1"
    child_path = path / "agents"
    with ConversationStore(child_path, session_id="1") as child:
        child.start_agent_lifecycle(
            model="offline", handle=handle, started_at="2026-01-01T00:00:00+00:00",
            depth=1, agent_type="worker", description="work",
        )
    owner = WatchOwner(root)
    with open_writer(home) as lease:
        op = new_operation_id()
        [pending] = owner.register(lease, op, ({"selector": "child", "handle": handle},), {"principal": "owner"})
        assert owner.child_result(lease, handle) is None
        with pytest.raises(SessionInUseError, match="referenced by an active watch"):
            manager.delete(sid)
        with ConversationStore(child_path, session_id="1", _must_exist=True) as child:
            child.finish_agent_lifecycle("completed", final_result="done")
        result = owner.child_result(lease, handle)
        assert result is not None and result["state"] == "completed"
        hints = []
        collector = WatchCollector(lease, hints.append)
        try:
            collector.step()
            collector.step()
        finally:
            collector.close()
        assert hints == [owner]
        with pytest.raises(SessionInUseError, match="referenced by an active watch"):
            manager.delete(sid)
        with owner.open(lease) as ledger:
            [settled] = ledger.records(lambda row: True)
            assert ledger.compact(settled, lambda result_id: result_id == pending.watch_id)
        assert manager.delete(sid) is None
        assert not path.exists()
