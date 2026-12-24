"""Shared text projection of proved mesh control custody for TUI and serve."""

from __future__ import annotations

from .._unix_permissions import Absent, private_dir
from ..authority import AuthorityPolicy, store, wire
from ..storage_format import StorageFormatError, verify
from .custody import FILE, MAX_BYTES, ControlOwner, enabled


def render_control(home, session_id, *, parent_view=False):
    label = "parent mesh control" if parent_view else "mesh control"
    try:
        epoch = verify(home).writer_epoch
        if not enabled(epoch):
            return f"{label}: not enabled"
        directory = private_dir(home, create=False)
        if isinstance(directory, Absent):
            return f"{label}: unavailable"
        with directory:
            transaction = store.Transaction(directory.fd, epoch)
            state = transaction.read()
            owner = ControlOwner(transaction)
            try:
                with owner.locked() as (_, rows):
                    relevant = [r for r in rows.values() if r["target"]["session_id"] == session_id]
                    if not relevant:
                        return f"{label}: none"
                    if state is None or state.relay_join_errors:
                        return f"{label}: state_unavailable"
                    for entry in relevant:
                        row = state.index.relay.get(entry["join"]["carrier_id"])
                        if (row is None or row["state"] != "accepted" or row["effect"]["kind"] != "control"
                                or not owner._matches(entry, row)):
                            return f"{label}: state_unavailable"
                    latest = sorted(relevant, key=lambda r: (r["accepted_at"], r["join"]["carrier_id"]), reverse=True)[:8]
            except FileNotFoundError:
                inconsistent = transaction.read_json(FILE, MAX_BYTES) is not None or (
                    state is not None and any(r.get("effect", {}).get("kind") == "control"
                                              for r in state["replay"] if r["state"] == "accepted")
                )
                return f"{label}: state_unavailable" if inconsistent else f"{label}: none"
            now = AuthorityPolicy(home)._now()
            lines = [label + ":"]
            for entry in latest:
                status = entry["state"]
                if (entry["custody"] == "dispatch_pending"
                        and now >= wire.timestamp(entry["dispatch"]["expires_at"])):
                    status = "state_unavailable"
                elif status == "delivery_pending":
                    status = "accepted, delivery pending"
                lines.append(f"  {entry['action']}: {status}")
            return "\n".join(lines)
    except (OSError, StorageFormatError, ValueError, OverflowError):
        return f"{label}: state_unavailable"
