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
            owner = ControlOwner(transaction)
            try:
                with owner.locked() as (_, rows):
                    # Admission holds this same lock across both publications. Read
                    # authority after taking it, without entering its writer fence.
                    state = transaction.read()
                    accepted = {} if state is None else {
                        row["receipt_id"]: row for row in state["replay"]
                        if row["state"] == "accepted" and row["effect"]["kind"] == "control"
                    }
                    if (state is not None and state.relay_join_errors) or rows.keys() != accepted.keys():
                        return f"{label}: state_unavailable"
                    if any(not owner._matches(entry, accepted[rid]) for rid, entry in rows.items()):
                        return f"{label}: state_unavailable"
                    relevant = [r for r in rows.values() if r["target"]["session_id"] == session_id]
                    if not relevant:
                        return f"{label}: none"
                    latest = sorted(relevant, key=lambda r: (r["accepted_at"], r["join"]["carrier_id"]), reverse=True)[:8]
            except FileNotFoundError:
                state = transaction.read()
                has_claim = state is not None and any(
                    row["state"] == "accepted" and row["effect"]["kind"] == "control"
                    for row in state["replay"]
                )
                inconsistent = has_claim or transaction.read_json(FILE, MAX_BYTES) is not None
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
