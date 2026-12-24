"""Shared text projection of proved mesh control custody for TUI and serve."""

from __future__ import annotations

from .._unix_permissions import Absent, private_dir
from ..authority import AuthorityPolicy, store, wire
from ..storage_format import StorageFormatError, _read_manifest, writer_epoch
from .custody import FILE, MAX_BYTES, ControlOwner, enabled


def render_control(home, session_id, *, parent_view=False):
    label = "parent mesh control" if parent_view else "mesh control"
    try:
        directory = private_dir(home, create=False)
        if isinstance(directory, Absent):
            return f"{label}: unavailable"
        with directory:
            epoch = _read_manifest(home, directory.fd)
            if epoch > writer_epoch():
                return f"{label}: state_unavailable"
            if not enabled(epoch):
                return f"{label}: not enabled"
            transaction = store.Transaction(directory.fd, epoch)
            owner = ControlOwner(transaction)
            try:
                with owner.locked() as (_, rows):
                    # Admission holds this same lock across both publications. Read
                    # authority after taking it, without entering its writer fence.
                    state = transaction.read()
                    owner.require_exact_rows(state, rows)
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
