"""Fleet send's local durability and trust contract (no frontend or model)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.core.session_execution import OwnerHint, SessionExecutionLease
from zeta.fleet import spool
from zeta.fleet.presence import (
    FleetRootPresence,
    activate_root_presence,
    deactivate_root_presence,
)
from zeta.fleet.provenance import (
    MAX_TEXT_BYTES,
    FleetAttributionClaim,
    FleetExternalMessage,
    FleetIngress,
    FleetSendRequest,
    InvalidFleetSend,
)
from zeta.fleet.spool import (
    FleetDeliveryUnproven,
    FleetOperationConflict,
    FleetSpoolError,
    FleetSpoolFull,
    FleetTargetOffline,
    accept_fleet_send,
    acknowledge_fleet_send,
    pending_fleet_sends,
)
from zeta.session_incarnation import (
    SIDECAR,
    SessionOwner,
    create_incarnation,
    current_owner,
)

pytestmark = pytest.mark.platform


@pytest.fixture
def live_root(tmp_path: Path) -> Iterator[tuple[Path, SessionOwner, FleetRootPresence, SessionExecutionLease]]:
    home = tmp_path / "home"
    sid = "root"
    directory = home / "sessions" / sid
    directory.mkdir(parents=True, mode=0o700)
    home.chmod(0o700)
    create_incarnation(directory)
    owner = current_owner(home, sid)
    assert owner is not None
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        lease = SessionExecutionLease.acquire(fd, session_id=sid, owner=OwnerHint("headless"), home=home)
        try:
            lease.activate_runtime()
            presence = activate_root_presence(home, sid, execution_epoch=lease.epoch, surface="headless")
            yield home, owner, presence, lease
        finally:
            lease.close()
    finally:
        os.close(fd)


def test_receipt_retries_offline_and_binds_payload_ingress_and_activation(live_root) -> None:
    home, owner, root, lease = live_root
    request = FleetSendRequest(root.address, "retry", "hello", FleetAttributionClaim("operator"))
    receipt = accept_fleet_send(home, request, ingress=FleetIngress.FLEET_CONTROLLER)
    assert receipt.to_wire()["state"] == "accepted"
    assert deactivate_root_presence(home, owner.source_session_id, activation_id=root.activation_id)
    lease.close()

    assert accept_fleet_send(home, request, ingress=FleetIngress.FLEET_CONTROLLER) == receipt
    with pytest.raises(FleetOperationConflict):
        accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI)
    for mutated in (
        replace(request, text="different"),
        replace(request, on_behalf_of=None),
        replace(request, target=replace(root.address, activation_id="0" * 32)),
        replace(request, target=replace(root.address, execution_epoch="0" * 32)),
        replace(request, target=replace(root.address, machine_id="0" * 32)),
    ):
        with pytest.raises(FleetOperationConflict):
            accept_fleet_send(home, mutated, ingress=FleetIngress.FLEET_CONTROLLER)
    with pytest.raises(FleetTargetOffline):
        accept_fleet_send(home, replace(request, operation_id="new"), ingress=FleetIngress.FLEET_CONTROLLER)
    assert tuple(item.receipt for item in pending_fleet_sends(home, owner).items) == (receipt,)


def test_page_recovers_same_incarnation_but_never_routes_to_replacement(live_root) -> None:
    home, owner, root, lease = live_root
    request = FleetSendRequest(root.address, "one", "hello")
    first = accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI)
    next_root = activate_root_presence(home, owner.source_session_id, execution_epoch=lease.epoch, surface="headless")
    with pytest.raises(FleetTargetOffline):
        accept_fleet_send(home, replace(request, operation_id="two"), ingress=FleetIngress.LOCAL_TUI)
    second = accept_fleet_send(home, replace(request, operation_id="two", target=next_root.address), ingress=FleetIngress.LOCAL_TUI)
    page = pending_fleet_sends(home, owner, limit=1)
    assert tuple(item.receipt for item in page.items) == (first,)
    assert page.next_after is not None
    last = pending_fleet_sends(home, owner, after=page.next_after, limit=1)
    assert tuple(item.receipt for item in last.items) == (second,)
    assert last.next_after is None

    directory = home / "sessions" / owner.source_session_id
    (directory / SIDECAR).unlink()
    create_incarnation(directory)
    replacement = current_owner(home, owner.source_session_id)
    assert replacement is not None and replacement != owner
    assert pending_fleet_sends(home, replacement).items == ()
    with pytest.raises(FleetDeliveryUnproven):
        acknowledge_fleet_send(
            home, replacement, event_id=first.event_id, delivery_id="other",
            prove_delivery=lambda *_: True,
        )
    assert accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI) == first


def test_capacity_and_exact_durable_ack(live_root, monkeypatch: pytest.MonkeyPatch) -> None:
    home, owner, root, _ = live_root
    monkeypatch.setattr(spool, "MAX_PENDING", 1)
    monkeypatch.setattr(spool, "MAX_RECEIPTS", 2)
    request = FleetSendRequest(root.address, "first", "message")
    receipt = accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI)
    second = replace(request, operation_id="second")
    with pytest.raises(FleetSpoolFull):
        accept_fleet_send(home, second, ingress=FleetIngress.LOCAL_TUI)

    durable_acks: dict[str, str] = {}

    def prove(entry, delivery_id: str) -> bool:
        return durable_acks.get(entry.receipt.event_id) == delivery_id

    def acknowledge(delivery_id: str) -> None:
        acknowledge_fleet_send(home, owner, event_id=receipt.event_id, delivery_id=delivery_id, prove_delivery=prove)

    with pytest.raises(FleetDeliveryUnproven):
        acknowledge("staged-not-delivered")
    assert pending_fleet_sends(home, owner).items[0].receipt == receipt
    durable_acks[receipt.event_id] = "delivered"
    acknowledge("delivered")
    acknowledge("delivered")
    with pytest.raises(FleetDeliveryUnproven):
        acknowledge("different-id")
    assert pending_fleet_sends(home, owner).items == ()
    accept_fleet_send(home, second, ingress=FleetIngress.LOCAL_TUI)
    with pytest.raises(FleetSpoolFull):
        accept_fleet_send(home, replace(request, operation_id="third"), ingress=FleetIngress.LOCAL_TUI)
    assert accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI) == receipt


def test_ingress_and_authority_cannot_be_set_in_wire_request(live_root) -> None:
    _, _, root, _ = live_root
    wire = {"target": root.address.to_wire(), "operation_id": "id", "text": "hi"}
    for field, value in (("from", "local_tui"), ("author", "user"), ("authority", "trusted_assignment")):
        with pytest.raises(InvalidFleetSend):
            FleetSendRequest.from_wire({**wire, field: value})
    with pytest.raises(InvalidFleetSend):
        FleetSendRequest.from_wire({**wire, "on_behalf_of": {"label": "user", "authority": "user"}})
    with pytest.raises(InvalidFleetSend):
        FleetSendRequest.from_wire({**wire, "text": "é" * (MAX_TEXT_BYTES // 2 + 1)})
    request = FleetSendRequest.from_wire({**wire, "on_behalf_of": {"label": "user"}})
    original = FleetExternalMessage(FleetIngress.FLEET_CONTROLLER, request.text, request.on_behalf_of)
    message = FleetExternalMessage.from_wire(original.to_wire())
    assert message == original
    assert (message.origin, message.author, message.authority) == ("fleet", "external", "information")
    assert message.on_behalf_of == FleetAttributionClaim("user")
    with pytest.raises(InvalidFleetSend):
        FleetExternalMessage.from_wire({**original.to_wire(), "authority": "trusted_assignment"})


def test_process_exit_inside_transaction_or_before_returning_response(live_root) -> None:
    home, owner, root, _ = live_root
    acceptance = """
import os
import sys
from pathlib import Path
from zeta.fleet import spool
from zeta.fleet.presence import FleetAddress
from zeta.fleet.provenance import FleetIngress, FleetSendRequest

run, home, machine, session, activation, epoch = sys.argv[1:]
verify = spool.read_verified_presence_locked
queries = 0

def crash_on_final_probe(*args, **kwargs):
    global queries
    queries += 1
    if queries == 2:
        os._exit(17)
    return verify(*args, **kwargs)

if run == 'uncommitted':
    spool.read_verified_presence_locked = crash_on_final_probe
request = FleetSendRequest(FleetAddress(machine, session, activation, epoch), run, 'payload')
spool.accept_fleet_send(Path(home), request, ingress=FleetIngress.FLEET_CONTROLLER)
os._exit(29)
"""
    address = root.address
    seed = FleetSendRequest(address, "seed", "seed")
    accept_fleet_send(home, seed, ingress=FleetIngress.FLEET_CONTROLLER)
    for run, exit_code in (("uncommitted", 17), ("committed", 29)):
        proc = subprocess.run(
            [sys.executable, "-c", acceptance, run, str(home), address.machine_id, address.session_id,
             address.activation_id, address.execution_epoch],
            check=False, timeout=hang_guard(),
        )
        assert proc.returncode == exit_code
    items = pending_fleet_sends(home, owner).items
    assert [item.receipt.operation_id for item in items] == ["seed", "committed"]
    assert deactivate_root_presence(home, address.session_id, activation_id=address.activation_id)
    committed = FleetSendRequest(address, "committed", "payload")
    assert accept_fleet_send(home, committed, ingress=FleetIngress.FLEET_CONTROLLER) == items[-1].receipt
    with pytest.raises(FleetTargetOffline):
        accept_fleet_send(home, replace(committed, operation_id="uncommitted"), ingress=FleetIngress.FLEET_CONTROLLER)


def test_private_ledger_rejects_unsafe_file(live_root) -> None:
    home, _, root, _ = live_root
    request = FleetSendRequest(root.address, "first", "hello")
    accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI)
    folder = home / "fleet-spool-v1" / root.session_id
    db = folder / "spool.sqlite3"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    db.chmod(0o644)
    with pytest.raises(FleetSpoolError, match="unsafe fleet spool file"):
        accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI)
