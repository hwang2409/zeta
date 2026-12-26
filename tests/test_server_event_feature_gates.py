"""Feature-gated events reach only connections that negotiated their features.

Every test runs a real ``zeta serve`` over a unix socket. The session owner gets
the event as a plain frame or, after it joins, on its replay stream; the joined
observers are replay subscribers. Each connection reads its frames up to a later
ungated marker event, so a missing gated event is a real absence, not a race.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.replay_transport import (
    ReplayClient,
    connect_replay,
    negotiate,
    replay_server,
)
from zeta.server.protocol import EventDescriptor

pytest_plugins = ("tests.support.socket_fixtures",)

DELIVERY_STATUS_FIELDS: dict[str, object] = {
    "id": "row-1", "role": "system", "delivery_id": "steer-1", "method": "steer",
    "status": "dropped", "reason": "restart", "content": [{"type": "text", "text": "steer dropped: restart"}],
}
# event -> (fields, features a plain owner needs, features a replay stream adds to session_replay_seq)
GATED: dict[EventDescriptor, tuple[dict[str, object], tuple[str, ...], tuple[str, ...]]] = {
    EventDescriptor.ASSISTANT_RESET: ({}, ("assistant_reset",), ("assistant_reset",)),
    # session_replay_seq implies session_history_fidelity, so a replay stream needs only delivery_id
    EventDescriptor.DELIVERY_STATUS: (
        DELIVERY_STATUS_FIELDS, ("session_history_fidelity", "delivery_id"), ("delivery_id",),
    ),
}
# without the gating feature, a plain owner still has every other feature the event needs
PLAIN_WITHOUT: dict[EventDescriptor, tuple[str, ...]] = {
    EventDescriptor.ASSISTANT_RESET: (),
    EventDescriptor.DELIVERY_STATUS: ("session_history_fidelity",),
}


async def _events_until_marker(client: ReplayClient) -> list[str]:
    names: list[str] = []
    while True:
        frame = await client.read()
        if "id" in frame:
            continue
        name = frame.get("params", {}).get("event")
        if name == "turn_aborted":
            return names
        names.append(name)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", list(GATED), ids=lambda event: event.value)
@pytest.mark.parametrize("owner_path", ["plain", "replay"])
@pytest.mark.parametrize("owner_has_feature", [True, False], ids=["owner-with", "owner-without"])
async def test_gated_event_reaches_only_negotiating_connections(
    tmp_path: Path, event: EventDescriptor, owner_path: str, owner_has_feature: bool,
) -> None:
    fields, plain_with, replay_with = GATED[event]
    server = replay_server(tmp_path, "unix", lambda _p, m, _h: (FakeBackend([]), m or "offline"))
    await server.start()
    owner = await connect_replay(server, "unix")
    observer_with = await connect_replay(server, "unix")
    observer_without = await connect_replay(server, "unix")
    try:
        if owner_path == "plain":
            owner_features = plain_with if owner_has_feature else PLAIN_WITHOUT[event]
            await negotiate(owner, replay=False, extra=owner_features)
        else:
            await negotiate(owner, extra=replay_with if owner_has_feature else ())
        created = await owner.request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        if owner_path == "replay":
            joined = await owner.request(3, "session_history_and_subscribe", {"session_id": session_id})
            assert "replay" in joined["result"], joined
        await negotiate(observer_with, observer=True, extra=replay_with)
        await negotiate(observer_without, observer=True)
        for client in (observer_with, observer_without):
            joined = await client.request(2, "session_history_and_subscribe", {"session_id": session_id})
            assert "replay" in joined["result"], joined

        control = server.controllers.attached().control
        await control._notify(event, session_id, **fields)
        await control._notify(EventDescriptor.TURN_ABORTED, session_id, data={"reason": "marker"})

        received = {
            "owner": event.value in await _events_until_marker(owner),
            "observer with feature": event.value in await _events_until_marker(observer_with),
            "observer without feature": event.value in await _events_until_marker(observer_without),
        }
        assert received == {
            "owner": owner_has_feature,
            "observer with feature": True,
            "observer without feature": False,
        }, f"{event.value} routing ({owner_path} owner)"
    finally:
        for client in (owner, observer_with, observer_without):
            await client.close()
        await server.close()
