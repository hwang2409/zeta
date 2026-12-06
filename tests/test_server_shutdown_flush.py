"""Serve shutdown flushes stalled peers concurrently: one deadline per flush phase."""

import asyncio
import time

import pytest

from tests.support.owned import await_or_fail
from tests.test_server_shared_session_interaction import JOIN, shared
from zeta.server.connections import CONNECTION_FLUSH_DEADLINE_SECONDS
from zeta.server.protocol import EventDescriptor

pytest_plugins = ("tests.support.socket_fixtures",)

STALLED = 3
OBSERVERS = 2
# joined peers stall the replay-end phase, plain observers the final pass
STALLED_PHASES = 2


class _ObservedDrain(asyncio.Event):
    """Count the flush waits that ran out their deadline on one output."""

    def __init__(self, started: asyncio.Event) -> None:
        super().__init__()
        self.started = started
        self.expired = 0

    async def wait(self) -> bool:
        self.started.set()
        try:
            # test-contract: seam the production flush owns this wait's deadline.
            return await super().wait()
        except asyncio.CancelledError:
            self.expired += 1
            raise


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_shutdown", [False, True])
async def test_shutdown_waits_one_deadline_for_stalled_peers(tmp_path, monkeypatch, cancel_shutdown):
    async with shared(tmp_path) as (server, _, _, fast, fast_peer, sid, connect):
        registry = server.connections
        stalled_peers = []
        for _ in range(STALLED):
            client, peer, _ = await connect(extra=("multi_controller", "shared_session_interaction"))
            assert "result" in await client.request(2, JOIN, {"session_id": sid})
            stalled_peers.append(peer)
        for _ in range(OBSERVERS):
            # plain observers are flushed only by shutdown's final pass
            _, peer, _ = await connect(observer=True)
            stalled_peers.append(peer)
        assert "result" in await fast.request(2, JOIN, {"session_id": sid})
        never, fast_gate, flushing = asyncio.Event(), asyncio.Event(), asyncio.Event()
        blocked = [asyncio.Event() for _ in stalled_peers]

        def stall(entered):
            async def write(frame):
                entered.set()
                await asyncio.wait_for(never.wait(), 30)
            return write

        fast_write = fast_peer._write_physical

        async def delayed_write(frame):
            await asyncio.wait_for(fast_gate.wait(), 30)
            return await fast_write(frame)

        drains = []
        for peer, entered in zip(stalled_peers, blocked, strict=True):
            # test-contract: seam stalls the real transport of each stalled peer.
            monkeypatch.setattr(peer, "_write_physical", stall(entered))
            output = registry.output_state(peer)
            output.drained = _ObservedDrain(flushing)
            drains.append(output.drained)
        # test-contract: seam holds the fast peer's final frame until shutdown flushes.
        monkeypatch.setattr(fast_peer, "_write_physical", delayed_write)
        for index, peer in enumerate((*stalled_peers, fast_peer)):
            admission = registry.publish_connection(
                peer, EventDescriptor.ASSISTANT_DELTA, sid, delta=f"final-{index}"
            )
            assert admission.kind == "admitted"
        for entered in blocked:
            await await_or_fail(entered.wait(), what="stalled peer holds its writer")
        writers = [registry.output_state(peer).writer_task for peer in (*stalled_peers, fast_peer)]

        started = time.monotonic()
        closing = asyncio.create_task(server.close())
        await await_or_fail(flushing.wait(), what="shutdown starts flushing")
        fast_gate.set()
        if cancel_shutdown:
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(closing, what="cancelled shutdown settles")
        else:
            await await_or_fail(closing, what="shutdown settles")
        elapsed = time.monotonic() - started

        # test-contract: latency shutdown waits one deadline per flush phase, not one per stalled peer.
        assert elapsed < (STALLED_PHASES + 1) * CONNECTION_FLUSH_DEADLINE_SECONDS, (
            f"shutdown took {elapsed:.2f}s for {len(stalled_peers)} stalled peers"
        )
        assert [drain.expired for drain in drains] == [1] * len(stalled_peers), "a stalled peer was waited on twice"
        assert all(writer.done() for writer in writers), "an output writer outlived shutdown"
        assert server.connections is None
        while await fast._read_or_eof(what="fast peer reads to close") is not None:
            pass
        final = f"final-{len(stalled_peers)}"
        assert final in str(fast.wire_received), "the fast peer lost its final frame"
