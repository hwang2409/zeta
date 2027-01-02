"""session_takeover_v1: ask the TUI or serve that holds a session to release it (ZETA-659 S2f).

Serve rows go through the public socket with the serve itself as the holder; TUI rows run a
composed TUI root with its real upgrade watch and ask it through the same release request.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.test_server_session_close_v1 import HELD, MULTI_FEATURES, OK, CloseRun
from tests.test_upgrade_hosts import (  # noqa: F401 - shared fixture
    _real_tui,
    _run_tui,
    fresh_host,
)
from zeta.core.session import SessionManager
from zeta.upgrade import _receipt, release, watch

pytestmark = pytest.mark.platform

FEATURES = (*MULTI_FEATURES, "session_takeover_v1")


def _request(home: Path, session_id: str) -> dict[str, object]:
    return json.loads((home / "run" / "upgrade" / release.RELEASES / f"{session_id}.json").read_text())


async def _poll(run: CloseRun, client, session_id: str, when: str, state: str) -> dict[str, object]:
    async with asyncio.timeout(hang_guard(10)):
        while True:
            reply = await run.call(client, "session_takeover", {"session_id": session_id, "when": when})
            assert "result" in reply, reply
            if reply["result"]["state"] == state:
                return reply["result"]
            await asyncio.sleep(0)


# --- serve holder rows -------------------------------------------------------


async def row_serve_attached_declines(run: CloseRun) -> None:
    await run.serve()
    holder = await run.open(features=FEATURES)
    sid = await run.new(holder)
    app = await run.open(features=FEATURES)
    reply = await run.call(app, "session_takeover", {"session_id": sid, "when": "now"})
    assert reply["result"] == {
        "state": "declined", "holder": {"surface": "serve", "pid": os.getpid()}, "reason": "attached",
    }, reply
    assert not (run.tmp_path / "run" / "upgrade" / release.RELEASES / f"{sid}.json").exists(), "declined is forgotten"
    assert run.server.controllers.resident(sid) is not None, "a live client's session is never closed"


async def row_busy_parked_waits_then_releases_at_turn_end(run: CloseRun) -> None:
    server = await run.serve([HELD, OK, OK])
    holder = await run.open(features=FEATURES)
    busy = await run.new(holder)
    await run.call(holder, "send", {"text": "hold"})
    assert run.backend is not None
    await await_or_fail(run.backend.held[0].wait(), what="turn held")
    await run.new(holder)  # parks the busy session
    app = await run.open(features=FEATURES)
    work = {"turn": True, "approvals": 0, "children": 0, "tasks": 0}
    serve = {"surface": "serve", "pid": os.getpid()}

    now = await run.call(app, "session_takeover", {"session_id": busy, "when": "now"})
    assert now["result"] == {"state": "declined", "holder": serve, "work": work, "reason": "busy"}, now
    first = await _poll(run, app, busy, "idle", "waiting")
    assert first == {"state": "waiting", "holder": serve, "work": work}, first
    nonce = _request(run.tmp_path, busy)["nonce"]
    again = await run.call(app, "session_takeover", {"session_id": busy, "when": "idle"})
    assert again["result"] == first and _request(run.tmp_path, busy)["nonce"] == nonce, "a repeat call polls"
    assert server.controllers.resident(busy) is not None, "a busy holder is never interrupted"

    run.backend.open_all()
    released = await _poll(run, app, busy, "idle", "released")
    assert released["state"] == "released", released
    resumed = await run.call(app, "resume", {"session_id": busy})
    assert resumed["result"]["session"]["session_id"] == busy, resumed


async def row_not_found_invalid_and_unreachable(run: CloseRun) -> None:
    await run.serve()
    app = await run.open(features=FEATURES)
    missing = await run.call(app, "session_takeover", {"session_id": "0" * 32, "when": "now"})
    assert missing["error"]["code"] == -32602 and missing["error"]["data"]["code"] == "session_not_found", missing
    bad = await run.call(app, "session_takeover", {"session_id": "0" * 32, "when": "later"})
    assert bad["error"]["code"] == -32602, bad

    # A headless holder publishes no presence: it cannot be asked.
    headless = SessionManager(run.tmp_path, owner_surface="headless")
    opened = await asyncio.to_thread(headless.create, provider="codex", model="offline", cwd=run.tmp_path)
    try:
        sid = opened.metadata.session_id
        reply = await run.call(app, "session_takeover", {"session_id": sid, "when": "idle"})
        assert reply["error"]["code"] == -32004, reply
        assert reply["error"]["data"] == {
            "code": "holder_unreachable", "holder": {"surface": "headless", "pid": os.getpid()},
        }, reply
    finally:
        await asyncio.to_thread(opened.store.close)
    free = await run.call(app, "session_takeover", {"session_id": sid, "when": "now"})
    assert free["result"] == {"state": "released", "holder": None}, free


SERVE_ROWS = [
    row_serve_attached_declines,
    row_busy_parked_waits_then_releases_at_turn_end,
    row_not_found_invalid_and_unreachable,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("row", SERVE_ROWS, ids=[r.__name__ for r in SERVE_ROWS])
async def test_session_takeover_serve_table(
    row: Callable[[CloseRun], Awaitable[None]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # test-contract: seam poll the request records at once instead of each second.
    monkeypatch.setattr(watch, "POLL_SECONDS", 0.01)
    run = CloseRun(tmp_path, monkeypatch)
    try:
        await row(run)
    finally:
        if run.backend is not None:
            run.backend.open_all()
        for client in run.clients:
            await client.close()
        if run.server is not None:
            await await_or_fail(run.server.close(), what="server close")


# --- TUI holder rows ---------------------------------------------------------


def _tui_take_over(home: Path, session_id: str):
    def take(when: str) -> Awaitable[release.Outcome]:
        # a generous bound: each call here returns as soon as the holder answers or the lease is free
        return release.take_over(home, session_id, when, lambda: release.lease_owner(home / "sessions", session_id),
                                 by="serve", window=hang_guard(10))
    return take


async def _presence(home: Path) -> None:
    hosts = home / "run" / "upgrade" / "hosts"
    async with asyncio.timeout(hang_guard(10)):
        while not hosts.is_dir() or not list(hosts.glob("*.json")):
            await asyncio.sleep(0)


def test_idle_tui_releases_exits_and_prints_where_the_session_went(tmp_path, monkeypatch, fresh_host):  # noqa: F811
    from zeta.cli import main
    from zeta.tui.runtime.upgrade_host import start_watch

    # test-contract: seam poll the request records at once instead of each second.
    monkeypatch.setattr(watch, "POLL_SECONDS", 0.01)
    app, home, _ = _real_tui(tmp_path, monkeypatch)
    sid = app.loop.store.session_id
    printed: list[str] = []
    # test-contract: seam capture the terminal line the exit prints.
    monkeypatch.setattr(main, "_tui_print", printed.append)
    exits: list[bool] = []
    seen_released: list[release.Answer] = []
    read_reply = release._reply

    def counted_reply(*args):
        reply = read_reply(*args)
        if reply is not None and reply.state == "released":
            seen_released.append(reply)
        return reply

    # test-contract: seam count the requester's polls that read the holder's released answer.
    monkeypatch.setattr(release, "_reply", counted_reply)

    async def body(_controller):
        # test-contract: seam the ordinary exit; this app has no running prompt, so the test closes it.
        app.request_exit = lambda: exits.append(True)
        watcher = start_watch(app, home)
        try:
            await _presence(home)
            take = _tui_take_over(home, sid)

            asked = asyncio.create_task(take("now"))
            async with asyncio.timeout(hang_guard(10)):
                while len(seen_released) < 3 and not asked.done():  # requester polls while the close is held
                    await asyncio.sleep(0)
            assert exits == [True]
            assert not asked.done(), "released is answered only once the lease is free"
            await await_or_fail(app.close(), what="TUI close")
            outcome = await await_or_fail(asked, what="take over an idle TUI")
            assert outcome == release.Outcome("released", ("tui", os.getpid())), outcome
            assert exits == [True] and app.moved_to == "the browser"
            main._print_exit_hint(app)
            assert printed == [f"moved to the browser; `zeta --resume {sid}` takes it back"]
        finally:
            watcher.cancel()
            await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="watch cancel")

    _run_tui(app, body)


def test_busy_tui_waits_and_releases_at_turn_end_without_the_requester(tmp_path, monkeypatch, fresh_host):  # noqa: F811
    from zeta.tui.runtime.upgrade_host import start_watch

    # test-contract: seam poll the request records at once instead of each second.
    monkeypatch.setattr(watch, "POLL_SECONDS", 0.01)
    app, home, _ = _real_tui(tmp_path, monkeypatch)
    sid = app.loop.store.session_id
    busy = [True]
    # test-contract: seam a running turn, as the TUI's submission owner reports it.
    monkeypatch.setattr(type(app), "active", property(lambda _self: busy[0]))
    exits: list[bool] = []

    async def body(_controller):
        # test-contract: seam the ordinary exit; this app has no running prompt.
        app.request_exit = lambda: exits.append(True)
        watcher = start_watch(app, home)
        try:
            await _presence(home)
            take = _tui_take_over(home, sid)
            work = {"turn": True, "approvals": 0, "children": 0, "tasks": 0}
            tui = ("tui", os.getpid())

            assert await take("now") == release.Outcome("declined", tui, work, "busy")
            waiting = release.Outcome("waiting", tui, work)
            assert await take("idle") == waiting
            nonce = _request(home, sid)["nonce"]
            assert await take("idle") == waiting and _request(home, sid)["nonce"] == nonce, "a repeat call polls"
            assert not exits, "a busy TUI is never interrupted"

            # The requester goes away (an app host restart): the request stays in the home and the
            # holder lets go at its turn end on its own.
            busy[0] = False
            async with asyncio.timeout(hang_guard(10)):
                while not exits:
                    await asyncio.sleep(0)
            assert app.moved_to == "the browser"
            await await_or_fail(app.close(), what="TUI close")
            # A new requester (the restarted host) finds the lease free.
            assert await take("idle") == release.Outcome("released", None)
            assert not (home / "run" / "upgrade" / release.RELEASES / f"{sid}.json").exists()
        finally:
            watcher.cancel()
            await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="watch cancel")

    _run_tui(app, body)


def test_leftover_release_request_does_not_kick_a_new_holder(tmp_path, monkeypatch, fresh_host):  # noqa: F811
    from zeta.tui.runtime.upgrade_host import start_watch

    # test-contract: seam poll the request records at once instead of each second.
    monkeypatch.setattr(watch, "POLL_SECONDS", 0.01)
    app, home, _ = _real_tui(tmp_path, monkeypatch)
    sid = app.loop.store.session_id
    exits: list[bool] = []
    # A `when: idle` request an earlier holder of this session was asked; its requester went away.
    with release._releases(home, create=True) as directory:
        _receipt.replace(directory, f"{sid}.json", {
            "session_id": sid, "when": "idle", "by": "serve", "nonce": "0123456789abcdef",
            "until": time.time() + release.EXPIRY_SECONDS, "pid": os.getpid(),
            "holder": {"pid": os.getpid() + 1, "birth": "an earlier holder"},
        })
    polls = [0]
    read_pending = release.pending

    def counted_pending(*args):
        polls[0] += 1
        return read_pending(*args)

    # test-contract: seam count the holder's polls of the release requests.
    monkeypatch.setattr(release, "pending", counted_pending)

    async def body(_controller):
        # test-contract: seam the ordinary exit; this app has no running prompt, so the test closes it.
        app.request_exit = lambda: exits.append(True)
        watcher = start_watch(app, home)
        try:
            await _presence(home)
            async with asyncio.timeout(hang_guard(10)):
                while polls[0] < 3:  # several holder polls over the leftover request
                    await asyncio.sleep(0)
            assert not exits, f"a new holder followed a request for another process: moved_to={app.moved_to}"
            # A live requester still reaches this holder: it asks again, addressed to this process.
            closer = asyncio.create_task(_close_on_exit(app, exits))
            outcome = await await_or_fail(_tui_take_over(home, sid)("now"), what="take over the new holder")
            await await_or_fail(closer, what="TUI close")
            assert outcome == release.Outcome("released", ("tui", os.getpid())), outcome
        finally:
            watcher.cancel()
            await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="watch cancel")

    _run_tui(app, body)


async def _close_on_exit(app, exits: list[bool]) -> None:
    async with asyncio.timeout(hang_guard(10)):
        while not exits:
            await asyncio.sleep(0)
    await await_or_fail(app.close(), what="TUI close")
