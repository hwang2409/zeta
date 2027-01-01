"""Operator retirement of inbox rows that can never be delivered (ZETA-627)."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path

import pytest

import zeta.project_inbox as project_inbox_module
from zeta.cli.inbox import run as run_inbox_cli
from zeta.cli.main import build_parser
from zeta.project_inbox import InboxConflictError, InboxError, ProjectInbox
from zeta.project_inbox_replies import poll_snapshot
from zeta.project_inbox_sent import SentMessageTracker
from zeta.project_registry import ProjectRegistry
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature

SENDER = "a" * 32
GONE = "d" * 32
PARKED = "e" * 32


def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".zeta"
    monkeypatch.setenv("ZETA_HOME", str(home))
    registry = ProjectRegistry(home / "projects")
    alpha = registry.create_project("alpha", "alpha work")
    beta = registry.create_project("beta", "beta work")
    (home / "sessions" / PARKED).mkdir(parents=True)
    return home, registry, alpha.project_id, beta.project_id


def _zeta(*argv: str) -> tuple[object, str, str]:
    """Run ``zeta inbox ...`` through the real parser and command."""
    out, err = io.StringIO(), io.StringIO()
    try:
        args = build_parser().parse_args(["inbox", *argv])
    except SystemExit as exc:
        return exc.code, "", ""
    code = run_inbox_cli(args, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _preview(project: str) -> dict[str, dict]:
    code, out, _err = _zeta("maintain", "preview", "--project", project)
    return {row["id"]: row for row in json.loads(out)["rows"]} if code == 0 else {}


def _send(inbox: ProjectInbox, alpha: str, beta: str, **fields) -> str:
    return inbox.send_user(
        from_project=alpha, from_session=SENDER, to_project=beta,
        **{"kind": "question", "title": "t", "body": "b", **fields},
    )


async def _served_done_rows(tmp_path: Path, home: Path, project_id: str) -> list[dict]:
    """The `state_inbox` done row read through serve as a controller, then as an observer."""
    from tests.support.owned import await_or_fail
    from tests.support.sockets import short_socket_path
    from tests.test_state_catalog import _connect
    from zeta.server import ZetaServer

    server = ZetaServer(home=tmp_path / "serve", socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=tmp_path / "websocket.json", provider="codex")
    await await_or_fail(server.start(), what="serve start")
    server.home = home
    rows = []
    try:
        for observer in (False, True):
            async with _connect(server, observer=observer) as client:
                read = client.request("read", "state_inbox", {"project_id": project_id, "status": "done"})
                (row,) = (await await_or_fail(read, what="state_inbox"))["result"]["items"]
                rows.append(row)
    finally:
        await await_or_fail(server.close(), what="serve close")
    return rows


def test_operator_retires_a_message_addressed_to_a_gone_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, registry, alpha, beta = _home(tmp_path, monkeypatch)
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    stranded = _send(inbox, alpha, beta, to_session=GONE, title="for a gone root")

    row = _preview("beta").get(stranded, {})
    code, out, err = _zeta(
        "maintain", "apply", "--project", "beta", "--action", "retire-exact",
        "--retired-session", GONE, "--reason", "root session was removed",
        f"{stranded}={row.get('token')}",
    )

    listed = inbox.snapshot(beta)
    assert [item["id"] for item in listed["new"]] == [], (
        "a message to a gone session must not stay new forever"
    )
    assert code == 0, err
    assert json.loads(out)["results"] == [
        {"id": stranded, "result": "applied", "detail": "undeliverable"}
    ]
    (retired,) = listed["done"]
    assert retired["disposition"] == "undeliverable"
    assert retired["retire_reason"] == "root session was removed"
    assert "claimer_session" not in retired
    # serve state rows (the web inbox) carry the retirement too; the free-text reason is controller-only
    controller_row, observer_row = asyncio.run(_served_done_rows(tmp_path, home, beta))
    assert (controller_row["disposition"], controller_row["retire_reason"]) == (
        "undeliverable", "root session was removed",
    )
    assert observer_row["disposition"] == "undeliverable"
    assert "retire_reason" not in observer_row, "an observer must not read the operator's retire reason"
    # The bare listing shows the same terminal state.
    code, out, _err = _zeta("--project", "beta")
    assert code == 0
    assert json.loads(out)["done"][0]["disposition"] == "undeliverable"


def test_preview_allows_only_rows_that_can_never_be_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, registry, alpha, beta = _home(tmp_path, monkeypatch)
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    gone = _send(inbox, alpha, beta, to_session=GONE)
    parked = _send(inbox, alpha, beta, to_session=PARKED)
    work = _send(inbox, alpha, beta)
    user_info = _send(inbox, alpha, beta, kind="info")
    agent_info = inbox.send_agent(
        from_project=alpha, from_session=SENDER, to_project=beta,
        kind="info", title="fyi", body="b",
    )
    before = sorted(os.listdir(home / "projects" / beta / "inbox" / "new"))

    rows = _preview("beta")

    assert {message_id: rows[message_id]["action"] for message_id in rows} == {
        gone: "retire-exact", parked: None, work: None, user_info: None, agent_info: "discard-info",
    }
    assert rows[gone]["recipient"] == "absent"
    assert rows[parked]["recipient"] == "present"
    assert "parked" in rows[parked]["refusal"]
    assert all("body" not in row for row in rows.values())
    assert sorted(os.listdir(home / "projects" / beta / "inbox" / "new")) == before

    # A refused row cannot be retired, even with a token for another action.
    results = json.loads(_zeta(
        "maintain", "apply", "--project", "beta", "--action", "retire-exact",
        "--retired-session", PARKED, "--reason", "r", f"{parked}={rows[gone]['token']}",
    )[1])["results"]
    assert results[0]["result"] == "refused"
    # A token from another row's preview is a conflict, not a retirement.
    results = json.loads(_zeta(
        "maintain", "apply", "--project", "beta", "--action", "discard-info",
        "--reason", "r", f"{agent_info}={rows[gone]['token']}",
    )[1])["results"]
    assert results[0]["result"] == "conflict"
    # The declared gone session must be the row's own target.
    results = json.loads(_zeta(
        "maintain", "apply", "--project", "beta", "--action", "retire-exact",
        "--retired-session", "f" * 32, "--reason", "r", f"{gone}={rows[gone]['token']}",
    )[1])["results"]
    assert results[0]["result"] == "refused"
    assert {item["id"] for item in inbox.snapshot(beta)["new"]} == {
        gone, parked, work, user_info, agent_info,
    }

    results = json.loads(_zeta(
        "maintain", "apply", "--project", "beta", "--action", "discard-info",
        "--reason", "stale notice", f"{agent_info}={rows[agent_info]['token']}",
    )[1])["results"]
    assert results == [{"id": agent_info, "result": "applied", "detail": "discarded"}]
    again = json.loads(_zeta(
        "maintain", "apply", "--project", "beta", "--action", "discard-info",
        "--reason", "stale notice", f"{agent_info}={rows[agent_info]['token']}",
    )[1])["results"]
    assert again == [{"id": agent_info, "result": "already_applied", "detail": "discarded"}]


def test_retired_id_is_fenced_against_replay_and_wakes_nobody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, registry, alpha, beta = _home(tmp_path, monkeypatch)
    tracker = SentMessageTracker(
        home / "sessions", SENDER, observed_epoch=registry.observed_storage_epoch
    )
    inbox = ProjectInbox(registry, sessions_root=home / "sessions", sent_tracker=tracker)
    fields = {"to_session": GONE, "message_id": "c" * 32, "title": "stable"}
    stranded = _send(inbox, alpha, beta, **fields)
    token = _preview("beta")[stranded]["token"]
    assert _zeta(
        "maintain", "apply", "--project", "beta", "--action", "retire-exact",
        "--retired-session", GONE, "--reason", "gone", f"{stranded}={token}",
    )[0] == 0

    with pytest.raises(project_inbox_module.InboxDeliveryRetiredError) as raised:
        _send(inbox, alpha, beta, **fields)
    assert raised.value.disposition == "undeliverable"
    assert "not delivered" in str(raised.value)
    with pytest.raises(InboxConflictError):
        _send(inbox, alpha, beta, **{**fields, "body": "changed"})

    assert inbox.snapshot(beta)["new"] == []
    assert poll_snapshot(inbox, beta).messages == ()
    assert inbox.claim(beta, stranded, GONE) is None
    # The sender sees the typed outcome, settled, not "completed".
    (sent,) = inbox.sent(alpha, session_id=SENDER)["messages"]
    assert sent["status"] == "undeliverable"
    assert not tracker.has_pending


def test_pending_intent_recovery_settles_a_retired_row_without_redelivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, registry, alpha, beta = _home(tmp_path, monkeypatch)
    tracker = SentMessageTracker(
        home / "sessions", SENDER, observed_epoch=registry.observed_storage_epoch
    )
    inbox = ProjectInbox(registry, sessions_root=home / "sessions", sent_tracker=tracker)
    message_id = "c" * 32

    def crash(*_args, **_kwargs):
        raise OSError("crash after the recipient publish")

    with monkeypatch.context() as patch:
        # test-contract: durability leave a pending intent whose row is already published.
        patch.setattr(SentMessageTracker, "record", crash)
        with pytest.raises(OSError):
            _send(inbox, alpha, beta, to_session=GONE, message_id=message_id)
    assert [envelope["id"] for envelope in tracker.pending_intents()] == [message_id]
    token = _preview("beta")[message_id]["token"]
    assert _zeta(
        "maintain", "apply", "--project", "beta", "--action", "retire-exact",
        "--retired-session", GONE, "--reason", "gone", f"{message_id}={token}",
    )[0] == 0
    recorded: list[str] = []
    real_record = SentMessageTracker.record
    monkeypatch.setattr(
        SentMessageTracker, "record",
        lambda self, mid, *args, **kwargs: (recorded.append(mid), real_record(self, mid, *args, **kwargs))[1],
    )

    assert inbox.delivery.recover_sent_intents(tracker) == []

    assert recorded == [], "a retired row must settle, not be recorded as delivered"
    assert tracker.pending_intents() == []
    assert not tracker.has_pending
    assert inbox.snapshot(beta)["new"] == []
    assert poll_snapshot(inbox, beta).messages == ()
    (sent,) = inbox.sent(alpha, session_id=SENDER)["messages"]
    assert sent["status"] == "undeliverable"


def test_retired_row_survives_history_pruning_and_session_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, registry, alpha, beta = _home(tmp_path, monkeypatch)
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    stranded = _send(inbox, alpha, beta, to_session=GONE)
    token = _preview("beta")[stranded]["token"]
    _zeta(
        "maintain", "apply", "--project", "beta", "--action", "retire-exact",
        "--retired-session", GONE, "--reason", "gone", f"{stranded}={token}",
    )
    monkeypatch.setattr(project_inbox_module, "DONE_HISTORY_LIMIT", 1)
    for title in ("one", "two"):
        message_id = _send(inbox, alpha, beta, title=title)
        inbox.claim(beta, message_id, PARKED)
        inbox.done(beta, message_id, PARKED, "ok")
    inbox.remove_terminal_session_references((beta,), (GONE, SENDER), charge=lambda: None)

    assert [item["id"] for item in inbox.snapshot(beta)["done"]
            if item.get("disposition")] == [stranded]


def test_interrupted_retirement_is_already_terminal_and_apply_finishes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, registry, alpha, beta = _home(tmp_path, monkeypatch)
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    stranded = _send(inbox, alpha, beta, to_session=GONE)
    token = _preview("beta")[stranded]["token"]
    argv = (
        "maintain", "apply", "--project", "beta", "--action", "retire-exact",
        "--retired-session", GONE, "--reason", "gone", f"{stranded}={token}",
    )
    _zeta(*argv)
    inbox_dir = home / "projects" / beta / "inbox"
    # A crash after the source write but before the move leaves the row in new.
    os.rename(inbox_dir / "done" / f"{stranded}.json", inbox_dir / "new" / f"{stranded}.json")

    assert inbox.snapshot(beta)["new"] == []
    assert poll_snapshot(inbox, beta).messages == ()
    assert inbox.claim(beta, stranded, GONE) is None
    assert json.loads(_zeta(*argv)[1])["results"][0]["result"] == "applied"
    assert (inbox_dir / "done" / f"{stranded}.json").exists()
    assert not (inbox_dir / "new" / f"{stranded}.json").exists()


def test_apply_refuses_below_the_retirement_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, registry, alpha, beta = _home(tmp_path, monkeypatch)
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    stranded = _send(inbox, alpha, beta, to_session=GONE)
    token = _preview("beta")[stranded]["token"]
    inbox.observed_epoch = FEATURE_EPOCHS[StorageFeature.INBOX_RETIREMENT] - 1
    from zeta.project_inbox_retirement.maintenance import apply

    with pytest.raises(InboxError, match="stored-format epoch"):
        apply(
            inbox, beta, action="retire-exact", items=[(stranded, token)],
            reason="gone", retired_session=GONE,
        )
    assert [item["id"] for item in inbox.snapshot(beta)["new"]] == [stranded]


async def test_inbox_tool_resend_of_a_discarded_id_says_not_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from tests.support.owned import await_or_fail
    from zeta.tools.inbox import _inbox

    home, registry, alpha, beta = await await_or_fail(
        asyncio.to_thread(_home, tmp_path, monkeypatch), what="home setup"
    )
    tool_registry = SimpleNamespace(
        project_registry=registry,
        project_id=alpha,
        _session_store=SimpleNamespace(
            session_id=SENDER,
            observed_storage_epoch=registry.observed_storage_epoch,
            sent_message_receipts=lambda: (),
        ),
        sent_message_tracker=None,
    )
    arguments = {
        "action": "send", "project": beta, "kind": "info",
        "title": "fyi", "body": "b", "id": "c" * 32,
    }
    sent = await _inbox(tool_registry, arguments)
    assert sent["structuredContent"]["id"] == "c" * 32
    rows = await await_or_fail(asyncio.to_thread(_preview, "beta"), what="preview")
    code, _out, err = await await_or_fail(asyncio.to_thread(
        _zeta, "maintain", "apply", "--project", "beta", "--action", "discard-info",
        "--reason", "stale", f"{'c' * 32}={rows['c' * 32]['token']}",
    ), what="apply")
    assert code == 0, err

    retry = await _inbox(tool_registry, arguments)

    assert retry["isError"] is True
    error = retry["structuredContent"]["error"]
    assert error == {
        "kind": "delivery_retired", "message": error["message"],
        "id": "c" * 32, "disposition": "discarded",
    }
    assert "not delivered" in retry["content"][0]["text"]
    snapshot = await await_or_fail(asyncio.to_thread(ProjectInbox(
        registry, sessions_root=home / "sessions"
    ).snapshot, beta), what="snapshot")
    assert snapshot["new"] == []
