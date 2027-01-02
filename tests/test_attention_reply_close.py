"""The close hook: a user inbox reply that names an attention item closes it.

Every test drives the public seams: inbox sends, the owner's inbox poll
(`ProjectInboxScanner.poll` with its `AttentionReplyHook`), the reply journal,
and the stored record. Each test names the mutation it catches.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from zeta import host_wake, storage_format
from zeta.attention_decisions import format_open_decisions, open_decisions
from zeta.attention_records import (
    AttentionRecord,
    AttentionStore,
    ResolvedBy,
    UnverifiedReply,
    state_attention_rows,
)
from zeta.attention_replies import AttentionReplies
from zeta.core.session import SessionManager
from zeta.core.session_execution import OwnerHint, SessionExecutionLease
from zeta.core.session_files import child_directory, session_root
from zeta.project_inbox import AGENT_ORIGIN, ProjectInbox, ProjectInboxScanner
from zeta.project_inbox_replies import hook as attention_reply_hook
from zeta.project_inbox_replies import poll_snapshot
from zeta.project_inbox_replies.hook import AttentionReplyHook
from zeta.runtime.project_registry_state import ProjectRegistryState
from zeta.storage_format import writer_epoch


@dataclass
class Env:
    home: Path
    manager: SessionManager
    project: str
    sessions: dict[str, Any] = field(default_factory=dict)

    @property
    def registry(self):
        return self.manager.project_registry

    @property
    def inbox(self) -> ProjectInbox:
        return ProjectInbox(self.registry, sessions_root=self.home / "sessions")

    def sid(self, label: str) -> str:
        return self.sessions[label].store.session_id

    def session_dir(self, label: str) -> Path:
        return self.home / "sessions" / self.sid(label)

    def kill(self, label: str) -> None:
        """Close the session's store: its lease is released and nobody holds it."""
        self.sessions[label].store.close()

    def ask(self, label: str, title: str = "pick a database") -> str:
        epoch = storage_format.verify(self.home).writer_epoch
        return AttentionStore(self.session_dir(label), writer_epoch=epoch).request(
            session_id=self.sid(label), project_id=self.project, entry_id=None, entry_seq=None,
            title=title, why="the user must choose",
        ).id

    def record(self, label: str, attention_id: str) -> AttentionRecord:
        return AttentionStore(self.session_dir(label), writer_epoch=20).get(attention_id)

    def record_bytes(self, label: str, attention_id: str) -> bytes:
        return (self.session_dir(label) / "attention" / f"{attention_id}.json").read_bytes()

    def scanner(self, label: str) -> ProjectInboxScanner:
        sid = self.sid(label)
        return ProjectInboxScanner(
            self.registry, self.project, sessions_root=self.home / "sessions", session_id=sid,
            reply_hook=AttentionReplyHook(
                self.home, self.project, sid, registry_state=ProjectRegistryState(self.registry)
            ),
        )

    def send(
        self, sender: str, attention_id: str | None, body: str = "use postgres", *,
        origin: str = "user", to_session: str | None = None, message_id: str | None = None,
    ) -> str:
        send = self.inbox.send_user if origin == "user" else self.inbox.send_agent
        return send(
            from_project=self.project, from_session=self.sid(sender), to_project=self.project,
            kind="reply", title="answer", body=body, in_reply_to=attention_id, to_session=to_session,
            message_id=message_id,
        )


@contextmanager
def _env(tmp_path: Path, labels: tuple[str, ...] = ("A", "B"), *, epoch: int | None = None) -> Iterator[Env]:
    home = tmp_path / ".zeta"
    if epoch is not None:
        storage_format.advance(home, expected_epoch=0, target_epoch=epoch)
    manager = SessionManager(home)
    env = Env(home, manager, manager.project_registry.create_project("alpha", "alpha work").project_id)
    try:
        for label in labels:
            env.sessions[label] = manager.create(
                provider="codex", model="fake", cwd=home, project_id=env.project, auto_project=False
            )
        yield env
    finally:
        for opened in env.sessions.values():
            opened.store.close()
        manager.project_registry._storage_lease.close()
        manager._storage_lease.close()


def _texts(notices) -> list[str]:
    return [notice.text for notice in notices]


def test_user_reply_closes_the_item_even_after_another_session_claimed_or_finished_it(tmp_path: Path) -> None:
    # mutation: poll_snapshot reads reply candidates from new only -> both items stay open.
    with _env(tmp_path, ("A", "B", "C")) as env:
        claimed_item, done_item = env.ask("B", "claimed"), env.ask("B", "done")
        owner = env.scanner("B")
        owner.poll()
        claimed = env.send("A", claimed_item, "claimed answer")
        finished = env.send("A", done_item, "done answer")
        env.inbox.claim(env.project, claimed, env.sid("C"))
        env.inbox.claim(env.project, finished, env.sid("C"))
        env.inbox.done(env.project, finished, env.sid("C"), "handled")

        _messages, _sent, notices = owner.poll()

        assert env.record("B", claimed_item).decision == "claimed answer"
        assert env.record("B", done_item).decision == "done answer"
        assert env.record("B", done_item).resolved_by == ResolvedBy(finished, env.project, env.sid("A"))
        assert all(notice.wrote for notice in notices) and len(notices) == 2, _texts(notices)


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_relayed_decisions_close_once_and_the_owner_poll_writes_nothing(tmp_path: Path, batch: bool) -> None:
    # mutation: resolved_outcome without its duplicate check -> the owner gets an already-resolved notice.
    with _env(tmp_path) as env:
        items = [env.ask("B", "first"), env.ask("B", "second")]
        replies = AttentionReplies(env.home, env.sid("B"))
        if batch:
            outcome = replies.stage_and_flush([(items[0], "one"), (items[1], "two")], env.sid("A"))
        else:
            items = items[:1]
            outcome = replies.reply(items[0], "one", env.sid("A"))
        sent = {item.attention_id: item.message_id for item in outcome.items}
        before = [env.record_bytes("B", item) for item in items]
        for item in items:
            assert env.record("B", item).resolved_by == ResolvedBy(sent[item], env.project, env.sid("A"))

        _messages, _sent, notices = env.scanner("B").poll()

        assert notices == ()
        assert [env.record_bytes("B", item) for item in items] == before


def test_an_agent_close_through_the_journal_leaves_no_unverified_entry(tmp_path: Path) -> None:
    # mutation: the hook checks the author before the resolved state -> an unverified entry is written.
    with _env(tmp_path) as env:
        item = env.ask("B")
        AttentionReplies(env.home, env.sid("B"), origin=AGENT_ORIGIN).reply(item, "agent pick", env.sid("A"))
        before = env.record_bytes("B", item)

        _messages, _sent, notices = env.scanner("B").poll()

        assert notices == ()
        assert env.record_bytes("B", item) == before
        assert env.record("B", item).unverified_replies == ()


@pytest.mark.parametrize("case", ["plain", "delegated", "authorless"])
def test_an_agent_reply_is_recorded_unverified_and_the_item_stays_open(tmp_path: Path, case: str) -> None:
    # mutations: the close rule reads is_trusted (authority) instead of author -> the delegated send
    # closes the item; a missing author counts as user -> the authorless candidate closes it.
    with _env(tmp_path) as env:
        item = env.ask("B")
        if case == "delegated":
            env.inbox.set_delegation(env.project, env.project, "reply", enabled=True)
        message_id = env.send("A", item, "agent says yes", origin="user" if case == "authorless" else "agent")
        trusted = env.inbox.list(env.project)["new"][0]["authority"] == "trusted_assignment"
        assert trusted is (case != "plain")

        if case == "authorless":
            # A record with no author (written below the delegation epoch) never closes.
            [candidate] = poll_snapshot(env.inbox, env.project).candidates
            hook = env.scanner("B").reply_hook
            notices, transient = hook.handle([dataclasses.replace(candidate, author=None)])
            assert not transient
        else:
            _messages, _sent, notices = env.scanner("B").poll()

        record = env.record("B", item)
        assert record.status == "open"
        [entry] = record.unverified_replies
        assert (entry.message_id, entry.via, entry.from_session) == (message_id, "inbox", env.sid("A"))
        assert _texts(notices) == [(
            f'unverified reply to {item} "pick a database" from agent session {env.sid("A")[:8]} '
            f"(message {message_id[:8]}); item stays open"
        )]
        assert f"unverified reply: agent session {env.sid('A')[:8]} · message {message_id[:8]}" in (
            format_open_decisions(open_decisions(env.home, env.sid("B")), fyi=None)
        )
        [row] = state_attention_rows(env.session_dir("B"), 20)
        assert row["unverified_replies"] == [entry.to_dict()]


@pytest.mark.parametrize("authority", ["information", "trusted_assignment"])
def test_a_relay_reply_never_closes_the_item(tmp_path: Path, authority: str) -> None:
    # mutation: the close rule reads is_trusted instead of author -> the trusted relay reply closes the item.
    from tests.test_relay_inbox import _message

    with _env(tmp_path) as env:
        item = env.ask("B")
        env.manager.set_relay_assignment_senders(
            env.sessions["B"].metadata, ["remote/remote/Agent-1"] if authority == "trusted_assignment" else [],
        )
        record = _message("remote", env.project) | {
            "to": f"local/{env.project}/receiver", "to_session_id": env.sid("B"), "in_reply_to": item,
            "kind": "reply",
        }
        env.inbox.publish_relay_information(record, recipient_project=env.project, recipient_session=env.sid("B"))

        _messages, _sent, notices = env.scanner("B").poll()

        stored = env.record("B", item)
        assert stored.status == "open"
        assert [(entry.via, entry.message_id) for entry in stored.unverified_replies] == [("relay", record["id"])]
        assert len(notices) == 1 and "from relay remote/" in notices[0].text


def test_unverified_replies_dedupe_by_message_and_keep_the_newest_five(tmp_path: Path) -> None:
    # mutations: dedupe removed -> two entries for one message; bound removed -> six entries kept.
    with _env(tmp_path) as env:
        item = env.ask("B")
        first = env.send("A", item, "agent one", origin="agent")
        env.scanner("B").poll()
        before = env.record_bytes("B", item)
        # A restarted owner sees the same message again; its record must not change.
        _messages, _sent, notices = env.scanner("B").poll()
        assert notices == () and env.record_bytes("B", item) == before

        later = [env.send("A", item, f"agent {index}", origin="agent") for index in range(5)]
        env.scanner("B").poll()

        kept = [entry.message_id for entry in env.record("B", item).unverified_replies]
        assert sorted(kept) == sorted(later) and first not in kept

        # mutation: the evicted oldest reply re-enters after a restart -> six notices and a rewrite per restart.
        full = env.record_bytes("B", item)
        for _restart in range(2):
            _messages, _sent, notices = env.scanner("B").poll()
            assert notices == () and env.record_bytes("B", item) == full


def test_the_earlier_of_two_user_replies_seen_in_one_poll_closes_the_item(tmp_path: Path) -> None:
    # mutation: candidates routed in message-id order -> the later reply, whose id sorts first, closes it.
    with _env(tmp_path) as env:
        item = env.ask("B")
        owner = env.scanner("B")
        owner.poll()
        first = env.send("A", item, "first answer", message_id="f" * 32)
        later = env.send("A", item, "later correction", message_id="0" * 32)

        _messages, _sent, notices = owner.poll()

        record = env.record("B", item)
        assert (record.decision, record.resolved_by) == ("first answer", ResolvedBy(first, env.project, env.sid("A")))
        assert [(notice.message_id, notice.wrote) for notice in notices] == [(first, True), (later, False)]
        assert "arrived after it was resolved" in notices[1].text


def test_a_user_reply_after_unverified_ones_closes_and_later_replies_change_nothing(tmp_path: Path) -> None:
    # mutation: the resolved check runs after the author rules -> the late agent reply is appended to a resolved item.
    with _env(tmp_path) as env:
        item = env.ask("B")
        owner = env.scanner("B")
        agent = env.send("A", item, "agent guess", origin="agent")
        owner.poll()
        user = env.send("A", item, "user answer")
        owner.poll()
        record = env.record("B", item)
        assert (record.status, record.decision) == ("resolved", "user answer")
        assert [entry.message_id for entry in record.unverified_replies] == [agent]
        before = env.record_bytes("B", item)

        late_user = env.send("A", item, "changed my mind")
        late_agent = env.send("A", item, "agent again", origin="agent")
        _messages, _sent, notices = owner.poll()

        assert env.record_bytes("B", item) == before
        assert env.record("B", item).resolved_by == ResolvedBy(user, env.project, env.sid("A"))
        assert [(notice.message_id, notice.wrote) for notice in notices] == [(late_user, False)]
        assert "arrived after it was resolved" in notices[0].text
        assert late_agent not in {notice.message_id for notice in notices}


def test_only_the_exact_id_of_this_sessions_item_matches(tmp_path: Path) -> None:
    # mutation: the hook writes a live other session's item as if it were its own -> B's record changes.
    with _env(tmp_path, ("A", "B", "C")) as env:
        item = env.ask("B", "pick a database")
        env.send("A", None, f"about {item}: pick a database")  # id in the body, no in_reply_to
        before = env.record_bytes("B", item)
        _messages, _sent, notices = env.scanner("B").poll()
        assert notices == () and env.record_bytes("B", item) == before

        env.send("A", item, "user answer")
        _messages, _sent, notices = env.scanner("C").poll()  # B is live: C leaves it alone

        assert notices == () and env.record_bytes("B", item) == before


def test_a_successor_closes_a_dead_owners_item_and_never_leases_a_live_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # mutation: the owner probe removed -> C tries B's lease while B is live (the spy sees an acquire).
    with _env(tmp_path, ("A", "B", "C")) as env:
        live_item = env.ask("B", "live")
        acquired: list[str] = []
        real_acquire = SessionExecutionLease.acquire.__func__

        def spy(cls, *args, **kwargs):
            acquired.append(kwargs.get("session_id"))
            return real_acquire(cls, *args, **kwargs)

        # test-contract: seam count lease attempts made by the hook
        monkeypatch.setattr(SessionExecutionLease, "acquire", classmethod(spy))
        successor = env.scanner("C")
        live_reply = env.send("A", live_item, "for the live owner")
        _messages, _sent, notices = successor.poll()
        assert (notices, acquired) == ((), [])
        assert live_reply in successor.reply_hook.seen
        assert env.record("B", live_item).status == "open"

        dead_item = env.ask("B", "dead")
        env.kill("B")
        reply = env.send("A", dead_item, "for the dead owner")  # moves the generation
        _messages, _sent, notices = successor.poll()

        assert acquired == [env.sid("B")]  # only the dead owner's item took a lease
        assert env.record("B", dead_item).resolved_by == ResolvedBy(reply, env.project, env.sid("A"))
        assert env.record("B", live_item).status == "open"  # never retried
        assert [notice.message_id for notice in notices] == [reply]


@pytest.mark.parametrize("case", ["staged", "empty", "oversize", "spilled"])
def test_invalid_user_replies_are_refused_with_a_reason(tmp_path: Path, case: str) -> None:
    # mutation: the validity checks removed -> the item closes with a staged, empty, or oversize decision.
    reasons = {
        "staged": "staged in a TUI decisions popup",
        "empty": "the reply is empty",
        "oversize": "the reply is over 32,000 bytes",
        "spilled": "the reply is over 32,000 bytes",
    }
    bodies = {"staged": "user answer", "empty": "   ", "oversize": "x" * 32_001, "spilled": "y" * 70_000}
    with _env(tmp_path) as env:
        item = env.ask("B")
        if case == "staged":
            AttentionReplies(env.home, env.sid("B")).stage(item, "staged answer")
        env.send("A", item, bodies[case])

        _messages, _sent, notices = env.scanner("B").poll()

        assert env.record("B", item).status == "open"
        [notice] = notices
        assert not notice.wrote and reasons[case] in notice.text, notice.text
        if case == "spilled":
            assert (env.home / "projects" / env.project / "inbox" / "bodies").iterdir()


def test_below_the_feature_epoch_a_user_reply_is_refused_and_the_journal_still_closes(tmp_path: Path) -> None:
    # mutation: the resolved check runs after the epoch check -> the journal's own message gets a refused notice.
    with _env(tmp_path, epoch=19) as env:
        item, relayed = env.ask("B", "by inbox"), env.ask("B", "by journal")
        env.send("A", item, "user answer")
        env.send("A", item, "agent answer", origin="agent")
        AttentionReplies(env.home, env.sid("B")).reply(relayed, "journal answer", env.sid("A"))

        _messages, _sent, notices = env.scanner("B").poll()

        assert env.record("B", item).status == "open"
        assert env.record("B", item).unverified_replies == ()
        journal = env.record("B", relayed)
        assert (journal.status, journal.resolved_by) == ("resolved", None)
        [notice] = notices
        assert f"storage-format advance --expected-epoch 19 --target-epoch {writer_epoch()}" in notice.text


def test_a_restart_repeats_no_notice_and_other_sessions_never_speak_for_a_dead_owner(tmp_path: Path) -> None:
    # mutations: first-poll seeding removed -> the restart repeats the already-resolved notice;
    # a no-write notice emitted for a foreign item -> C or D reports B's refused reply.
    with _env(tmp_path, ("A", "B", "C", "D")) as env:
        item = env.ask("B")
        first = env.send("A", item, "first")
        env.scanner("B").poll()
        late = env.send("A", item, "late")
        env.inbox.claim(env.project, late, env.sid("B"))  # the owner's model took it
        restarted = env.scanner("B").poll()[2]
        assert restarted == ()
        assert env.record("B", item).resolved_by.message_id == first

        staged = env.ask("B", "staged")
        AttentionReplies(env.home, env.sid("B")).stage(staged, "popup answer")
        env.kill("B")
        env.send("A", staged, "inbox answer", to_session=env.sid("B"))
        env.send("A", item, "too late", to_session=env.sid("B"))
        for label in ("C", "D"):
            assert env.scanner(label).poll()[2] == (), label
            assert env.scanner(label).poll()[2] == (), label  # a restart stays quiet
        assert env.record("B", staged).status == "open"


def test_a_failed_lease_is_retried_by_a_forced_rescan_without_a_generation_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # mutations: the transient outcome added to seen, or the forced rescan removed -> the item stays open;
    # a forced rescan after every failure -> a lasting failure rescans every poll.
    with _env(tmp_path, ("A", "B", "C")) as env:
        item = env.ask("B")
        env.kill("B")
        successor = env.scanner("C")
        successor.poll()
        reply = env.send("A", item, "user answer")
        # test-contract: seam the probe saw no holder; a recoverer then takes the lease first
        monkeypatch.setattr(attention_reply_hook, "owner_state", lambda home, owner: None)

        def held(polls: int) -> list[object]:
            with session_root(env.home / "sessions") as root_fd, child_directory(root_fd, env.sid("B")) as fd:
                lease = SessionExecutionLease.acquire(
                    fd, session_id=env.sid("B"), owner=OwnerHint("headless"), recovery=True,
                    require_unowned=True, home=env.home,
                )
                try:
                    return [successor.poll() for _ in range(polls)]
                finally:
                    lease.close()

        assert held(1)[0][2] == ()
        assert env.record("B", item).status == "open"
        assert reply not in successor.reply_hook.seen

        _messages, _sent, notices = successor.poll()  # nothing moved since

        assert env.record("B", item).resolved_by == ResolvedBy(reply, env.project, env.sid("A"))
        assert [notice.message_id for notice in notices] == [reply]

        # A failure that lasts gets one forced rescan, then waits for a generation move.
        second = env.ask("B")
        env.send("A", second, "user answer")
        failed, forced, idle = held(3)
        assert (failed[0] is not None, forced[0] is not None, idle[0]) == (True, True, None)
        assert env.record("B", second).status == "open"


def test_a_reply_addressed_to_a_dead_owner_reaches_its_successor(tmp_path: Path) -> None:
    # mutation: poll_snapshot filters new candidates by to_session -> C never sees the reply.
    with _env(tmp_path, ("A", "B", "C", "D")) as env:
        item = env.ask("B")
        env.kill("B")
        reply = env.send("A", item, "user answer", to_session=env.sid("B"))

        messages, _sent, notices = env.scanner("C").poll()

        assert env.record("B", item).resolved_by == ResolvedBy(reply, env.project, env.sid("A"))
        assert [notice.message_id for notice in notices] == [reply]
        assert reply not in {message["message_id"] for message in messages}
        assert env.inbox.new_ids(env.project, session_id=env.sid("D")) == ()
        assert reply in {record["id"] for record in env.inbox.list(env.project)["new"]}


def test_the_owner_waits_for_a_journal_that_holds_the_lock_at_epoch_19(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # mutation: classification before journal recovery -> the owner's poll sees the open item and refuses.
    with _env(tmp_path, epoch=19) as env:
        item = env.ask("B")
        owner = env.scanner("B")
        owner.poll()
        results: list[tuple] = []
        polls: list[threading.Thread] = []
        waiting = threading.Event()
        real_lock = AttentionReplies._lock

        def lock(self):
            if threading.current_thread() in polls:
                waiting.set()  # the poll now waits for the journal's lock
            return real_lock(self)

        # test-contract: seam observe the poll reaching the owner's attention lock
        monkeypatch.setattr(AttentionReplies, "_lock", lock)

        def poll_now() -> None:
            # The owner polls at publish time, while the journal still holds the lock.
            def run() -> None:
                try:
                    results.append(owner.poll())
                finally:
                    waiting.set()

            polls.append(threading.Thread(target=run))
            polls[0].start()
            assert waiting.wait(hang_guard()), "the owner poll neither waited nor finished"

        def wake_then_poll(home: Path | str, topics: host_wake.WakeTopic) -> None:
            if topics & host_wake.WakeTopic.INBOX and not polls:
                poll_now()

        # test-contract: seam the owner's poll runs at the reply's inbox wake
        monkeypatch.setattr(host_wake, "wake_hosts", wake_then_poll)
        AttentionReplies(env.home, env.sid("B")).reply(item, "journal answer", env.sid("A"))
        polls[0].join(hang_guard())
        assert not polls[0].is_alive()

        assert env.record("B", item).status == "resolved"
        assert results[0][2] == ()


def test_reply_keys_round_trip_and_are_refused_below_the_epoch(tmp_path: Path) -> None:
    # mutations: a key left out of the accepted set -> the record does not load; the write gate removed -> epoch 19 stores it.
    with _env(tmp_path) as env:
        item = env.ask("B")
        old = env.record("B", item)
        resolved_by = ResolvedBy("b" * 32, env.project, env.sid("A"))
        replies = tuple(
            UnverifiedReply(f"{index:032x}", "relay", "remote/p/a", "c" * 32, "2026-12-19T00:00:00Z")
            for index in range(5)
        )
        stored = AttentionRecord(**{
            **{name: getattr(old, name) for name in old.__dataclass_fields__},
            "resolved_by": resolved_by, "unverified_replies": replies,
        })
        AttentionStore(env.session_dir("B"), writer_epoch=20).replace(stored)
        assert env.record("B", item) == stored
        raw = json.loads(env.record_bytes("B", item))
        assert AttentionRecord.from_dict(raw) == stored
        with pytest.raises(ValueError, match="1 to 5"):
            AttentionRecord.from_dict({**raw, "unverified_replies": [*raw["unverified_replies"], raw["unverified_replies"][0]]})
        for key in ("resolved_by", "unverified_replies"):
            with pytest.raises(ValueError, match="newer storage epoch"):
                AttentionStore(env.session_dir("B"), writer_epoch=19).replace(
                    AttentionRecord(**{
                        **{name: getattr(old, name) for name in old.__dataclass_fields__},
                        key: stored.resolved_by if key == "resolved_by" else replies,
                    })
                )
        assert "resolved_by" not in json.loads(env.record_bytes("B", env.ask("B", "plain")))


@pytest.mark.asyncio
async def test_a_serve_user_reply_closes_the_item_and_the_notice_reaches_the_client(tmp_path: Path) -> None:
    # mutation: the scanner never calls the hook -> the item stays open and no notice event arrives.
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.support.server_client import read_until, request
    from tests.test_server import _connect
    from zeta.project_registry import ProjectRegistry
    from zeta.protocol.types import TextContent
    from zeta.server import ZetaServer

    home, cwd = tmp_path / "home", tmp_path / "work"
    cwd.mkdir()

    def create_project() -> str:
        registry = ProjectRegistry(home / "projects")
        try:
            return registry.create_project("serve attention", "test", cwd).project_id
        finally:
            registry._storage_lease.close()

    project_id = await asyncio.to_thread(create_project)
    server = ZetaServer(
        home=home,
        cwd=cwd,
        port=0,
        provider="codex",
        backend_factory=lambda *_: (FakeBackend([ScriptedTurn(content=[TextContent("noted")])]), "offline"),
    )
    reader, writer = await _connect(server)
    try:
        features = ["projects", "project_writes_v1", "inbox_reply_to_v1"]
        hello = await request(reader, writer, 1, "hello", {"protocol_version": "1.2", "features": features})
        assert "inbox_reply_to_v1" in hello[-1]["result"]["capabilities"]["features"]
        session_id = (await request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]["result"][
            "session"
        ]["session_id"]
        session_dir = home / "sessions" / session_id
        item = await asyncio.to_thread(
            lambda: AttentionStore(session_dir, writer_epoch=20).request(
                session_id=session_id, project_id=project_id, entry_id=None, entry_seq=None,
                title="pick a database", why="the user must choose",
            ).id
        )
        sent = await request(reader, writer, 3, "project_inbox_send", {
            "project_id": project_id,
            "mutation": {
                "kind": "reply", "title": "answer", "body": "use postgres", "delivery_id": "web-1",
                "in_reply_to": item,
            },
        })
        message_id = sent[-1]["result"]["data"]["message_id"]

        frames = await read_until(
            reader, lambda frame: f"closed {item}" in json.dumps(frame), timeout=hang_guard(), what="close notice",
        )

        notice = next(frame for frame in frames if f"closed {item}" in json.dumps(frame))
        assert notice["params"]["event"] == "sub_agent_receipt", notice
        record = await asyncio.to_thread(AttentionStore(session_dir, writer_epoch=20).get, item)
        assert (record.status, record.decision) == ("resolved", "use postgres")
        assert record.resolved_by == ResolvedBy(message_id, project_id, session_id)
        # The inbox reply also wakes the session; wait for that turn to settle before /decisions.
        await read_until(
            reader,
            lambda frame: frame.get("params", {}).get("event") == "agent_end",
            timeout=hang_guard(),
            what="inbox wake turn",
        )
        # test-contract: seam no public event signals post-agent_end turn-task teardown
        turn_task = server.controllers.attached().control._turn_task
        if turn_task is not None:
            await await_or_fail(asyncio.shield(turn_task), what="inbox wake turn cleanup")
        rows = await request(reader, writer, 4, "slash_run", {"session_id": session_id, "text": "/decisions closed"})
        assert "result" in rows[-1], rows
        assert f"session {session_id[:8]} · message {message_id[:8]} · pick a database" in (
            rows[-1]["result"]["text"]
        )
    finally:
        await close_serve(server, writer)


def _status(app) -> str:
    from zeta.tui.layout import status_toolbar

    return "".join(text for _style, text in status_toolbar(app, 160))


def _panel_text(app) -> str:
    return "\n".join(
        "".join(fragment[1] for fragment in line) for line in app._decisions_panel.render_lines()
    )


@pytest.mark.asyncio
async def test_a_tui_user_reply_closes_the_item_and_every_tui_view_shows_the_origin(tmp_path: Path) -> None:
    # mutations: the scanner never calls the hook -> no close; the live publish removed or the
    # harness_notice refresh trigger removed -> no notice on screen or a stale status-bar count;
    # an unverified or closed render line removed -> the panel and /decisions closed lack it.
    from io import StringIO

    from rich.console import Console

    from tests.support.fake_backend import FakeBackend
    from tests.support.owned import await_or_fail
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tui.app import TUIApp

    scope = _env(tmp_path)
    env = await asyncio.to_thread(scope.__enter__)
    try:
        owner = env.sessions["B"]
        closed_item = await asyncio.to_thread(env.ask, "B", "pick a database")
        open_item = await asyncio.to_thread(env.ask, "B", "pick a cache")
        console = StringIO()
        app = TUIApp(
            AgentLoop(
                FakeBackend([]), owner.store, skill_catalog=SkillCatalog.empty(),
                root_project_id=env.project, project_registry=env.registry,
            ),
            provider="codex", model="fake", zeta_home=env.home,
            console=Console(file=console, force_terminal=True, width=200),
        )
        app.loop.session_metadata = owner.metadata  # set by runtime composition
        try:
            await app._decisions_tick()
            assert "2 decisions" in _status(app), _status(app)
            counted = asyncio.Event()
            app._invalidate_prompt = lambda: counted.set() if app.decisions_count == 1 else None

            sent = await app.slash_inbox(
                f"send --in-reply-to {closed_item} {env.project} reply answer -- use postgres"
            )
            message_id = sent.removeprefix("inbox message sent: ")
            agent = await asyncio.to_thread(env.send, "A", open_item, "agent guess", origin="agent")
            await app.loop._poll_project_inbox_once()
            await await_or_fail(counted.wait(), what="the status-bar count after the close notice")

            record = await asyncio.to_thread(env.record, "B", closed_item)
            assert (record.decision, record.resolved_by) == (
                "use postgres", ResolvedBy(message_id, env.project, env.sid("B")),
            )
            shown = console.getvalue()
            assert f"closed {closed_item}" in shown and f"unverified reply to {open_item}" in shown, shown
            assert "1 decision" in _status(app)

            session = app._make_session()
            app._active_session = session
            app._install_full_screen_layout(session)
            await app._open_decisions_panel()
            panel = _panel_text(app)
            assert f"unverified reply: agent session {env.sid('A')[:8]} · message {agent[:8]}" in panel, panel
            assert "closed by reply" in panel
            assert f"session {env.sid('B')[:8]} · message {message_id[:8]} · pick a database" in panel, panel
            listed = await app.slash_decisions("closed")
            assert f"session {env.sid('B')[:8]} · message {message_id[:8]} · pick a database" in listed, listed
        finally:
            stopped = app.stop_decisions_poll()
            await await_or_fail(stopped, what="the decisions poll stop")
            await app.close()
    finally:
        await asyncio.to_thread(scope.__exit__, None, None, None)


@pytest.mark.asyncio
async def test_the_off_loop_hook_survives_cancels_without_losing_or_repeating_a_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # mutations: notices not carried in _PollResult -> the first notice is never appended;
    # reply_notices not cleared after the append -> the redelivered poll appends it again.
    from tests.support.fake_backend import FakeBackend
    from tests.support.owned import await_or_fail
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog

    scope = _env(tmp_path)
    env = await asyncio.to_thread(scope.__enter__)
    loop = None
    try:
        first = await asyncio.to_thread(env.ask, "B", "one")
        second = await asyncio.to_thread(env.ask, "B", "two")
        loop = AgentLoop(
            FakeBackend([]), env.sessions["B"].store, skill_catalog=SkillCatalog.empty(),
            root_project_id=env.project, project_registry=env.registry,
        )
        appended: list[str] = []
        held, release = asyncio.Event(), asyncio.Event()
        real_append = loop._append_turn_message

        async def append(message, *args, **kwargs):
            if message.metadata.get("zeta_event") == "attention_reply_close" and not release.is_set():
                held.set()
                await await_or_fail(release.wait(), what="the released notice append")
            entry = await real_append(message, *args, **kwargs)
            if message.metadata.get("zeta_event") == "attention_reply_close":
                appended.append(message.content[0].text)
            return entry

        # test-contract: seam hold the notice append so a cancel lands after the worker returned
        monkeypatch.setattr(loop, "_append_turn_message", append)
        await asyncio.to_thread(env.send, "A", first, "first answer")
        poll = asyncio.create_task(loop._poll_project_inbox_once())
        await await_or_fail(held.wait(), what="the held notice append")
        poll.cancel()
        await await_or_fail(asyncio.wait([poll]), what="the cancelled poll")
        assert (await asyncio.to_thread(env.record, "B", first)).status == "resolved"
        assert appended == []
        release.set()
        await await_or_fail(loop._poll_project_inbox_once(), what="the next poll")
        assert [text for text in appended if f"closed {first}" in text] and len(appended) == 1, appended

        produced, unblock = asyncio.Event(), asyncio.Event()
        real_ensure = loop._ensure_step_delivery

        async def ensure():
            flow = await real_ensure()
            real_produce = flow.produce

            async def produce(item):
                if not unblock.is_set():
                    produced.set()
                    await await_or_fail(unblock.wait(), what="the released inbox delivery")
                return await real_produce(item)

            flow.produce = produce
            return flow

        # test-contract: seam hold the inbox delivery after the notices were appended
        monkeypatch.setattr(loop, "_ensure_step_delivery", ensure)
        await asyncio.to_thread(env.send, "A", second, "second answer")
        poll = asyncio.create_task(loop._poll_project_inbox_once())
        await await_or_fail(produced.wait(), what="the held inbox delivery")
        poll.cancel()
        await await_or_fail(asyncio.wait([poll]), what="the cancelled delivery")
        unblock.set()
        await await_or_fail(loop._poll_project_inbox_once(), what="the redelivered poll")

        assert [text for text in appended if f"closed {second}" in text] == [appended[-1]]
        assert len(appended) == 2, appended
    finally:
        if loop is not None:
            await loop.close()
        await asyncio.to_thread(scope.__exit__, None, None, None)
