"""The decisions poll may skip a scan only when a full scan would return the same thing."""

from __future__ import annotations

import os
import random
import shutil
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from zeta.attention_decisions import (
    CLOSED_DAYS,
    FULL_SCAN_BACKSTOP,
    DecisionsScanGate,
    closed_by_reply,
    decisions_scan_stamp,
    open_decisions,
    read_attention_owners,
)
from zeta.attention_records import AttentionRecord, AttentionStore, ResolvedBy
from zeta.attention_replies import AttentionReplies, ReplyConflict
from zeta.core.session import SessionManager
from zeta.storage_format import StorageFormatError, verify


def _staged(home: Path) -> dict[str, tuple[tuple[str, str], ...]]:
    sessions = home / "sessions"
    return {
        path.name: AttentionReplies(home, path.name).staged()
        for path in sorted(sessions.iterdir())
        if (path / "attention").is_dir()
    }


def _old_scan(home: Path, sid: str, now: datetime) -> tuple:
    """The oracle: each view walks the home on its own, as before the shared walk."""
    return open_decisions(home, sid), closed_by_reply(home, sid, now=now), _staged(home)


def _shared_scan(home: Path, sid: str, now: datetime) -> tuple:
    owners = read_attention_owners(home)
    return (
        open_decisions(home, sid, owners=owners),
        closed_by_reply(home, sid, now=now, owners=owners),
        _staged(home),
    )


class _Home:
    def __init__(self, home: Path, rng: random.Random) -> None:
        self.home = home
        self.rng = rng
        self.manager = SessionManager(home)
        registry = self.manager.project_registry
        self.projects = [registry.create_project(name, "git").project_id for name in ("alpha", "beta")]
        self.roots: list[str] = []
        self.trash = home.parent / f"{home.name}-trash"
        self.trash.mkdir()
        for project in (*self.projects, None):
            self.add_root(project)
        self.viewed = self.roots[0]
        self.epoch = verify(home).writer_epoch

    def add_root(self, project: str | None) -> None:
        opened = self.manager.create(
            provider="codex", model="fake", cwd=self.home, project_id=project, auto_project=False
        )
        opened.store.close()
        self.roots.append(opened.store.session_id)

    def store(self, sid: str) -> AttentionStore:
        return AttentionStore(self.home / "sessions" / sid, writer_epoch=self.epoch)

    def records(self) -> list[tuple[str, AttentionRecord]]:
        return [
            (sid, record)
            for sid in self.roots
            for record in self.store(sid).list()
            if isinstance(record, AttentionRecord)
        ]

    def open_records(self) -> list[tuple[str, AttentionRecord]]:
        return [(sid, record) for sid, record in self.records() if record.status == "open"]

    def owner_project(self, sid: str) -> str | None:
        return self.manager.read_metadata(sid).project_id

    def step(self, now: datetime) -> str:
        """Apply one random write; return its kind (`oob` keeps every stamp)."""
        try:
            return self._step(now)
        except ReplyConflict:
            return "refused"  # a staged item refuses other replies before any write

    def _step(self, now: datetime) -> str:
        rng = self.rng
        kind = rng.choice(
            ["add", "add", "resolve", "reply", "stage", "rename", "project", "root_add", "root_remove", "view", "oob", *["none"] * 4]
        )
        open_records = self.open_records()
        if kind == "add":
            sid = rng.choice(self.roots)
            # Some records name another project, so an owner's project change moves them.
            project = self.owner_project(sid) if rng.random() < 0.7 else rng.choice(self.projects)
            self.store(sid).request(
                session_id=sid, project_id=project, entry_id=None, entry_seq=None,
                title=f"t-{rng.randrange(1000):04d}", why="because",
                kind=rng.choice(["decision", "decision", "answer", "decided"]),
            )
        elif kind == "resolve" and open_records:
            sid, record = rng.choice(open_records)
            AttentionReplies(self.home, sid).resolve_local(record.id, "done")
        elif kind == "reply" and open_records:
            sid, record = rng.choice(open_records)
            # Land near the 7-day closed cutoff so clock steps cross it.
            age = timedelta(days=CLOSED_DAYS) - timedelta(seconds=rng.choice([1, 30, 59, 90, 3600]))
            self.store(sid).replace(replace(
                record, status="resolved", decision="ok", resolved_at=(now - age).isoformat(),
                resolved_by=ResolvedBy("m" * 32, record.project_id or "p", sid),
            ))
        elif kind == "stage" and open_records:
            sid, record = rng.choice(open_records)
            if record.requires_action:
                AttentionReplies(self.home, sid).stage(record.id, f"reply {rng.randrange(100)}")
        elif kind == "rename":
            self.manager.rename(rng.choice(self.roots), f"name {rng.randrange(100)}")
        elif kind == "project":
            sid = rng.choice(self.roots)
            metadata = self.manager.read_metadata(sid)
            if metadata.project_id is None:
                self.manager.associate_project(metadata, rng.choice(self.projects))
        elif kind == "view":
            self.viewed = rng.choice(self.roots)
        elif kind == "root_add":
            self.add_root(rng.choice([*self.projects, None]))
        elif kind == "root_remove" and len(self.roots) > 2:
            sid = rng.choice([sid for sid in self.roots if sid != self.viewed])
            self.roots.remove(sid)
            os.replace(self.home / "sessions" / sid, self.trash / sid)
        elif kind == "oob" and self.records():
            # An out-of-band in-place edit that keeps the directory stamps.
            sid, record = rng.choice(self.records())
            path = self.home / "sessions" / sid / "attention" / f"{record.id}.json"
            info = path.stat()
            raw = path.read_bytes()
            path.write_bytes(raw.replace(b'"t-', b'"x-', 1) if b'"t-' in raw else raw.replace(b'"x-', b'"t-', 1))
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
            return "oob"
        return kind


def test_gated_reuse_never_returns_what_a_full_scan_would_not(tmp_path: Path) -> None:
    home = tmp_path / "home"
    state = _Home(home, random.Random(625))
    gate = DecisionsScanGate()
    # Injected clocks: wall time for the racy window and the closed cutoff,
    # monotonic for the backstop. Real writes land before the injected wall time.
    wall_offset = 0
    mono = 0.0
    now = datetime.now(UTC)
    cached = cached_at = scanned_now = None
    oob_since_scan = False
    reused = full = 0
    for _ in range(200):
        kind = state.step(now)
        oob_since_scan |= kind == "oob"
        step = state.rng.choice([0.5, 1.9, 2.1, 5.0, 30.0, 59.0, 61.0])
        wall_offset += int(step * 1e9)
        mono += step
        now_ns = time.time_ns() + wall_offset
        now = datetime.fromtimestamp(now_ns / 1e9, UTC)
        stamp = decisions_scan_stamp(home, state.viewed, now_ns=now_ns)
        assert stamp is not None
        if gate.reusable(stamp, now=mono):
            reused += 1
            assert mono - cached_at < FULL_SCAN_BACKSTOP
            fresh = _old_scan(home, state.viewed, now)
            if oob_since_scan:
                continue  # bounded by the backstop, asserted above
            assert cached[0] == fresh[0], f"reuse hid a zeta write ({kind})"
            assert cached[2] == fresh[2], "reuse hid a staged reply change"
            # Closed rows may differ only by the clock moving past the 7-day cutoff.
            assert cached[1] == closed_by_reply(home, state.viewed, now=scanned_now)
            continue
        full += 1
        result = _shared_scan(home, state.viewed, now)
        assert result == _old_scan(home, state.viewed, now), "the shared walk differs from separate walks"
        gate.record(stamp, now=mono)
        cached, cached_at, scanned_now = result, mono, now
        oob_since_scan = False
    assert reused > 10 and full > 10, (reused, full)


def test_every_zeta_write_that_changes_the_scan_changes_the_stamp(tmp_path: Path) -> None:
    home = tmp_path / "home"
    state = _Home(home, random.Random(7))
    later = time.time_ns() + 10**12
    now = datetime.now(UTC)
    changed = 0
    for _ in range(80):
        before = (decisions_scan_stamp(home, state.viewed, now_ns=later), _old_scan(home, state.viewed, now))
        kind = state.step(now)
        after = (decisions_scan_stamp(home, state.viewed, now_ns=later), _old_scan(home, state.viewed, now))
        if kind != "oob" and before[1] != after[1]:
            changed += 1
            assert before[0] != after[0], f"{kind} changed the scan but kept every stamp"
    assert changed > 10


def test_gate_refuses_symlinked_inputs_and_unsettled_or_old_stamps(tmp_path: Path) -> None:
    home = tmp_path / "home"
    state = _Home(home, random.Random(1))
    sid = state.roots[1]
    later = time.time_ns() + 10**12
    stamp = decisions_scan_stamp(home, sid, now_ns=later)
    gate = DecisionsScanGate()
    gate.record(stamp, now=0.0)
    assert gate.reusable(stamp, now=FULL_SCAN_BACKSTOP - 1)
    assert not gate.reusable(stamp, now=FULL_SCAN_BACKSTOP)
    # A stamp taken within the racy window of its newest write never proves reuse.
    fresh = decisions_scan_stamp(home, sid)
    assert fresh is not None and not fresh.settled
    gate.record(fresh, now=0.0)
    assert not gate.reusable(fresh, now=1.0)
    attention = home / "sessions" / sid / "attention"
    shutil.rmtree(attention, ignore_errors=True)
    target = tmp_path / "elsewhere"
    target.mkdir()
    attention.symlink_to(target)
    assert decisions_scan_stamp(home, sid, now_ns=later) is None



def _outcome(scan) -> object:
    try:
        return scan()
    except StorageFormatError as exc:  # a scan that fails shows an error; reuse must not hide it
        return type(exc)


def _rewrite(path: Path, edit) -> None:
    raw = path.read_bytes()
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_bytes(edit(raw))
    temp.chmod(path.stat().st_mode & 0o777)
    os.replace(temp, path)


def _meta_only_join(state: _Home, owner: str, project: str) -> None:
    # The metadata half of `associate_project`, with no registry write.
    state.manager._mutate(owner, lambda item: setattr(item, "project_id", project) or item)


# Each edit changes one stamp input alone and changes what a full scan returns.
_SOLE_INPUT_EDITS = {
    "root meta": lambda state, owner, alpha: _meta_only_join(state, owner, alpha),
    "own meta": lambda state, owner, alpha: _meta_only_join(state, state.roots[-1], state.projects[1]),
    "storage manifest": lambda state, owner, alpha: _rewrite(
        state.home / "storage-format.json",
        lambda raw: raw.replace(f"{state.epoch}".encode(), f"{state.epoch + 1}".encode(), 1),
    ),
    "projects dir": lambda state, owner, alpha: (state.home / "projects").chmod(0o755),
    "project record": lambda state, owner, alpha: (
        state.home / "projects" / alpha / "project.json"
    ).chmod(0o644),
}


@pytest.mark.parametrize("edit", sorted(_SOLE_INPUT_EDITS))
def test_a_change_to_one_stamp_input_alone_forces_the_next_poll_to_scan(tmp_path: Path, edit: str) -> None:
    home = tmp_path / "home"
    state = _Home(home, random.Random(3))
    owner = state.roots[2]
    alpha, beta = state.projects
    # The owner has no project, so its alpha record is in no queue until the owner joins alpha.
    state.store(owner).request(
        session_id=owner, project_id=alpha, entry_id=None, entry_seq=None,
        title="moved", why="because", kind="decision",
    )
    # An open decision of another project shows that project's name.
    other = state.roots[1]
    state.store(other).request(
        session_id=other, project_id=beta, entry_id=None, entry_seq=None,
        title="elsewhere", why="because", kind="decision",
    )
    state.add_root(None)
    viewed = state.roots[-1]
    if edit != "own meta":
        _meta_only_join(state, viewed, alpha)
    later = time.time_ns() + 10**12
    now = datetime.now(UTC)
    gate = DecisionsScanGate()
    gate.record(decisions_scan_stamp(home, viewed, now_ns=later), now=0.0)
    cached = _shared_scan(home, viewed, now)
    _SOLE_INPUT_EDITS[edit](state, owner, alpha)
    fresh = _outcome(lambda: _old_scan(home, viewed, now))
    assert fresh != cached, "the edit must change what a full scan returns"
    stamp = decisions_scan_stamp(home, viewed, now_ns=later)
    poll = cached if gate.reusable(stamp, now=1.0) else _outcome(lambda: _shared_scan(home, viewed, now))
    assert poll == fresh, f"reuse hid a {edit} change"
