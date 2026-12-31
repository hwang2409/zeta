"""Root session lists read only the newest metadata they show, in the full sort's order."""

from __future__ import annotations

import json
import os
import random
import uuid
from datetime import UTC, datetime, timedelta
from itertools import islice
from pathlib import Path

import pytest

import zeta.core.session as session_module
from zeta.core.session import (
    SessionManager,
    list_session_metadata_read_only,
    read_session_metadata,
)
from zeta.core.session_files import SessionError

START = datetime(2026, 12, 1, tzinfo=UTC)
CWDS = ("/work/a", "/work/b", "/work/c")


def _template(home: Path) -> dict:
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=home, auto_project=False)
    opened.store.close()
    meta = home / "sessions" / opened.metadata.session_id / "meta.json"
    value = json.loads(meta.read_text())
    for child in meta.parent.iterdir():
        child.unlink() if child.is_file() else None
    return value


def _write(sessions: Path, template: dict, *, updated: datetime, mtime: float, cwd: str, prompt: str = "") -> str:
    session_id = uuid.uuid4().hex
    value = dict(template, session_id=session_id, updated_at=updated.isoformat(), cwd=cwd)
    if prompt:
        value["system_prompt"] = prompt
    directory = sessions / session_id
    directory.mkdir()
    (directory / "meta.json").write_text(json.dumps(value))
    os.utime(directory / "meta.json", (mtime, mtime))
    return session_id


def _oracle(sessions: Path) -> list:
    """The old full scan: read every root, sort by updated_at, ties by session id."""
    rows = []
    for name in os.listdir(sessions):
        if name.startswith("."):
            continue
        try:
            rows.append(read_session_metadata(sessions, name))
        except SessionError:
            continue
    rows.sort(key=lambda item: item.session_id)
    return sorted(rows, key=lambda item: item.updated_at, reverse=True)


def _skewed_home(tmp_path: Path, roots: int, *, seed: int) -> tuple[SessionManager, Path]:
    home = tmp_path / "home"
    template = _template(home)
    sessions = home / "sessions"
    rng = random.Random(seed)
    for index in range(roots):
        updated = START + timedelta(seconds=rng.randrange(0, roots * 4))
        if index % 17 == 0:  # many share one updated_at
            updated = START + timedelta(seconds=roots * 2)
        if index % 5 == 0:
            updated += timedelta(microseconds=rng.randrange(1, 999_999))
        lag = rng.choice((0.0, rng.uniform(0, 2), rng.uniform(0, 4.9), rng.uniform(60, 86_400)))
        _write(sessions, template, updated=updated, mtime=updated.timestamp() + lag, cwd=rng.choice(CWDS))
    (sessions / "no-meta").mkdir()
    (sessions / "corrupt").mkdir()
    (sessions / "corrupt" / "meta.json").write_text("{not json")
    (sessions / "mismatch").mkdir()
    (sessions / "mismatch" / "meta.json").write_text(json.dumps(dict(template, session_id="other")))
    (sessions / ".staging").mkdir()
    return SessionManager(home), sessions


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_newest_first_matches_the_full_sort_with_skew_ties_and_damage(tmp_path: Path, seed: int) -> None:
    from zeta.core.session import iter_session_metadata_read_only

    manager, sessions = _skewed_home(tmp_path, 400, seed=seed)
    expected = _oracle(sessions)
    assert len(expected) == 400
    assert [m.session_id for m in list_session_metadata_read_only(sessions)] == [m.session_id for m in expected]
    for limit in (1, 20, 1000):
        assert [p.session_id for p in manager.list_session_previews(limit=limit)] == [
            m.session_id for m in expected[:limit]
        ]
        for cwd in CWDS:
            shown = list(islice((m for m in iter_session_metadata_read_only(sessions) if m.cwd == cwd), limit))
            assert [m.session_id for m in shown] == [m.session_id for m in expected if m.cwd == cwd][:limit]
    for cwd in CWDS:
        newest = next(m for m in expected if m.cwd == cwd)
        assert manager.find_most_recent(cwd=cwd).session_id == newest.session_id
    with pytest.raises(SessionError):
        manager.find_most_recent(cwd="/work/none")


@pytest.mark.parametrize("stamp", ["future", "not canonical"])
def test_a_read_root_that_breaks_the_bound_falls_back_to_reading_every_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stamp: str,
) -> None:
    manager, sessions = _skewed_home(tmp_path, 300, seed=4)
    template = _template(tmp_path / "other")
    latest = max(os.stat(sessions / name / "meta.json").st_mtime for name in os.listdir(sessions)
                 if (sessions / name / "meta.json").exists())
    # the newest file, stamped a day after its own mtime (or in a form whose string order is not time order)
    if stamp == "future":
        updated = datetime.fromtimestamp(latest + 1, UTC) + timedelta(days=1)
        broken = _write(sessions, template, updated=updated, mtime=latest + 1, cwd=CWDS[0])
    else:
        broken = _write(sessions, template, updated=START, mtime=latest + 1, cwd=CWDS[0])
        meta = sessions / broken / "meta.json"
        meta.write_text(json.dumps(dict(json.loads(meta.read_text()), updated_at="2026-12-01T00:00:00Z")))
        os.utime(meta, (latest + 1, latest + 1))
    expected = _oracle(sessions)
    reads: list[str] = []
    real = session_module.read_session_metadata

    def counted(sessions_dir, session_id, **kwargs):
        reads.append(session_id)
        return real(sessions_dir, session_id, **kwargs)

    # test-contract: seam count the metadata decodes the picker pays for.
    monkeypatch.setattr(session_module, "read_session_metadata", counted)
    assert [p.session_id for p in manager.list_session_previews(limit=20)] == [m.session_id for m in expected[:20]]
    assert len(reads) >= 300  # no bound is trusted after the broken root: every root is read


def test_the_picker_reads_only_the_newest_metadata_at_two_thousand_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    template = _template(home)
    sessions = home / "sessions"
    order = list(range(2000))
    random.Random(5).shuffle(order)
    for minute in order:
        updated = START + timedelta(minutes=minute)
        _write(sessions, template, updated=updated, mtime=updated.timestamp() + 1.5, cwd=CWDS[minute % 3])
    manager = SessionManager(home)
    reads: list[str] = []
    real = session_module.read_session_metadata

    def counted(sessions_dir, session_id, **kwargs):
        reads.append(session_id)
        return real(sessions_dir, session_id, **kwargs)

    # test-contract: seam count the metadata decodes the picker and --continue pay for.
    monkeypatch.setattr(session_module, "read_session_metadata", counted)
    previews = manager.list_session_previews(limit=20)
    assert [p.updated_at for p in previews] == [
        (START + timedelta(minutes=minute)).isoformat() for minute in range(1999, 1979, -1)
    ]
    assert len(reads) <= 22, f"the picker decoded {len(reads)} metadata files for 20 rows"
    reads.clear()
    assert manager.find_most_recent(cwd=CWDS[0]).updated_at == (START + timedelta(minutes=1998)).isoformat()
    assert len(reads) <= 3, f"--continue decoded {len(reads)} metadata files"


def test_a_full_list_stays_sorted_when_the_bound_breaks_after_earlier_rows(tmp_path: Path) -> None:
    template = _template(tmp_path / "other")
    manager = SessionManager(tmp_path / "home")
    sessions = manager.sessions_dir
    sessions.mkdir(parents=True, exist_ok=True)
    base = START.timestamp()
    # v is the newest by updated_at, but its mtime is the oldest, so the scan reads it last,
    # after a and b were already yielded as newest
    a = _write(sessions, template, updated=START + timedelta(seconds=100), mtime=base + 100, cwd=CWDS[0])
    b = _write(sessions, template, updated=START + timedelta(seconds=90), mtime=base + 90, cwd=CWDS[0])
    v = _write(sessions, template, updated=START + timedelta(seconds=200), mtime=base + 50, cwd=CWDS[0])
    assert [m.session_id for m in list_session_metadata_read_only(sessions)] == [v, a, b]
