"""Bounded whole-file readers preserve one published copy during replacement."""

from __future__ import annotations

import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pytest

from tests.support.retention_owner import _run_sweep
from tests.support.storage_homes import initialize_storage_home
from tests.test_server_agent_catalog import _child
from zeta.attention_records import read_bounded_session_json
from zeta.core import session_files
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.server.handlers.resources import _agent_run_catalog as catalog
from zeta.session_retention import RetentionPlanner, retention_authority
from zeta.storage_format import open_writer


def _attention(home, stack):
    target = home / "attention.json"
    target.write_text('{"old": true}')
    fd = stack.enter_context(session_files.session_root(home))
    return target, lambda: read_bounded_session_json(fd, target.name), {"old": True}


def _catalog(home, stack):
    stack.enter_context(open_writer(home))
    child = _child(home / "sessions", "root:1")

    def read():
        rows, _, _ = catalog.read_page(home, root_id="root", state=None, after=None, limit=1)
        return [row["run_id"] for row in rows]

    return child / "agent_lifecycle.json", read, ["root:1"]


def _registry(home, stack):
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("alpha", "alpha work")
    return registry.root / project.project_id / "project.json", registry.list_projects_read_only, [project]


def _retention(home, stack):
    # Epoch 11 supports arming a completed preview.
    initialize_storage_home(home)
    (home / "storage-format.json").write_text('{"writer_epoch":11}\n')
    (home / "sessions").mkdir(exist_ok=True)
    lease = stack.enter_context(open_writer(home))
    with RetentionPlanner(home, lease) as planner:
        _run_sweep(planner, days=30)
    return home / "retention-state.json", lambda: retention_authority(home, lease, days=lambda: 30).applied, True


def _inbox(home, stack, *, target_kind):
    registry = ProjectRegistry(home / "projects")
    source = registry.create_project("alpha", "alpha work")
    destination = registry.create_project("beta", "beta work")
    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
    body = "large body\n" * 10_000
    message = inbox.send_user(
        from_project=source.project_id, from_session="a" * 32, to_project="beta",
        kind="bug_report", title="A bug", body=body,
    )
    root = registry.root / destination.project_id / "inbox"
    target = root / (f"bodies/{message}.txt" if target_kind == "body" else f"new/{message}.json")
    return target, lambda: [row["body"] for row in inbox.list(destination.project_id)["new"]], [body]


@pytest.mark.platform
@pytest.mark.parametrize("setup", [
    pytest.param(_attention, id="attention"),
    pytest.param(_catalog, id="agent-catalog"),
    pytest.param(_registry, id="project-registry"),
    pytest.param(_retention, id="retention"),
    pytest.param(partial(_inbox, target_kind="body"), id="inbox-body"),
    pytest.param(partial(_inbox, target_kind="record"), id="inbox-record"),
])
def test_bounded_read_returns_old_copy_after_every_open_sees_replaced_inode(tmp_path: Path, monkeypatch, setup):
    with ExitStack() as stack:
        target, read, expected = setup(tmp_path, stack)
        identity = target.stat()
        real_fstat = os.fstat
        replaced = 0

        def fstat(fd):
            nonlocal replaced
            info = real_fstat(fd)
            if (info.st_dev, info.st_ino) != (identity.st_dev, identity.st_ino):
                return info
            replaced += 1
            values = list(info)
            values[3] = 0  # st_nlink: the open fd is valid, but the path was replaced.
            return os.stat_result(values, {
                "st_atime_ns": info.st_atime_ns, "st_mtime_ns": info.st_mtime_ns, "st_ctime_ns": info.st_ctime_ns,
            })

        # test-contract: race force every fstat of the target inode to see the rename window
        with monkeypatch.context() as patch:
            patch.setattr(session_files.os, "fstat", fstat)
            try:
                actual = read()
            except (OSError, ValueError) as exc:
                pytest.fail(f"present record was not read: {type(exc).__name__}: {exc}")
        assert actual == expected
        assert replaced >= 3
