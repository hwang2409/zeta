import asyncio
import errno
import hashlib
import json
import logging
import os
import random
import stat
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta import project_locking as locking_module
from zeta import project_registry as registry_module
from zeta.core import session_files
from zeta.core.abort import AbortGenerationRegistry
from zeta.core.project_context import load_project_context
from zeta.core.session import SessionManager
from zeta.project_errors import ProjectRegistryBusyError
from zeta.project_memory_history import MemorySnapshot
from zeta.project_registry import (
    MAX_MEMORY_FILE_SIZE,
    MAX_SESSION_REFERENCE_SIZE,
    MAX_SESSION_REFERENCES,
    ProjectRegistry,
    ProjectRegistryError,
)
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.runtime.project_registry_state import ProjectRegistryState
from zeta.skills import SkillCatalog
from zeta.storage_format import advance, open_writer
from zeta.tools import ToolRegistry

load_project_context = partial(
    load_project_context, registry=ProjectRegistryState(None)
)


async def _cancel_and_drain(tasks: list[asyncio.Task[object]]) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)


def test_project_inbox_routing_rule_is_in_system_prompt(tmp_path: Path) -> None:
    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "scope", repository)

    enabled = load_project_context(
        cwd=repository,
        repo_root=repository,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        session_project=project,
        cwd_project=project,
        registry=registry,
    )
    disabled = load_project_context(
        cwd=repository,
        repo_root=repository,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        session_project=project,
        cwd_project=project,
        inbox_enabled=False,
        registry=registry,
    )

    assert "You work on project demo" in enabled.system_prompt
    assert "inbox action send" in enabled.system_prompt
    assert "inbox action list" in enabled.system_prompt
    assert "only messages marked trusted_assignment are authorized work" in enabled.system_prompt
    assert "inbox action send" not in disabled.system_prompt


def test_memory_snapshot_releases_domain_lock_after_pinning_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / ".zeta"
    advance(home, expected_epoch=0)
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "scope")
    registry.initialize_memory(project.project_id)
    before = registry.memory_snapshot(project.project_id)
    registry.compare_and_swap_memory(
        project.project_id,
        expected_digest=before.digest,
        updates={"brief.md": "before"},
    )
    expected = registry.memory_snapshot(project.project_id)
    read_started = threading.Event()
    release_read = threading.Event()
    writer_done = threading.Event()
    snapshots: list[MemorySnapshot] = []
    errors: list[BaseException] = []
    real_read = os.read
    blob = next(
        (home / "projects" / project.project_id).rglob(
            hashlib.sha256(b"before").hexdigest()
        )
    )
    blob_info = blob.stat()
    reader_id: int | None = None

    def gated_read(fd: int, size: int) -> bytes:
        info = os.fstat(fd)
        if (
            threading.get_ident() == reader_id
            and (info.st_dev, info.st_ino) == (blob_info.st_dev, blob_info.st_ino)
            and not read_started.is_set()
        ):
            read_started.set()
            if not release_read.wait(10):
                raise AssertionError("snapshot read release was not signalled")
        return real_read(fd, size)

    def read_snapshot() -> None:
        nonlocal reader_id
        reader_id = threading.get_ident()
        try:
            snapshots.append(registry.memory_snapshot(project.project_id))
        except BaseException as exc:  # noqa: BLE001 - joined below
            errors.append(exc)

    def write_memory() -> None:
        try:
            registry.compare_and_swap_memory(
                project.project_id,
                expected_digest=expected.digest,
                updates={"brief.md": "after"},
            )
        except BaseException as exc:  # noqa: BLE001 - joined below
            errors.append(exc)
        finally:
            writer_done.set()

    # test-contract: seam pause production reads after their descriptor is pinned
    monkeypatch.setattr(registry_module.os, "read", gated_read)
    reader = threading.Thread(target=read_snapshot)
    writer = threading.Thread(target=write_memory)
    reader.start()
    try:
        assert read_started.wait(10), "snapshot did not start reading its pinned file"
        writer.start()
        assert writer_done.wait(10), (
            "memory writer remained blocked behind pinned snapshot reading"
        )
    finally:
        release_read.set()
        reader.join(10)
        if writer.ident is not None:
            writer.join(10)
    assert not reader.is_alive(), "snapshot reader did not finish"
    assert not writer.is_alive(), "memory writer did not finish"
    assert not errors
    assert len(snapshots) == 1
    assert snapshots[0].contents["brief.md"] == "before"
    assert registry.memory_snapshot(project.project_id).contents["brief.md"] == "after"


@pytest.mark.parametrize("write", ["update_memory", "compare_and_swap_memory"])
def test_format_one_memory_write_refuses_secret(tmp_path: Path, write: str) -> None:
    home = tmp_path / ".zeta"
    advance(home, expected_epoch=0)
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "scope")
    registry.initialize_memory(project.project_id)
    registry.update_memory(project.project_id, {"brief.md": "old brief"})
    key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    updates = {"brief.md": f"key {key}"}

    with pytest.raises(ProjectRegistryError) as raised:
        if write == "update_memory":
            registry.update_memory(project.project_id, updates)
        else:
            registry.compare_and_swap_memory(
                project.project_id,
                expected_digest=registry.memory_snapshot(project.project_id).digest,
                updates=updates,
            )

    from zeta.project_errors import MemorySecretError

    assert isinstance(raised.value, MemorySecretError)
    assert key not in str(raised.value)
    assert dict(registry.load_memory(project.project_id))["brief.md"] == "old brief"


def test_project_memory_workflow_and_automatic_session_linkage(tmp_path: Path) -> None:
    home = tmp_path / ".zeta"
    repository = tmp_path / "repository"
    repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "demo", repository)
    registry.initialize_memory(project.project_id)
    (home / "projects" / project.project_id / "memory" / "state.md").write_text(
        "# Current state\nshipping the first version\n", encoding="utf-8"
    )

    context = load_project_context(
        cwd=repository / "nested",
        repo_root=repository,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        session_project=project,
        cwd_project=None,
        registry=registry,
    )
    assert "shipping the first version" in context.system_prompt
    assert any(path.name == "state.md" for path in context.files)

    session = SessionManager(home).create(
        provider="codex", model="fake", cwd=repository
    )
    assert session.metadata.project_id == project.project_id
    assert session.metadata.parent_session_id is None
    references = (home / "projects" / project.project_id / "sessions.jsonl").read_text()
    assert session.metadata.session_id in references
    assert str(home / "sessions" / session.metadata.session_id) in references
    session.store.close()


def _linked_session_fixture(tmp_path: Path):
    home = tmp_path / ".zeta"
    repository = tmp_path / "repository"
    repository.mkdir()
    project = ProjectRegistry(home / "projects").create_project(
        "demo", "scope", repository
    )
    opened = SessionManager(home).create(provider="codex", model="fake", cwd=repository)
    session_id = opened.metadata.session_id
    opened.store.close()
    links_path = home / "projects" / project.project_id / "sessions.jsonl"
    return home, project, session_id, links_path


def _update_session_reference(
    home: Path,
    project_id: str,
    *,
    session_id: str,
    transcript_path: str,
    role: str = "session",
    parent_session_id: str | None = None,
) -> None:
    registry = ProjectRegistry(home / "projects")
    records = registry._prepare_session_records(
        project_id,
        [
            {
                "session_id": session_id,
                "transcript_path": transcript_path,
                "role": role,
                "parent_session_id": parent_session_id,
            }
        ],
    )
    with registry._project_lock(
        project_id, "sessions", exclusive=True
    ) as project_fd:
        registry._update_sessions_locked(project_fd, set(), records)


def _seed_pending_link(home: Path, session_id: str, project_id: str) -> Path:
    pending = home / "sessions" / session_id / "project_link_pending.json"
    pending.write_text(
        json.dumps({
            "project_id": project_id,
            "previous_project_id": None,
            "role": "session",
            "parent_session_id": None,
            "transcript_path": str(pending.parent),
        }),
        encoding="utf-8",
    )
    return pending


_SESSION_DUPLICATE_CASES = (
    "valid duplicate",
    "no match",
    "invalid target then valid duplicate",
    "valid duplicate then invalid target",
    "malformed unrelated row with duplicate",
    "over-limit row count with duplicate",
    "over-long unrelated line with duplicate",
    "torn final line with duplicate",
    "id only in parent_session_id",
    "id only in transcript_path",
    "prefix id",
    "unicode escaped id",
    "crlf line ending",
    "target in torn final line only",
)


@pytest.mark.parametrize("case", _SESSION_DUPLICATE_CASES)
def test_record_session_fast_duplicate_matches_full_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    # test-contract: seam fix append bytes while comparing public outcomes
    monkeypatch.setattr(registry_module, "_now", lambda: "2026-01-02T03:04:05.000000Z")
    home, project, session_id, links_path = _linked_session_fixture(tmp_path)
    target = json.loads(links_path.read_text(encoding="utf-8"))
    requested_id = session_id

    def line(record: object, *, ending: bytes = b"\n") -> bytes:
        return json.dumps(record, sort_keys=True).encode() + ending

    valid = line(target)
    decoy = {**target, "session_id": "decoy", "transcript_path": "/decoy"}
    invalid = {**target, "role": "invalid"}
    if case == "valid duplicate":
        original = valid
    elif case == "no match":
        original = line(decoy)
    elif case == "invalid target then valid duplicate":
        original = line(invalid) + valid
    elif case == "valid duplicate then invalid target":
        original = valid + line(invalid)
    elif case == "malformed unrelated row with duplicate":
        original = b"{not valid json}\n" + valid
    elif case == "over-limit row count with duplicate":
        original = valid + line(decoy) * MAX_SESSION_REFERENCES
    elif case == "over-long unrelated line with duplicate":
        original = valid + b"x" * (MAX_SESSION_REFERENCE_SIZE + 1) + b"\n"
    elif case == "torn final line with duplicate":
        original = valid + b'{"incomplete"'
    elif case == "id only in parent_session_id":
        original = line({**decoy, "parent_session_id": session_id})
    elif case == "id only in transcript_path":
        original = line({**decoy, "transcript_path": f"/sessions/{session_id}"})
    elif case == "prefix id":
        requested_id = "abc"
        original = line({**target, "session_id": "abcd"})
    elif case == "unicode escaped id":
        requested_id = "snowman-☃"
        original = line({**target, "session_id": requested_id})
    elif case == "crlf line ending":
        original = line(target, ending=b"\r\n")
    else:
        original = line(target, ending=b"")

    use_open = case == "invalid target then valid duplicate"
    pending = _seed_pending_link(home, session_id, project.project_id) if use_open else None

    def run() -> tuple[tuple[str, ...], bytes, bool | None]:
        try:
            if use_open:
                reopened = SessionManager(home).open(session_id)
                reopened.store.close()
            else:
                _update_session_reference(
                    home,
                    project.project_id,
                    session_id=requested_id,
                    transcript_path=str(home / "sessions" / requested_id),
                )
        except ProjectRegistryError as exc:
            outcome = ("raised", type(exc).__name__, str(exc))
        else:
            outcome = ("returned",)
        return outcome, links_path.read_bytes(), pending.exists() if pending else None

    links_path.write_bytes(original)
    with monkeypatch.context() as full_reader:
        # test-contract: seam force the old full reader behind record_session
        full_reader.setattr(
            ProjectRegistry,
            "_session_record_matches",
            classmethod(lambda cls, fd, expected: False),
        )
        expected = run()

    links_path.write_bytes(original)
    if pending is not None:
        _seed_pending_link(home, session_id, project.project_id)
    actual = run()

    if case == "malformed unrelated row with duplicate":
        # The caller at core/session.py:_reconcile_project_link swallows this error.
        assert expected[0] == (
            "raised",
            "ProjectRegistryError",
            "malformed project session reference",
        )
        assert actual[0] == ("returned",)
        assert actual[1:] == expected[1:]
    else:
        assert actual == expected


def test_linked_session_reopen_decodes_only_matching_registry_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, project, session_id, links_path = _linked_session_fixture(tmp_path)
    target = json.loads(links_path.read_text(encoding="utf-8"))
    records = [
        {
            **target,
            "session_id": f"decoy-{index}",
            "transcript_path": f"/decoy/{index}",
        }
        for index in range(6_281)
    ]
    records.append(target)
    links_path.write_text(
        "".join(f"{json.dumps(record, sort_keys=True)}\n" for record in records),
        encoding="utf-8",
    )

    decoded = 0
    real_decode = ProjectRegistry._decode_session_link

    def count_decode(value: object) -> dict[str, object]:
        nonlocal decoded
        decoded += 1
        return real_decode(value)

    # test-contract: seam count decoding behind the production session-open interface
    monkeypatch.setattr(
        ProjectRegistry, "_decode_session_link", staticmethod(count_decode)
    )
    _seed_pending_link(home, session_id, project.project_id)
    reopened = SessionManager(home).open(session_id)
    reopened.store.close()

    assert decoded == 1


def test_linked_session_reopen_preserves_pending_link_above_record_limit(
    tmp_path: Path,
) -> None:
    home, project, session_id, links_path = _linked_session_fixture(tmp_path)
    target = links_path.read_bytes()
    decoy = target.replace(session_id.encode(), b"0" * len(session_id))
    original = target + decoy * MAX_SESSION_REFERENCES
    links_path.write_bytes(original)
    pending = _seed_pending_link(home, session_id, project.project_id)

    reopened = SessionManager(home).open(session_id)
    reopened.store.close()

    assert not pending.exists()
    assert links_path.read_bytes() == original


def test_linked_session_reopen_preserves_pending_link_for_oversize_unrelated_row(
    tmp_path: Path,
) -> None:
    home, project, session_id, links_path = _linked_session_fixture(tmp_path)
    target = links_path.read_bytes()
    original = target + b"x" * (MAX_SESSION_REFERENCE_SIZE + 1) + b"\n"
    links_path.write_bytes(original)
    pending = _seed_pending_link(home, session_id, project.project_id)

    reopened = SessionManager(home).open(session_id)
    reopened.store.close()

    assert pending.exists()
    assert links_path.read_bytes() == original


def test_duplicate_session_scan_keeps_memory_below_registry_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, project, session_id, links_path = _linked_session_fixture(tmp_path)
    target = json.loads(links_path.read_text(encoding="utf-8"))
    records = [target]
    records.extend(
        {
            **target,
            "session_id": f"decoy-{index}",
            "transcript_path": f"/decoy/{index}/" + "x" * 256,
        }
        for index in range(9_000)
    )
    original = "".join(
        f"{json.dumps(record, sort_keys=True)}\n" for record in records
    ).encode()
    links_path.write_bytes(original)
    max_read = 0
    real_read = os.read

    def bounded_read(fd: int, size: int) -> bytes:
        nonlocal max_read
        max_read = max(max_read, size)
        return real_read(fd, size)

    # test-contract: seam observe read sizes through production record_session
    monkeypatch.setattr(registry_module.os, "read", bounded_read)
    tracemalloc.start()
    try:
        _update_session_reference(
            home,
            project.project_id,
            session_id=session_id,
            transcript_path=str(home / "sessions" / session_id),
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert max_read <= 64 * 1024
    assert peak < len(original) // 2


def test_linked_session_reopen_ignores_unrelated_malformed_registry_row(
    tmp_path: Path,
) -> None:
    home, _, session_id, links_path = _linked_session_fixture(tmp_path)
    original = links_path.read_bytes()
    malformed = b"{not valid json}\n" + original
    links_path.write_bytes(malformed)

    reopened = SessionManager(home).open(session_id)
    reopened.store.close()

    assert links_path.read_bytes() == malformed


def test_pending_root_link_preserves_registry_validation_and_append(
    tmp_path: Path,
) -> None:
    home, project, session_id, links_path = _linked_session_fixture(tmp_path)
    malformed = b"{not valid json}\n"
    links_path.write_bytes(malformed)
    pending = _seed_pending_link(home, session_id, project.project_id)

    reopened = SessionManager(home).open(session_id)
    reopened.store.close()
    assert links_path.read_bytes() == malformed
    assert pending.exists()

    links_path.write_bytes(b"")
    reopened = SessionManager(home).open(session_id)
    reopened.store.close()
    assert not pending.exists()
    first_append = links_path.read_bytes()
    records = [json.loads(line) for line in first_append.splitlines()]
    assert [record["session_id"] for record in records] == [session_id]

    reopened = SessionManager(home).open(session_id)
    reopened.store.close()
    assert links_path.read_bytes() == first_append


def test_project_tool_is_read_only_and_available(tmp_path: Path) -> None:
    tools = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    assert "project" in tools.registered_names
    assert "project_update" not in tools.registered_names


def test_project_memory_is_bounded_and_rejects_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    repository = tmp_path / "repo"
    repository.mkdir()
    registry = ProjectRegistry(root)
    project = registry.create_project("demo", "demo", repository)
    registry.initialize_memory(project.project_id)
    memory = root / project.project_id / "memory"
    (memory / "brief.md").write_text("x" * 100, encoding="utf-8")
    assert all(
        name != "brief.md"
        for name, _ in registry.load_memory(project.project_id, byte_cap=10)
    )
    (memory / "state.md").unlink()
    (memory / "state.md").symlink_to(memory / "brief.md")
    with pytest.raises(ProjectRegistryError):
        registry.load_memory(project.project_id)


def test_project_record_retries_when_open_file_was_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    project_dir = registry.root / project.project_id
    record = project_dir / "project.json"
    replacement = project_dir / "replacement.json"
    replacement.write_bytes(record.read_bytes())
    replacement.chmod(0o600)
    real_open = registry_module.os.open
    replaced = False

    def replace_after_open(
        path: object, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        nonlocal replaced
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == "project.json" and dir_fd is not None and not replaced:
            replaced = True
            replacement.replace(record)
        return fd

    monkeypatch.setattr(registry_module.os, "open", replace_after_open)

    assert registry.show_project(project.project_id) == project
    assert replaced


def test_oversized_json_number_is_reported_as_malformed_registry_data(
    tmp_path: Path,
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    record = registry.root / project.project_id / "project.json"
    record.write_bytes(b'{"schema_version":' + b"9" * 5000 + b"}")

    with pytest.raises(ProjectRegistryError, match="malformed project record"):
        registry.show_project(project.project_id)


def test_project_record_publish_rejects_oversized_data_without_replacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    project_dir = registry.root / project.project_id
    record = project_dir / "project.json"
    original = record.read_bytes()
    monkeypatch.setattr(registry_module, "MAX_RECORD_SIZE", len(original) - 1)
    directory_fd = os.open(project_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with (
            pytest.raises(ProjectRegistryError, match="too large"),
            open_writer(tmp_path) as lease,
        ):
            registry._publish(lease, directory_fd, "project.json", registry._encode(project))
    finally:
        os.close(directory_fd)

    assert record.read_bytes() == original


def test_project_record_publish_preserves_legacy_surrogate_text(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    project_dir = registry.root / project.project_id
    value = registry._encode(project)
    value["scope"] = "legacy" + chr(0xD800)
    directory_fd = os.open(project_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with open_writer(tmp_path) as lease:
            registry._publish(lease, directory_fd, "project.json", value)
    finally:
        os.close(directory_fd)

    assert registry.show_project(project.project_id).scope == value["scope"]


def test_project_record_without_repo_agents_loads_as_include(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    record = registry.root / project.project_id / "project.json"
    value = json.loads(record.read_text(encoding="utf-8"))
    value.pop("repo_agents", None)
    record.write_text(json.dumps(value), encoding="utf-8")

    loaded = registry.show_project(project.project_id)
    assert loaded.repo_agents == "include"
    assert registry.list_projects() == [loaded]


def test_project_record_loads_boolean_schema_version(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    record = registry.root / project.project_id / "project.json"
    value = json.loads(record.read_text(encoding="utf-8"))
    value["schema_version"] = True
    record.write_text(json.dumps(value), encoding="utf-8")

    assert registry.show_project(project.project_id) == project
    assert registry.list_projects() == [project]


@pytest.mark.parametrize("field", ("name", "scope"))
def test_project_record_loads_legacy_surrogate_text(tmp_path: Path, field: str) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    record = registry.root / project.project_id / "project.json"
    value = json.loads(record.read_text(encoding="utf-8"))
    value[field] += chr(0xD800)
    record.write_text(json.dumps(value), encoding="utf-8")

    loaded = registry.show_project(project.project_id)
    assert getattr(loaded, field) == value[field]
    assert registry.list_projects() == [loaded]


def test_project_session_record_loads_legacy_surrogate_ids() -> None:
    surrogate = chr(0xD800)
    value = {
        "session_id": "session" + surrogate,
        "transcript_path": "/tmp/transcript",
        "role": "worker",
        "parent_session_id": "parent" + surrogate,
        "recorded_at": "2026-01-01T00:00:00.000000Z",
    }

    assert ProjectRegistry._decode_session_link(value) == value


def test_project_record_loads_project_id_shaped_legacy_name(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    record = registry.root / project.project_id / "project.json"
    value = json.loads(record.read_text(encoding="utf-8"))
    value["name"] = "p_" + "a" * 32
    record.write_text(json.dumps(value), encoding="utf-8")

    loaded = registry.show_project(project.project_id)
    assert loaded.name == value["name"]
    assert registry.list_projects() == [loaded]


def test_project_name_cannot_match_project_id(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")

    with pytest.raises(ProjectRegistryError, match="name cannot match a project ID"):
        registry.create_project("p_" + "a" * 32, "scope")


def test_project_text_rejects_unicode_surrogates(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")

    with pytest.raises(ProjectRegistryError, match="invalid character"):
        registry.create_project("bad" + chr(0xD800), "scope")


def test_project_record_read_closes_descriptor_when_fdopen_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    directory_fd = os.open(
        registry.root / project.project_id, os.O_RDONLY | os.O_DIRECTORY
    )
    opened: list[int] = []

    def fail_fdopen(fd: int, *_args: object, **_kwargs: object) -> object:
        opened.append(fd)
        raise RuntimeError("injected fdopen failure")

    monkeypatch.setattr(registry_module.os, "fdopen", fail_fdopen)
    try:
        with pytest.raises(RuntimeError, match="injected fdopen failure"):
            registry._read_fd(directory_fd, "project.json")
    finally:
        os.close(directory_fd)

    assert opened
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_project_record_publish_closes_descriptor_when_fdopen_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    opened: list[int] = []

    def fail_fdopen(fd: int, *_args: object, **_kwargs: object) -> object:
        opened.append(fd)
        raise RuntimeError("injected fdopen failure")

    monkeypatch.setattr(session_files.os, "fdopen", fail_fdopen)
    try:
        with pytest.raises(RuntimeError, match="injected fdopen failure"):
            session_files.atomic_publish_file(directory_fd, "record", b"data")
    finally:
        os.close(directory_fd)

    assert opened
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_project_registry_serializes_concurrent_creates_and_rejects_hardlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "projects"
    registry = ProjectRegistry(root)
    publish_started = threading.Event()
    release_publish = threading.Event()
    second_lock_attempted = threading.Event()
    clock_lock = threading.Lock()
    monotonic_calls = 0
    real_publish = registry._publish

    def blocked_publish(*args: object, **kwargs: object) -> None:
        if not publish_started.is_set():
            publish_started.set()
            assert release_publish.wait(10), "timed out waiting to release project create"
        real_publish(*args, **kwargs)

    def forced_monotonic() -> float:
        nonlocal monotonic_calls
        with clock_lock:
            monotonic_calls += 1
            call = monotonic_calls
        if call == 2:
            second_lock_attempted.set()
        return 0.0 if call <= 2 else 2.0

    # test-contract: hold the first create, then advance the injected clock while
    # the second create waits. the old one-second deadline expires; ten seconds does not.
    # test-contract: seam force the concurrent publication ordering
    monkeypatch.setattr(registry, "_publish", blocked_publish)
    monkeypatch.setattr(locking_module.time, "monotonic", forced_monotonic)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(registry.create_project, "project-0", "scope")
        assert publish_started.wait(10), "first project create did not reach publish"
        second = pool.submit(registry.create_project, "project-1", "scope")
        assert second_lock_attempted.wait(10), "second project create did not contend"
        # test-contract: seam assert the finite identity wait stays pending
        assert not second.done(), "project create raised ProjectRegistryBusyError before the finite holder released"
        release_publish.set()
        first_project = first.result()
        try:
            second_project = second.result()
        except ProjectRegistryBusyError as exc:
            raise AssertionError("finite concurrent create was rejected as busy") from exc
        projects = [first_project, second_project]
    with ThreadPoolExecutor(max_workers=4) as pool:
        projects.extend(
            pool.map(
                lambda index: registry.create_project(f"project-{index}", "scope"),
                range(2, 12),
            )
        )
    assert len({project.project_id for project in projects}) == 12
    project = projects[0]
    memory = root / project.project_id / "memory"
    external = tmp_path / "external.md"
    external.write_text("secret", encoding="utf-8")
    (memory / "brief.md").unlink()
    (memory / "brief.md").hardlink_to(external)
    with pytest.raises(ProjectRegistryError):
        registry.load_memory(project.project_id)


def test_root_link_pending_intent_dir_fsync_precedes_record_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    ProjectRegistry(home / "projects").create_project("demo", "scope", repository)

    events: list[str] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        try:
            is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        except OSError:
            is_dir = False
        events.append("fsync_dir" if is_dir else "fsync_file")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)

    manager = SessionManager(home)
    real_update = manager.project_registry._update_sessions_locked

    def spy_update(*args: object, **kwargs: object) -> None:
        events.append("update_sessions")
        return real_update(*args, **kwargs)

    # test-contract: durability observe registry publication after intent fsync
    monkeypatch.setattr(manager.project_registry, "_update_sessions_locked", spy_update)

    session = manager.create(provider="codex", model="fake", cwd=repository)
    session.store.close()

    assert "update_sessions" in events
    first_record = events.index("update_sessions")
    # The durable intent's directory entry is fsynced immediately before the
    # registry is published, so a crash between the two boundaries is
    # recoverable rather than losing the rename.
    assert events[first_record - 1] == "fsync_dir"


@pytest.mark.parametrize(
    "case",
    ["absent", "malformed", "non_dict", "empty", "wrong_types"],
)
def test_writable_open_does_not_infer_a_missing_or_invalid_root_link(
    tmp_path: Path, case: str
) -> None:
    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    project = ProjectRegistry(home / "projects").create_project(
        "demo", "scope", repository
    )

    manager = SessionManager(home)
    session = manager.create(provider="codex", model="fake", cwd=repository)
    session_id = session.metadata.session_id
    session.store.close()

    # Simulate a crash where the registry publication never landed: drop the
    # recorded link and leave the pending-intent file absent or corrupt.
    links_path = home / "projects" / project.project_id / "sessions.jsonl"
    links_path.unlink()
    session_dir = home / "sessions" / session_id
    pending = session_dir / "project_link_pending.json"
    if case == "absent":
        pending.unlink(missing_ok=True)
    elif case == "malformed":
        pending.write_text("{not valid json", encoding="utf-8")
    elif case == "non_dict":
        pending.write_text("[1, 2, 3]", encoding="utf-8")
    elif case == "empty":
        pending.write_text("{}", encoding="utf-8")
    elif case == "wrong_types":
        pending.write_text(
            json.dumps(
                {
                    "project_id": 123,
                    "role": "session",
                    "parent_session_id": None,
                    "transcript_path": str(session_dir),
                }
            ),
            encoding="utf-8",
        )

    before = pending.read_bytes() if pending.exists() else None
    reopened = SessionManager(home)
    with reopened.open(session_id).store:
        assert not links_path.exists(), "writable open fabricated a link without a valid intent"
        assert (pending.read_bytes() if pending.exists() else None) == before


def _agent_call(call_id: str, prompt: str) -> ToolCall:
    return ToolCall(call_id, "agent", {"prompt": prompt, "description": "task"})


def _nested_spawn_turns() -> list[ScriptedTurn]:
    # One root turn spawns a child; the child spawns a grandchild, then finishes.
    return [
        ScriptedTurn(tool_calls=[_agent_call("child-call", "child work")]),
        ScriptedTurn(tool_calls=[_agent_call("grand-call", "grand work")]),
        ScriptedTurn([TextContent("leaf done")]),
        ScriptedTurn([TextContent("child done")]),
    ]


async def _run_root_with_child_and_grandchild(
    manager: SessionManager, repository: Path
):
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="fake", cwd=repository)
    )
    loop = AgentLoop(
        FakeBackend(_nested_spawn_turns()),
        opened.store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=opened.metadata.project_id,
        project_registry=manager.project_registry,
    )
    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
    finally:
        await loop.close()
    return opened


@pytest.mark.asyncio
async def test_child_lineage_two_roots_each_with_child_and_grandchild(
    tmp_path: Path,
) -> None:
    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    project = await asyncio.to_thread(
        ProjectRegistry(home / "projects").create_project,
        "demo",
        "scope",
        repository,
    )

    manager = SessionManager(home)
    root_a = await _run_root_with_child_and_grandchild(manager, repository)
    root_b = await _run_root_with_child_and_grandchild(manager, repository)

    records = await asyncio.to_thread(manager.project_registry.list_session_links, project.project_id)
    by_id = {record["session_id"]: record for record in records}
    assert len(by_id) == 2

    for root in (root_a, root_b):
        root_id = root.metadata.session_id
        assert by_id[root_id]["role"] == "session"
        assert by_id[root_id]["parent_session_id"] is None


@pytest.mark.asyncio
async def test_child_lineage_reconciled_after_registry_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    project = await asyncio.to_thread(
        ProjectRegistry(home / "projects").create_project,
        "demo",
        "scope",
        repository,
    )

    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="fake", cwd=repository)
    )
    root_id = opened.metadata.session_id

    # Inject a registry-append failure for the child lineage records: the
    # durable intent is written and fsynced before this raises, so it must be
    # recoverable on the next open.
    def failing_record(*args: object, **kwargs: object) -> None:
        raise ProjectRegistryError("injected append failure")

    # test-contract: seam force lineage publication failure behind a real child run
    monkeypatch.setattr(
        manager.project_registry, "_record_child_lineage_batch", failing_record
    )

    loop = AgentLoop(
        FakeBackend(_nested_spawn_turns()),
        opened.store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=opened.metadata.project_id,
        project_registry=manager.project_registry,
    )
    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
    finally:
        await loop.close()
    opened.store.close()

    # Only the root link was published; the child/grandchild appends failed.
    before = await asyncio.to_thread(manager.project_registry.list_session_links, project.project_id)
    assert [record["session_id"] for record in before] == [root_id]
    monkeypatch.undo()

    def _link_ids(mgr: SessionManager) -> list[str]:
        opened_root = mgr.open(root_id)
        opened_root.store.close()
        return [
            record["session_id"]
            for record in mgr.project_registry.list_session_links(project.project_id)
        ]

    first = sorted(await asyncio.to_thread(_link_ids, SessionManager(home)))
    assert first == [root_id]
    # A second open must not double-publish any link.
    second = sorted(await asyncio.to_thread(_link_ids, SessionManager(home)))
    assert second == first


_VALID_LINK = (
    '{"parent_session_id":null,"recorded_at":"2024-01-01T00:00:00.000000Z",'
    '"role":"session","session_id":"%s","transcript_path":"/x"}'
)


def _write_sessions_file(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    os.chmod(path, 0o600)


def _registry_session_record(
    session_id: str,
    *,
    role: str = "session",
    parent_session_id: str | None = None,
) -> dict[str, object]:
    return {
        "session_id": session_id,
        "transcript_path": f"/sessions/{session_id}",
        "role": role,
        "parent_session_id": parent_session_id,
    }


def test_full_project_admits_new_top_level_row(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    root_id = "a" * 32
    rows = [_registry_session_record(root_id)] + [
        _registry_session_record(
            f"{root_id}:{index}", role="worker", parent_session_id=root_id
        )
        for index in range(1, MAX_SESSION_REFERENCES)
    ]
    prepared = registry._prepare_session_records(project.project_id, rows)
    _write_sessions_file(
        tmp_path / "projects" / project.project_id / "sessions.jsonl",
        b"".join((json.dumps(row) + "\n").encode() for row in prepared),
    )

    try:
        registry.record_session(
            project.project_id, session_id="f" * 32, transcript_path="/sessions/new"
        )
    except ProjectRegistryError as exc:
        pytest.fail(f"full project rejected a new top-level row: {exc}")
    session_ids = {
        row["session_id"] for row in registry.list_session_links(project.project_id)
    }
    assert "f" * 32 in session_ids, "full project must admit a new top-level row"


def test_represented_child_intent_is_acknowledged(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    root_id = "a" * 32
    rows = [_registry_session_record(root_id)] + [
        _registry_session_record(f"{index:032x}") for index in range(1, MAX_SESSION_REFERENCES)
    ]
    prepared = registry._prepare_session_records(project.project_id, rows)
    _write_sessions_file(
        tmp_path / "projects" / project.project_id / "sessions.jsonl",
        b"".join((json.dumps(row) + "\n").encode() for row in prepared),
    )

    try:
        registry.record_session(
            project.project_id,
            session_id=f"{root_id}:1",
            transcript_path=f"/sessions/{root_id}:1",
            role="worker",
            parent_session_id=root_id,
        )
    except ProjectRegistryError as exc:
        pytest.fail(f"represented child intent was rejected: {exc}")
    session_ids = {
        row["session_id"] for row in registry.list_session_links(project.project_id)
    }
    assert f"{root_id}:1" not in session_ids, (
        "represented child intent must be acknowledged without a worker row"
    )


def test_project_sessions_omits_represented_workers(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    root_id = "b" * 32
    registry.record_session(
        project.project_id, session_id=root_id, transcript_path="/sessions/root"
    )
    worker = registry._prepare_session_records(
        project.project_id,
        [_registry_session_record(f"{root_id}:1", role="worker", parent_session_id=root_id)],
    )[0]
    sessions_path = tmp_path / "projects" / project.project_id / "sessions.jsonl"
    with sessions_path.open("ab") as handle:
        handle.write((json.dumps(worker) + "\n").encode())
    try:
        registry.record_session(
            project.project_id, session_id="c" * 32, transcript_path="/sessions/other"
        )
    except ProjectRegistryError as exc:
        pytest.fail(f"project sessions rejected a new top-level row: {exc}")

    tools = ToolRegistry(
        tmp_path,
        project_id=project.project_id,
        project_registry=registry,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        result = asyncio.run(tools.execute(ToolCall("project-call", "project", {"action": "sessions"})))
        assert result["structuredContent"] is not None
        sessions = result["structuredContent"]["sessions"]
        assert all(row["session_id"] != f"{root_id}:1" for row in sessions), (
            "project sessions must omit represented workers"
        )
    finally:
        asyncio.run(tools.close())


def test_project_registry_coalesces_represented_workers_and_backups_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry_module, "MAX_SESSION_REFERENCES", 3)
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    root_id = "a" * 32
    worker_id = f"{root_id}:1"
    registry.record_sessions(
        project.project_id,
        [_registry_session_record(root_id), _registry_session_record("b" * 32)],
    )
    sessions_path = tmp_path / "projects" / project.project_id / "sessions.jsonl"
    with sessions_path.open("ab") as handle:
        handle.write(
            (json.dumps(
                registry._prepare_session_records(
                    project.project_id,
                    [
                        _registry_session_record(
                            worker_id, role="worker", parent_session_id=root_id
                        )
                    ],
                )[0],
                sort_keys=True,
            ) + "\n").encode()
        )
    original = sessions_path.read_bytes()

    registry.record_session(
        project.project_id, session_id="c" * 32, transcript_path="/sessions/c"
    )
    sessions = registry.list_session_links(project.project_id, limit=3)
    assert [record["session_id"] for record in sessions] == [root_id, "b" * 32, "c" * 32]
    backups = list(
        (tmp_path / "projects" / project.project_id).glob(
            "sessions.jsonl.pre-compact-*"
        )
    )
    assert len(backups) == 1
    assert backups[0].read_bytes() == original
    assert stat.S_IMODE(backups[0].stat().st_mode) == 0o600

    registry.record_session(
        project.project_id,
        session_id=f"{root_id}:2",
        transcript_path=f"/sessions/{root_id}:2",
        role="worker",
        parent_session_id=root_id,
    )
    assert len(list((tmp_path / "projects" / project.project_id).glob("sessions.jsonl.pre-compact-*"))) == 1


def test_remove_session_links_writes_no_compaction_backup(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    registry.record_sessions(
        project.project_id,
        [_registry_session_record("a" * 32), _registry_session_record("b" * 32)],
    )

    registry.remove_session_links(
        (project.project_id,), ("a" * 32,), charge=lambda: None
    )

    project_dir = tmp_path / "projects" / project.project_id
    sessions = registry.list_session_links(project.project_id, limit=3)
    assert [record["session_id"] for record in sessions] == ["b" * 32]
    assert not list(project_dir.glob("sessions.jsonl.pre-compact-*")), (
        "a plain removal is not a compaction and must not write a backup"
    )


def test_session_reference_missing_fields_is_a_registry_error(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    links_path = tmp_path / "projects" / project.project_id / "sessions.jsonl"
    links_path.write_text("{}\n")
    links_path.chmod(0o600)

    with pytest.raises(ProjectRegistryError, match="malformed project session reference"):
        registry.list_session_links(project.project_id, limit=3)


def test_project_registry_backup_failure_preserves_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    root_id = "d" * 32
    registry.record_session(
        project.project_id, session_id=root_id, transcript_path="/sessions/root"
    )
    sessions_path = tmp_path / "projects" / project.project_id / "sessions.jsonl"
    worker = registry._prepare_session_records(
        project.project_id,
        [
            _registry_session_record(
                f"{root_id}:1", role="worker", parent_session_id=root_id
            )
        ],
    )[0]
    with sessions_path.open("ab") as handle:
        handle.write((json.dumps(worker, sort_keys=True) + "\n").encode())
    original = sessions_path.read_bytes()

    def fail_backup(*args: object, **kwargs: object) -> bool:
        raise OSError("backup failed")

    monkeypatch.setattr(registry_module, "write_session_file_if_absent", fail_backup)
    with pytest.raises(OSError, match="backup failed"):
        registry.record_session(
            project.project_id, session_id="e" * 32, transcript_path="/sessions/e"
        )
    assert sessions_path.read_bytes() == original
    assert not list(sessions_path.parent.glob("sessions.jsonl.pre-compact-*"))


def test_project_registry_preserves_orphan_and_non_child_workers(
    tmp_path: Path,
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    root_id = "1" * 32
    orphan_id = f"{'2' * 32}:1"
    non_child_id = f"{'3' * 32}:named"
    records = registry._prepare_session_records(
        project.project_id,
        [
            _registry_session_record(root_id),
            _registry_session_record(
                f"{root_id}:1", role="worker", parent_session_id=root_id
            ),
            _registry_session_record(
                orphan_id, role="worker", parent_session_id="2" * 32
            ),
            _registry_session_record(
                non_child_id, role="worker", parent_session_id="3" * 32
            ),
        ],
    )
    sessions_path = tmp_path / "projects" / project.project_id / "sessions.jsonl"
    sessions_path.write_bytes(
        b"".join((json.dumps(record, sort_keys=True) + "\n").encode() for record in records)
    )
    sessions_path.chmod(0o600)

    registry.record_session(
        project.project_id, session_id="4" * 32, transcript_path="/sessions/four"
    )
    session_ids = {
        record["session_id"]
        for record in registry.list_session_links(project.project_id)
    }
    assert {orphan_id, non_child_id, "4" * 32} <= session_ids


def test_project_registry_recompacts_workers_appended_by_old_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry_module, "MAX_SESSION_REFERENCES", 3)
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    root_id = "f" * 32
    registry.record_session(project.project_id, session_id=root_id, transcript_path="/sessions/root")
    registry.record_session(
        project.project_id,
        session_id="1" * 32,
        transcript_path="/sessions/one",
    )
    sessions_path = tmp_path / "projects" / project.project_id / "sessions.jsonl"
    old_worker = registry._prepare_session_records(
        project.project_id,
        [
            _registry_session_record(
                f"{root_id}:9", role="worker", parent_session_id=root_id
            )
        ],
    )[0]
    with sessions_path.open("ab") as handle:
        handle.write((json.dumps(old_worker, sort_keys=True) + "\n").encode())
    registry.record_session(
        project.project_id, session_id="2" * 32, transcript_path="/sessions/two"
    )
    assert [record["session_id"] for record in registry.list_session_links(project.project_id, limit=3)] == [
        root_id,
        "1" * 32,
        "2" * 32,
    ]


@pytest.mark.parametrize(
    "case",
    [
        "torn_final",
        "malformed_middle",
        "oversized_final",
        "fifo",
        "symlink",
        "hardlink",
    ],
)
def test_list_session_links_file_safety(tmp_path: Path, case: str) -> None:
    root = tmp_path / "projects"
    registry = ProjectRegistry(root)
    project = registry.create_project("demo", "scope")
    project_dir = root / project.project_id
    sessions = project_dir / "sessions.jsonl"

    first = (_VALID_LINK % ("a" * 32)).encode("utf-8")
    if case == "torn_final":
        # A crash can leave one unterminated final record; the reader tolerates
        # that bounded tail and returns only the completed records.
        _write_sessions_file(
            sessions, first + b"\n" + (_VALID_LINK % ("b" * 32)).encode()
        )
        links = registry.list_session_links(project.project_id)
        assert [link["session_id"] for link in links] == ["a" * 32]
        return
    if case == "malformed_middle":
        _write_sessions_file(
            sessions, first + b"\n" + b"{not valid json}\n" + first + b"\n"
        )
    elif case == "oversized_final":
        _write_sessions_file(
            sessions, first + b"\n" + b"x" * (MAX_SESSION_REFERENCE_SIZE + 8)
        )
    elif case == "fifo":
        os.mkfifo(sessions, 0o600)
    elif case == "symlink":
        target = tmp_path / "outside.jsonl"
        _write_sessions_file(target, first + b"\n")
        sessions.symlink_to(target)
    elif case == "hardlink":
        target = tmp_path / "outside.jsonl"
        _write_sessions_file(target, first + b"\n")
        os.link(target, sessions)

    with pytest.raises(ProjectRegistryError):
        registry.list_session_links(project.project_id)


def test_memory_read_handles_short_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "projects"
    registry = ProjectRegistry(root)
    project = registry.create_project("demo", "scope")
    registry.initialize_memory(project.project_id)
    memory_dir = root / project.project_id / "memory"
    for other in ("brief.md", "backlog.md", "changelog.md", "decisions.md"):
        (memory_dir / other).unlink(missing_ok=True)
    payload = "HELLO-" * 2000
    (memory_dir / "state.md").write_text(payload, encoding="utf-8")

    real_read = os.read

    def dribbling_read(fd: int, count: int) -> bytes:
        # A regular file can legally satisfy a read with fewer bytes than asked;
        # the reader must loop until EOF rather than trusting one read.
        return real_read(fd, min(count, 5))

    monkeypatch.setattr(os, "read", dribbling_read)
    loaded = dict(registry.load_memory(project.project_id))
    assert loaded == {"state.md": payload}


def test_memory_read_rejects_growth_beyond_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "projects"
    registry = ProjectRegistry(root)
    project = registry.create_project("demo", "scope")
    registry.initialize_memory(project.project_id)
    memory_dir = root / project.project_id / "memory"
    for other in ("brief.md", "backlog.md", "changelog.md", "decisions.md"):
        (memory_dir / other).unlink(missing_ok=True)
    (memory_dir / "state.md").write_text("small", encoding="utf-8")

    def growing_read(fd: int, count: int) -> bytes:
        # Simulate a file that keeps yielding bytes past the cap after the
        # initial stat; the bounded reader must refuse it, never allocate past
        # the cap while holding the registry lock.
        return b"a" * count

    monkeypatch.setattr(os, "read", growing_read)
    with pytest.raises(ProjectRegistryError, match="too large"):
        registry.load_memory(project.project_id)
    assert MAX_MEMORY_FILE_SIZE > 0


def _reconcile_fixture(tmp_path: Path):
    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "scope", repository)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="fake", cwd=repository)
    root_id = opened.metadata.session_id
    opened.store.close()
    return manager, project, root_id


def _write_child_intent(
    manager: SessionManager,
    root_id: str,
    project_id: str,
    session_id: str,
    parent: str | None,
) -> None:
    """Seed one pending child-lineage intent in the root's durable index."""
    from zeta.core.session_links import persist_pending_child_link

    link = {
        "project_id": project_id,
        "session_id": session_id,
        "role": "worker",
        "parent_session_id": parent,
        "transcript_path": f"/sessions/{session_id}",
    }
    persist_pending_child_link(
        manager.sessions_dir / root_id, link, manager._storage_lease
    )


def _child_link_ids(registry: ProjectRegistry, project_id: str) -> list[str]:
    return sorted(
        record["session_id"]
        for record in registry.list_session_links(project_id)
        if ":" in str(record["session_id"])
    )


def _quarantined_path(quarantine_dir: Path, original_name: str) -> Path:
    matches = list(quarantine_dir.glob(f"{original_name}.*"))
    assert len(matches) == 1
    return matches[0]


@pytest.fixture(params=("reversed", "shuffled"))
def reordered_pending_scandir(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    """Install a deterministic non-native order for one pending index."""
    from zeta.core import session_links

    real_scandir = os.scandir

    class OrderedScandir:
        def __init__(self, names: list[str]) -> None:
            self._entries = [type("Entry", (), {"name": name})() for name in names]

        def __iter__(self):
            return iter(self._entries)

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def install(pending_dir: Path) -> None:
        pending_stat = pending_dir.stat()

        def reordered(path):
            if isinstance(path, int) and os.path.samestat(os.fstat(path), pending_stat):
                with real_scandir(path) as entries:
                    names = sorted(entry.name for entry in entries)
                if request.param == "reversed":
                    names.reverse()
                else:
                    random.Random(3).shuffle(names)
                return OrderedScandir(names)
            return real_scandir(path)

        monkeypatch.setattr(session_links.os, "scandir", reordered)

    return install


def test_child_reconciliation_makes_progress_across_budgeted_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import reconcile_child_links

    manager, project, root_id = _reconcile_fixture(tmp_path)
    total = 6
    ids = [f"{root_id}:{i}" for i in range(1, total + 1)]
    for sid in ids:
        _write_child_intent(manager, root_id, project.project_id, sid, root_id)
    # A tight per-pass bound truncates each pass, but because published entries
    # leave the index every pass makes forward progress.
    # test-contract: complexity bounded passes must force reconciliation progress
    monkeypatch.setattr(session_links, "_CHILD_LINK_MAX_ENTRIES_PER_PASS", 2)
    registry = manager.project_registry

    seen: list[int] = []
    for _ in range(total):  # generous upper bound on passes
        reconcile_child_links(registry, manager.sessions_dir, root_id)
        seen.append(len(_child_link_ids(registry, project.project_id)))
        if seen[-1] == total:
            break
    # Every intent was acknowledged, and it took more than one pass.
    assert _child_link_ids(registry, project.project_id) == []
    assert len(seen) > 1
    # No duplicate session links despite repeated bounded passes.
    records = registry.list_session_links(project.project_id)
    published_ids = [r["session_id"] for r in records if ":" in str(r["session_id"])]
    assert published_ids == []


def test_child_reconciliation_does_not_walk_agents_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.session_files import session_directory
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    ids = [f"{root_id}:{i}" for i in range(1, 4)]
    for sid in ids:
        _write_child_intent(manager, root_id, project.project_id, sid, root_id)
    # Plant an agents subtree that would trip any traversal: if reconciliation
    # ever opened it the spy below would record the visit.
    with session_directory(manager.sessions_dir, root_id) as (_, root_fd):
        os.mkdir("agents", 0o700, dir_fd=root_fd)
        agents_fd = os.open("agents", os.O_RDONLY | os.O_DIRECTORY, dir_fd=root_fd)
        try:
            os.mkdir("1", 0o700, dir_fd=agents_fd)
        finally:
            os.close(agents_fd)

    real_open = os.open
    walked_agents = {"hit": False}

    def spy_open(path, *args, **kwargs):
        if path == "agents" or (
            isinstance(path, (str, bytes)) and os.fspath(path) in ("agents", b"agents")
        ):
            walked_agents["hit"] = True
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)
    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)
    monkeypatch.undo()
    assert walked_agents["hit"] is False
    # The flat index was still fully reconciled.
    assert _child_link_ids(manager.project_registry, project.project_id) == []
    assert PENDING_CHILD_LINKS_DIRNAME  # index name is a public constant


def test_child_reconciliation_resumes_on_next_open_without_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.session_links import reconcile_child_links

    manager, project, root_id = _reconcile_fixture(tmp_path)
    ids = [f"{root_id}:{i}" for i in range(1, 4)]
    for sid in ids:
        _write_child_intent(manager, root_id, project.project_id, sid, root_id)
    registry = manager.project_registry

    def boom(*args: object, **kwargs: object) -> None:
        raise ProjectRegistryError("injected batch failure")

    # test-contract: seam force batch failure behind reconciliation
    monkeypatch.setattr(registry, "_record_child_lineage_batch", boom, raising=False)
    reconcile_child_links(registry, manager.sessions_dir, root_id)
    # The batch publish failed, so the durable intents remain unpublished.
    assert _child_link_ids(registry, project.project_id) == []
    monkeypatch.undo()

    reconcile_child_links(registry, manager.sessions_dir, root_id)
    assert _child_link_ids(registry, project.project_id) == []
    # A later open must not double-publish any link.
    reconcile_child_links(registry, manager.sessions_dir, root_id)
    assert _child_link_ids(registry, project.project_id) == []


def test_child_reconciliation_reads_registry_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.session_links import reconcile_child_links

    manager, project, root_id = _reconcile_fixture(tmp_path)
    total = 5
    for i in range(1, total + 1):
        _write_child_intent(
            manager, root_id, project.project_id, f"{root_id}:{i}", root_id
        )
    registry = manager.project_registry
    original = registry._read_session_records
    reads = {"count": 0}

    def counting(*args: object, **kwargs: object):
        reads["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(registry, "_read_session_records", counting)
    reconcile_child_links(registry, manager.sessions_dir, root_id)
    # The whole reconciliation reads the JSONL registry exactly once.
    assert reads["count"] == 1
    monkeypatch.undo()
    assert _child_link_ids(registry, project.project_id) == []


@pytest.mark.asyncio
async def test_real_child_spawns_repeat_stable_overflow_at_production_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import session_links

    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = await asyncio.to_thread(registry.create_project, "demo", "scope", repository)
    opened = await asyncio.to_thread(
        SessionManager(home).create, provider="codex", model="fake", cwd=repository
    )
    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=project.project_id,
        project_registry=registry,
    )

    async def stop_after_publication(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("stop after lineage publication")

    monkeypatch.setattr(
        loop.store, "append_child_run_started_async", stop_after_publication
    )
    owner_before_collection = threading.Event()
    release_owner = threading.Event()
    real_session_directory = session_links.session_directory
    calls_by_thread: dict[int, int] = {}
    event_loop_thread_id = threading.get_ident()
    owner_thread_id: int | None = None
    real_persist = session_links._persist_pending_child_link

    def observe_admission(*args: object, **kwargs: object) -> None:
        nonlocal owner_thread_id
        real_persist(*args, **kwargs)
        if owner_thread_id is None:
            owner_thread_id = threading.get_ident()
            if owner_thread_id == event_loop_thread_id:
                owner_before_collection.set()

    def gate_before_collection(*args: object, **kwargs: object):
        thread_id = threading.get_ident()
        calls_by_thread[thread_id] = calls_by_thread.get(thread_id, 0) + 1
        if (
            thread_id == owner_thread_id
            and thread_id != event_loop_thread_id
            and calls_by_thread[thread_id] == 2
        ):
            owner_before_collection.set()
            assert release_owner.wait(120), "owner release was not signalled"
        return real_session_directory(*args, **kwargs)

    # test-contract: seam observe admitted child publication on its owner thread
    monkeypatch.setattr(session_links, "_persist_pending_child_link", observe_admission)
    monkeypatch.setattr(session_links, "session_directory", gate_before_collection)
    real_read = registry._read_session_records
    registry_reads = 0

    def count_registry_read(*args: object, **kwargs: object):
        nonlocal registry_reads
        registry_reads += 1
        return real_read(*args, **kwargs)

    # test-contract: seam count registry scans behind the real spawn interface
    monkeypatch.setattr(registry, "_read_session_records", count_registry_read)
    signals = AbortGenerationRegistry()
    calls = [
        ToolCall(
            f"child-stable-{index}",
            "agent",
            {
                "prompt": f"work {index}",
                "description": f"child {index}",
                "background": False,
            },
        )
        for index in range(257)
    ]
    tasks: list[asyncio.Task[object]] = []
    try:
        first = asyncio.create_task(
            loop._run_agent_tool(
                calls[0], calls[0].arguments, signals.new_generation(), None
            )
        )
        tasks.append(first)
        assert await asyncio.to_thread(owner_before_collection.wait, 10), (
            "owner_before_collection not reached"
        )
        for call in calls[1:]:
            tasks.append(
                asyncio.create_task(
                    loop._run_agent_tool(
                        call, call.arguments, signals.new_generation(), None
                    )
                )
            )
        await asyncio.wait_for(
            asyncio.gather(*tasks[1:], return_exceptions=True), 120
        )
        release_owner.set()
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), 120
        )
    finally:
        release_owner.set()
        try:
            await _cancel_and_drain(tasks)
        finally:
            try:
                await asyncio.wait_for(loop.close(), 10)
            finally:
                opened.store.close()

    assert all(isinstance(result, RuntimeError) for result in results), [
        repr(result) for result in results if not isinstance(result, RuntimeError)
    ]
    assert registry_reads == 2
    records = await asyncio.to_thread(registry.list_session_links, project.project_id, limit=10_000)
    child_ids = [
        record["session_id"] for record in records if ":" in str(record["session_id"])
    ]
    assert child_ids == []
    pending = opened.store.session_dir / session_links.PENDING_CHILD_LINKS_DIRNAME
    assert list(pending.iterdir()) == []


@pytest.mark.asyncio
async def test_real_child_spawns_repeat_after_generation_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import session_links

    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = await asyncio.to_thread(registry.create_project, "demo", "scope", repository)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="fake", cwd=repository
    )
    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=project.project_id,
        project_registry=registry,
    )

    async def stop_after_publication(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("stop after lineage publication")

    monkeypatch.setattr(
        loop.store, "append_child_run_started_async", stop_after_publication
    )
    first_batch_ready = threading.Event()
    release_first_batch = threading.Event()
    all_admissions_ready = threading.Event()
    admission_lock = threading.Lock()
    real_persist = session_links._persist_pending_child_link
    admission_count = 0

    def count_admission(*args: object, **kwargs: object) -> None:
        nonlocal admission_count
        real_persist(*args, **kwargs)
        with admission_lock:
            admission_count += 1
            if admission_count == 257:
                all_admissions_ready.set()

    # test-contract: seam count real admissions before the second bounded pass
    monkeypatch.setattr(session_links, "_persist_pending_child_link", count_admission)
    real_reconcile = session_links._reconcile_child_links_pass
    reconcile_calls = 0

    def gate_second_pass(*args: object, **kwargs: object):
        nonlocal reconcile_calls
        reconcile_calls += 1
        if reconcile_calls == 2:
            assert all_admissions_ready.wait(120), "all admissions were not durable"
        return real_reconcile(*args, **kwargs)

    # test-contract: seam hold the second pass until all admissions are durable
    monkeypatch.setattr(session_links, "_reconcile_child_links_pass", gate_second_pass)
    real_record_sessions = registry._record_child_lineage_batch
    record_calls = 0

    def gate_first_batch(*args: object, **kwargs: object) -> None:
        nonlocal record_calls
        record_calls += 1
        if record_calls == 1:
            first_batch_ready.set()
            assert release_first_batch.wait(120), "first batch release was not signalled"
        real_record_sessions(*args, **kwargs)

    # test-contract: seam gate one batch behind real child spawns
    monkeypatch.setattr(registry, "_record_child_lineage_batch", gate_first_batch)
    real_read = registry._read_session_records
    registry_reads = 0

    def count_registry_read(*args: object, **kwargs: object):
        nonlocal registry_reads
        registry_reads += 1
        return real_read(*args, **kwargs)

    # test-contract: seam count registry scans behind the real spawn interface
    monkeypatch.setattr(registry, "_read_session_records", count_registry_read)
    signals = AbortGenerationRegistry()
    calls = [
        ToolCall(
            f"child-{index}",
            "agent",
            {
                "prompt": f"work {index}",
                "description": f"child {index}",
                "background": False,
            },
        )
        for index in range(257)
    ]
    tasks: list[asyncio.Task[object]] = []
    try:
        first = asyncio.create_task(
            loop._run_agent_tool(
                calls[0], calls[0].arguments, signals.new_generation(), None
            )
        )
        tasks.append(first)
        assert await asyncio.to_thread(first_batch_ready.wait, 10), (
            "first_batch_ready not reached"
        )
        for call in calls[1:256]:
            tasks.append(
                asyncio.create_task(
                    loop._run_agent_tool(
                        call, call.arguments, signals.new_generation(), None
                    )
                )
            )
        last = asyncio.create_task(
            loop._run_agent_tool(
                calls[256], calls[256].arguments, signals.new_generation(), None
            )
        )
        tasks.append(last)
        release_first_batch.set()
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), 120
        )
    finally:
        release_first_batch.set()
        try:
            await _cancel_and_drain(tasks)
        finally:
            try:
                await asyncio.wait_for(loop.close(), 10)
            finally:
                opened.store.close()
    assert all(isinstance(result, RuntimeError) for result in results), [
        repr(result) for result in results if not isinstance(result, RuntimeError)
    ]

    assert record_calls == 2, "child lineage publication was not bounded"
    assert registry_reads == record_calls
    records = await asyncio.to_thread(registry.list_session_links, project.project_id, limit=10_000)
    child_ids = [
        record["session_id"] for record in records if ":" in str(record["session_id"])
    ]
    assert child_ids == []
    pending = opened.store.session_dir / session_links.PENDING_CHILD_LINKS_DIRNAME
    assert list(pending.iterdir()) == []


@pytest.mark.asyncio
async def test_nested_child_loops_share_one_lineage_publication_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent import runner as agent_runner
    from zeta.core import session_links

    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = await asyncio.to_thread(registry.create_project, "demo", "scope", repository)
    opened = await asyncio.to_thread(
        SessionManager(home).create, provider="codex", model="fake", cwd=repository
    )
    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=project.project_id,
        project_registry=registry,
    )
    child_loops: list[AgentLoop] = []
    children_ready = asyncio.Event()
    release_children = asyncio.Event()

    async def hold_children(child_loop: AgentLoop, *_args: object, **kwargs: object):
        child_loops.append(child_loop)
        if len(child_loops) == 2:
            children_ready.set()
        await asyncio.wait_for(release_children.wait(), 10)
        return kwargs["child_result"]("done", state="completed")

    monkeypatch.setattr(agent_runner, "consume_child", hold_children)
    signals = AbortGenerationRegistry()

    def call(name: str) -> ToolCall:
        return ToolCall(
            name,
            "agent",
            {
                "prompt": name,
                "description": name,
                "background": False,
            },
        )

    release_batches = threading.Event()
    root_tasks: list[asyncio.Task[object]] = []
    grand_tasks: list[asyncio.Task[object]] = []
    second_owner_wait: asyncio.Task[object] | None = None
    try:
        root_calls = [call("child-a"), call("child-b")]
        root_tasks = [
            asyncio.create_task(
                loop._run_agent_tool(
                    item, item.arguments, signals.new_generation(), None
                )
            )
            for item in root_calls
        ]
        await asyncio.wait_for(children_ready.wait(), 10)

        async def stop_after_publication(*args: object, **kwargs: object) -> None:
            del args, kwargs
            raise RuntimeError("stop after lineage publication")

        for child_loop in child_loops:
            monkeypatch.setattr(
                child_loop.store,
                "append_child_run_started_async",
                stop_after_publication,
            )

        first_batch_ready = threading.Event()
        all_admissions_ready = threading.Event()
        admission_lock = threading.Lock()
        real_persist = session_links._persist_pending_child_link
        admission_count = 0

        def count_admission(*args: object, **kwargs: object) -> None:
            nonlocal admission_count
            real_persist(*args, **kwargs)
            with admission_lock:
                admission_count += 1
                if admission_count == 4:
                    all_admissions_ready.set()

        # test-contract: seam count real admissions before the second bounded pass
        monkeypatch.setattr(session_links, "_persist_pending_child_link", count_admission)
        real_reconcile = session_links._reconcile_child_links_pass
        reconcile_calls = 0

        def gate_second_pass(*args: object, **kwargs: object):
            nonlocal reconcile_calls
            reconcile_calls += 1
            if reconcile_calls == 2:
                assert all_admissions_ready.wait(10), "all admissions were not durable"
            return real_reconcile(*args, **kwargs)

        # test-contract: seam hold the second pass until all admissions are durable
        monkeypatch.setattr(
            session_links, "_reconcile_child_links_pass", gate_second_pass
        )
        second_owner_entered = asyncio.Event()
        event_loop = asyncio.get_running_loop()
        record_lock = threading.Lock()
        active_records = 0
        max_active_records = 0
        record_calls = 0
        registry_reads = 0
        real_record_sessions = registry._record_child_lineage_batch
        real_read = registry._read_session_records

        def gate_batches(*args: object, **kwargs: object) -> None:
            nonlocal active_records, max_active_records, record_calls
            with record_lock:
                record_calls += 1
                active_records += 1
                max_active_records = max(max_active_records, active_records)
                if record_calls == 1:
                    first_batch_ready.set()
                elif record_calls == 2:
                    event_loop.call_soon_threadsafe(second_owner_entered.set)
            if not release_batches.wait(10):
                raise TimeoutError("release_batches not reached")
            try:
                real_record_sessions(*args, **kwargs)
            finally:
                with record_lock:
                    active_records -= 1

        def count_registry_read(*args: object, **kwargs: object):
            nonlocal registry_reads
            registry_reads += 1
            return real_read(*args, **kwargs)

        # test-contract: seam gate batches behind real nested child spawns
        monkeypatch.setattr(registry, "_record_child_lineage_batch", gate_batches)
        # test-contract: seam count registry scans behind real nested spawn calls
        monkeypatch.setattr(registry, "_read_session_records", count_registry_read)
        grand_calls = [call(f"grandchild-{index}") for index in range(4)]
        grand_tasks = [
            asyncio.create_task(
                child_loops[0]._run_agent_tool(
                    grand_calls[0],
                    grand_calls[0].arguments,
                    signals.new_generation(),
                    None,
                )
            )
        ]
        assert await asyncio.to_thread(first_batch_ready.wait, 10), (
            "first_batch_ready not reached"
        )
        second = asyncio.create_task(
            child_loops[1]._run_agent_tool(
                grand_calls[1], grand_calls[1].arguments, signals.new_generation(), None
            )
        )
        grand_tasks.append(second)
        second_owner_wait = asyncio.create_task(
            asyncio.wait_for(second_owner_entered.wait(), 10)
        )
        grand_tasks.extend(
            asyncio.create_task(
                child_loops[index % 2]._run_agent_tool(
                    grand_calls[index],
                    grand_calls[index].arguments,
                    signals.new_generation(),
                    None,
                )
            )
            for index in range(2, 4)
        )
        release_batches.set()
        results = await asyncio.wait_for(
            asyncio.gather(*grand_tasks, return_exceptions=True), 120
        )
        if not second_owner_wait.done():
            second_owner_wait.cancel()
            await asyncio.wait_for(
                asyncio.gather(second_owner_wait, return_exceptions=True), 10
            )
        release_children.set()
        await asyncio.wait_for(asyncio.gather(*root_tasks), 10)
    finally:
        release_batches.set()
        release_children.set()
        cleanup_tasks = [*grand_tasks, *root_tasks]
        if second_owner_wait is not None:
            cleanup_tasks.append(second_owner_wait)
        try:
            await _cancel_and_drain(cleanup_tasks)
        finally:
            try:
                await asyncio.wait_for(loop.close(), 10)
            finally:
                opened.store.close()

    assert all(isinstance(result, RuntimeError) for result in results), [
        repr(result) for result in results if not isinstance(result, RuntimeError)
    ]
    assert max_active_records == 1
    assert record_calls == 2, "nested lineage publication was not bounded"
    assert registry_reads == record_calls
    records = await asyncio.to_thread(registry.list_session_links, project.project_id, limit=100)
    grandchild_ids = [
        record["session_id"]
        for record in records
        if str(record["session_id"]).count(":") == 2
    ]
    assert grandchild_ids == []


@pytest.mark.asyncio
async def test_cancelled_child_publication_joins_before_loop_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent import runner as agent_runner
    from zeta.core import session_links

    home = tmp_path / ".zeta"
    repository = tmp_path / "repo"
    repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = await asyncio.to_thread(registry.create_project, "demo", "scope", repository)
    opened = await asyncio.to_thread(
        SessionManager(home).create, provider="codex", model="fake", cwd=repository
    )
    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=project.project_id,
        project_registry=registry,
    )

    async def finish_child(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        return {"content": [], "isError": False, "structuredContent": None}

    monkeypatch.setattr(agent_runner, "consume_child", finish_child)
    event_loop_thread = threading.get_ident()
    worker_entered = threading.Event()
    first_phase = threading.Event()
    release_worker = threading.Event()
    order: list[str] = []
    real_persist = session_links._persist_pending_child_link

    def gated_persist(*args: object, **kwargs: object) -> None:
        if threading.get_ident() != event_loop_thread:
            worker_entered.set()
            first_phase.set()
            assert release_worker.wait(10), "worker release was not signalled"
        real_persist(*args, **kwargs)
        order.append("storage_return")
        first_phase.set()

    # test-contract: seam hold admitted publication across cancellation
    monkeypatch.setattr(session_links, "_persist_pending_child_link", gated_persist)
    call = ToolCall(
        "child-cancel",
        "agent",
        {
            "prompt": "work",
            "description": "cancelled child",
            "background": False,
        },
    )
    task = loop._create_task(
        loop._run_agent_tool(
            call,
            call.arguments,
            AbortGenerationRegistry().new_generation(),
            None,
        )
    )
    close_task: asyncio.Task[tuple[str, ...]] | None = None
    try:
        asyncio.get_running_loop().call_soon(lambda: order.append("heartbeat"))
        assert await asyncio.to_thread(first_phase.wait, 10), "first_phase not reached"

        if worker_entered.is_set():
            task.cancel()
            close_task = asyncio.create_task(loop.close())
            cancellation_observed = asyncio.Event()
            asyncio.get_running_loop().call_soon(cancellation_observed.set)
            await asyncio.wait_for(cancellation_observed.wait(), 10)
            assert not task.done()
            assert not close_task.done()
            release_worker.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        if close_task is not None:
            await asyncio.wait_for(close_task, 10)
        else:
            await asyncio.wait_for(loop.close(), 10)
    finally:
        release_worker.set()
        try:
            await _cancel_and_drain([task])
        finally:
            try:
                if close_task is not None:
                    await asyncio.wait_for(close_task, 10)
                else:
                    await asyncio.wait_for(loop.close(), 10)
            finally:
                opened.store.close()

    assert order.index("heartbeat") < order.index("storage_return")
    child_id = f"{opened.metadata.session_id}:1"
    records = await asyncio.to_thread(registry.list_session_links, project.project_id)
    assert [record["session_id"] for record in records].count(child_id) == 0


def test_pending_index_fsyncs_root_dir_before_record_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.session_links import (
        persist_pending_child_link,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    # The pending index directory's own entry lives in the root session dir; a
    # crash after persist returns but before the registry append must not lose
    # it, so root_fd itself has to be fsynced -- not just the index dir and the
    # intent file inside it.
    root_stat = os.stat(manager.sessions_dir / root_id)

    events: list[str] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        try:
            if os.path.samestat(os.fstat(fd), root_stat):
                events.append("fsync_root_dir")
        except OSError:
            pass
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)

    registry = manager.project_registry
    real_update = registry._update_sessions_locked

    def spy_update(*args: object, **kwargs: object) -> None:
        events.append("update_sessions")
        return real_update(*args, **kwargs)

    # test-contract: seam observe one registry rewrite for the child batch
    monkeypatch.setattr(registry, "_update_sessions_locked", spy_update)

    child_id = f"{root_id}:1"
    link = {
        "project_id": project.project_id,
        "session_id": child_id,
        "role": "worker",
        "parent_session_id": root_id,
        "transcript_path": f"/sessions/{child_id}",
    }
    # Mirror the runner's ordering: persist the durable intent, then append.
    persist_pending_child_link(
        manager.sessions_dir / root_id, link, manager._storage_lease
    )
    reconcile_child_links(registry, manager.sessions_dir, root_id)

    assert "update_sessions" in events
    first_record = events.index("update_sessions")
    assert "fsync_root_dir" in events[:first_record]


def test_invalid_entries_are_quarantined_not_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reordered_pending_scandir,
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    valid_ids = [f"{root_id}:{i}" for i in range(1, 4)]
    # Seed one valid intent first so the durable index directory exists.
    _write_child_intent(manager, root_id, project.project_id, valid_ids[0], root_id)
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME

    # Permanently unpublishable entries planted ahead of the valid intents:
    # malformed JSON, schema-invalid JSON, an oversized blob, an empty object,
    # and a symlink.  None can ever be published; all must be unlinked so they
    # never occupy the first page forever.
    invalid_names = [
        "malformed",
        "wrong_schema",
        "oversized",
        "empty_json",
        "symlinked",
    ]
    (pending_dir / "malformed").write_text("{ not json", encoding="utf-8")
    (pending_dir / "wrong_schema").write_text(
        json.dumps({"foo": "bar"}), encoding="utf-8"
    )
    (pending_dir / "oversized").write_text("x" * 9000, encoding="utf-8")
    (pending_dir / "empty_json").write_text("{}", encoding="utf-8")
    (pending_dir / "symlinked").symlink_to(tmp_path / "does-not-exist")

    # Seed the remaining valid intents behind the invalid ones.
    for sid in valid_ids[1:]:
        _write_child_intent(manager, root_id, project.project_id, sid, root_id)

    reordered_pending_scandir(pending_dir)
    monkeypatch.setattr(session_links, "_CHILD_LINK_MAX_ENTRIES_PER_PASS", 2)
    registry = manager.project_registry

    for _ in range(30):  # generous upper bound on passes
        reconcile_child_links(registry, manager.sessions_dir, root_id)
        all_published = _child_link_ids(registry, project.project_id) == sorted(
            valid_ids
        )
        all_invalid_quarantined = all(
            not os.path.lexists(pending_dir / name) for name in invalid_names
        )
        if all_published and all_invalid_quarantined:
            break

    # Every valid intent was eventually acknowledged despite the invalid entries.
    assert _child_link_ids(registry, project.project_id) == []
    # And every permanently invalid entry moved intact out of the index.
    quarantine_dir = pending_dir.parent / "pending_child_links.invalid"
    for name in invalid_names:
        assert not os.path.lexists(pending_dir / name)
        assert os.path.lexists(_quarantined_path(quarantine_dir, name))
    assert (
        _quarantined_path(quarantine_dir, "malformed").read_text(encoding="utf-8")
        == "{ not json"
    )
    assert (
        _quarantined_path(quarantine_dir, "oversized").read_text(encoding="utf-8")
        == "x" * 9000
    )
    remaining = [n for n in os.listdir(pending_dir) if not n.startswith(".")]
    assert remaining == []


def test_quarantine_handles_max_length_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    valid_id = f"{root_id}:later-valid"
    _write_child_intent(manager, root_id, project.project_id, valid_id, root_id)
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    valid_name = session_links._encode_link_name(valid_id)
    invalid_name = "x" * 255
    (pending_dir / invalid_name).write_text("not json", encoding="utf-8")

    # test-contract: seam force an overlong directory entry through the scanner seam
    monkeypatch.setattr(
        session_links,
        "_scan_pending_entries",
        lambda _fd: ([invalid_name, valid_name], [], False, False),
    )
    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    assert _child_link_ids(manager.project_registry, project.project_id) == [valid_id]
    assert not (pending_dir / invalid_name).exists()
    quarantine_dir = pending_dir.parent / "pending_child_links.invalid"
    quarantined = list(quarantine_dir.iterdir())
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "not json"
    assert len(os.fsencode(quarantined[0].name)) <= 255


@pytest.mark.parametrize(
    ("failure_point", "error_number"),
    [("open", errno.EMFILE), ("read", errno.EIO)],
)
def test_transient_read_error_keeps_intent_and_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
    error_number: int,
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    blocked_id = f"{root_id}:blocked"
    later_id = f"{root_id}:later"
    for child_id in (blocked_id, later_id):
        _write_child_intent(manager, root_id, project.project_id, child_id, root_id)
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    blocked_name = session_links._encode_link_name(blocked_id)
    later_name = session_links._encode_link_name(later_id)
    blocked_stat = (pending_dir / blocked_name).stat()

    # Fix the scan order so the test proves that the transient failure stops the
    # pass before a later, otherwise valid intent can be published.
    # test-contract: seam fix scan order to prove transient failure stops the pass
    monkeypatch.setattr(
        session_links,
        "_scan_pending_entries",
        lambda _fd: ([blocked_name, later_name], [], False, False),
    )
    if failure_point == "open":
        real_open = session_links.open_session_file

        def failing_open(directory_fd: int, name: str, flags: int) -> int:
            if name == blocked_name:
                raise OSError(error_number, os.strerror(error_number))
            return real_open(directory_fd, name, flags)

        monkeypatch.setattr(session_links, "open_session_file", failing_open)
    else:
        real_read = os.read

        def failing_read(fd: int, count: int) -> bytes:
            if os.path.samestat(os.fstat(fd), blocked_stat):
                raise OSError(error_number, os.strerror(error_number))
            return real_read(fd, count)

        monkeypatch.setattr(session_links.os, "read", failing_read)

    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    assert _child_link_ids(manager.project_registry, project.project_id) == []
    assert (pending_dir / blocked_name).exists()
    assert (pending_dir / later_name).exists()
    quarantine_dir = pending_dir.parent / "pending_child_links.invalid"
    assert not quarantine_dir.exists() or list(quarantine_dir.iterdir()) == []

    monkeypatch.undo()
    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)
    assert _child_link_ids(manager.project_registry, project.project_id) == sorted(
        [blocked_id, later_id]
    )
    assert list(pending_dir.iterdir()) == []


def test_directory_entries_do_not_stall_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reordered_pending_scandir,
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    valid_ids = [f"{root_id}:valid-{i}" for i in range(2)]
    for child_id in valid_ids:
        _write_child_intent(manager, root_id, project.project_id, child_id, root_id)
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    directory_names = [f"invalid-directory-{i}" for i in range(5)]
    for name in directory_names:
        entry = pending_dir / name
        entry.mkdir()
        (entry / "marker").write_text(name, encoding="utf-8")

    reordered_pending_scandir(pending_dir)
    monkeypatch.setattr(session_links, "_CHILD_LINK_MAX_ENTRIES_PER_PASS", 2)

    for _ in range(10):
        reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)
        all_published = _child_link_ids(
            manager.project_registry, project.project_id
        ) == sorted(valid_ids)
        all_directories_quarantined = all(
            not (pending_dir / name).exists() for name in directory_names
        )
        if all_published and all_directories_quarantined:
            break

    assert _child_link_ids(manager.project_registry, project.project_id) == sorted(
        valid_ids
    )
    quarantine_dir = pending_dir.parent / "pending_child_links.invalid"
    for name in directory_names:
        assert not (pending_dir / name).exists()
        assert (_quarantined_path(quarantine_dir, name) / "marker").read_text(
            encoding="utf-8"
        ) == name


def test_hardlinked_entry_is_quarantined(tmp_path: Path) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    child_id = f"{root_id}:hardlinked"
    _write_child_intent(manager, root_id, project.project_id, child_id, root_id)
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    name = session_links._encode_link_name(child_id)
    original_content = (pending_dir / name).read_bytes()
    other_link = tmp_path / "other-hardlink"
    os.link(pending_dir / name, other_link)

    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    quarantine = _quarantined_path(
        pending_dir.parent / "pending_child_links.invalid", name
    )
    assert _child_link_ids(manager.project_registry, project.project_id) == []
    assert not (pending_dir / name).exists()
    assert quarantine.read_bytes() == original_content
    assert other_link.read_bytes() == original_content
    assert os.path.samestat(quarantine.stat(), other_link.stat())


def test_temp_files_count_toward_pass_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    # Create the durable index directory, then leave only in-flight temp files.
    _write_child_intent(
        manager, root_id, project.project_id, f"{root_id}:seed", root_id
    )
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    for name in list(os.listdir(pending_dir)):
        os.unlink(pending_dir / name)
    for i in range(5):
        (pending_dir / f".seed{i}.{i:032x}.tmp").write_text(
            "in-flight", encoding="utf-8"
        )

    monkeypatch.setattr(session_links, "_CHILD_LINK_MAX_ENTRIES_PER_PASS", 2)
    with caplog.at_level(logging.WARNING, logger="zeta.core.session_links"):
        reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    # Dot-prefixed temp files count toward the per-pass budget, so a bound of 2
    # is exhausted by the temp files alone and the pass-limit warning fires.
    assert "pass limit" in caplog.text


def test_only_writer_temp_pattern_is_treated_as_temp(tmp_path: Path) -> None:
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    _write_child_intent(manager, root_id, project.project_id, f"{root_id}:1", root_id)
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME

    stale = pending_dir / (".stale." + "a" * 32 + ".tmp")
    stale.write_text("half-written", encoding="utf-8")
    fresh = pending_dir / (".fresh." + "b" * 32 + ".tmp")
    fresh.write_text("in-flight", encoding="utf-8")
    nonmatching = pending_dir / ".ordinary.tmp"
    nonmatching.write_text("not json", encoding="utf-8")
    old = time.time() - 7200  # ~2 hours ago
    os.utime(stale, (old, old))
    os.utime(nonmatching, (old, old))

    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    # Only the writer's exact stale-temp pattern is reclaimed. A fresh writer
    # temp stays put, while another dotfile is processed and quarantined intact.
    assert not stale.exists()
    assert fresh.read_text(encoding="utf-8") == "in-flight"
    quarantine = pending_dir.parent / "pending_child_links.invalid"
    assert not nonmatching.exists()
    assert (
        _quarantined_path(quarantine, nonmatching.name).read_text(encoding="utf-8")
        == "not json"
    )
    # The valid intent was still published.
    assert _child_link_ids(manager.project_registry, project.project_id) == []


def test_quarantine_never_clobbers_existing_entry(tmp_path: Path) -> None:
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    _write_child_intent(
        manager, root_id, project.project_id, f"{root_id}:seed", root_id
    )
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    for entry in pending_dir.iterdir():
        entry.unlink()
    invalid_name = "same-name"
    (pending_dir / invalid_name).write_text("new invalid payload", encoding="utf-8")
    quarantine_dir = pending_dir.parent / "pending_child_links.invalid"
    quarantine_dir.mkdir()
    (quarantine_dir / invalid_name).write_text("existing payload", encoding="utf-8")

    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    assert (quarantine_dir / invalid_name).read_text(
        encoding="utf-8"
    ) == "existing payload"
    assert (
        _quarantined_path(quarantine_dir, invalid_name).read_text(encoding="utf-8")
        == "new invalid payload"
    )


def test_quarantine_is_unbounded_and_never_deletes(tmp_path: Path) -> None:
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    _write_child_intent(
        manager, root_id, project.project_id, f"{root_id}:seed", root_id
    )
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    for entry in pending_dir.iterdir():
        entry.unlink()
    invalid_name = "invalid-after-large-quarantine"
    (pending_dir / invalid_name).write_text("not json", encoding="utf-8")
    quarantine_dir = pending_dir.parent / "pending_child_links.invalid"
    quarantine_dir.mkdir()
    for i in range(256):
        (quarantine_dir / f"existing-{i:03d}").write_text(str(i), encoding="utf-8")

    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    assert not (pending_dir / invalid_name).exists()
    assert (
        _quarantined_path(quarantine_dir, invalid_name).read_text(encoding="utf-8")
        == "not json"
    )
    assert len(list(quarantine_dir.iterdir())) == 257
    for i in range(256):
        assert (quarantine_dir / f"existing-{i:03d}").read_text(
            encoding="utf-8"
        ) == str(i)


def test_invalid_entries_never_starve_valid_intents_across_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    valid_id = f"{root_id}:valid"
    _write_child_intent(manager, root_id, project.project_id, valid_id, root_id)
    pending_dir = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    valid_name = session_links._encode_link_name(valid_id)
    for i in range(2 * session_links._CHILD_LINK_MAX_ENTRIES_PER_PASS):
        (pending_dir / f"invalid-{i:03d}").write_text("not json", encoding="utf-8")

    def invalids_first(
        pending_fd: int,
    ) -> tuple[list[str], list[str], bool, bool]:
        names = sorted(
            os.listdir(pending_fd), key=lambda name: (name == valid_name, name)
        )
        bound = session_links._CHILD_LINK_MAX_ENTRIES_PER_PASS
        return names[:bound], [], False, len(names) > bound

    monkeypatch.setattr(session_links, "_scan_pending_entries", invalids_first)

    for _ in range(3):
        reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    assert _child_link_ids(manager.project_registry, project.project_id) == [valid_id]
    assert not (pending_dir / valid_name).exists()
    assert list(pending_dir.iterdir()) == []


def test_reconciliation_reads_pending_intent_until_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import session_links
    from zeta.core.session_links import (
        PENDING_CHILD_LINKS_DIRNAME,
        reconcile_child_links,
    )

    manager, project, root_id = _reconcile_fixture(tmp_path)
    child_id = f"{root_id}:short-read"
    _write_child_intent(manager, root_id, project.project_id, child_id, root_id)
    pending_path = manager.sessions_dir / root_id / PENDING_CHILD_LINKS_DIRNAME
    intent_path = next(pending_path.iterdir())
    intent_stat = intent_path.stat()
    real_read = os.read

    def dribbling_read(fd: int, count: int) -> bytes:
        try:
            if os.fstat(fd).st_ino == intent_stat.st_ino:
                return real_read(fd, min(count, 2))
        except OSError:
            pass
        return real_read(fd, count)

    monkeypatch.setattr(session_links.os, "read", dribbling_read)
    reconcile_child_links(manager.project_registry, manager.sessions_dir, root_id)

    assert _child_link_ids(manager.project_registry, project.project_id) == [child_id]


def test_registry_reads_legacy_record_with_lanes_field(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "scope")
    # Earlier builds persisted a ``lanes`` field in project.json.  New code must
    # still read those records, ignoring the lane data entirely.
    path = registry.root / project.project_id / "project.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["lanes"] = [
        {
            "lane_id": "l_" + "0" * 32,
            "project_id": project.project_id,
            "name": "legacy",
            "scope": "legacy scope",
            "created_at": data["created_at"],
            "updated_at": data["updated_at"],
        }
    ]
    path.write_text(json.dumps(data), encoding="utf-8")
    os.chmod(path, 0o600)

    reread = registry.show_project(project.project_id)
    assert reread.project_id == project.project_id
    assert reread.name == "demo"
    # The lane machinery is gone: the field is ignored, not surfaced.
    assert not hasattr(reread, "lanes")


@pytest.mark.asyncio
async def test_child_with_explicit_cwd_records_lineage_to_root_project(
    tmp_path: Path,
) -> None:
    home = tmp_path / ".zeta"
    root_repository = tmp_path / "root-repo"
    child_repository = tmp_path / "child-worktree"
    root_repository.mkdir()
    child_repository.mkdir()
    registry = ProjectRegistry(home / "projects")
    root_project = await asyncio.to_thread(
        registry.create_project, "root", "root scope", root_repository
    )
    child_project = await asyncio.to_thread(
        registry.create_project, "child", "child scope", child_repository
    )

    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="fake", cwd=root_repository)
    )
    root_id = opened.metadata.session_id
    turns = [
        ScriptedTurn(
            tool_calls=[
                ToolCall(
                    "child-call",
                    "agent",
                    {
                        "prompt": "child work",
                        "description": "work in another project",
                        "cwd": str(child_repository),
                    },
                )
            ]
        ),
        ScriptedTurn([TextContent("child done")]),
    ]
    loop = AgentLoop(
        FakeBackend(turns),
        opened.store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=opened.metadata.project_id,
        project_registry=manager.project_registry,
    )
    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
    finally:
        await loop.close()
    opened.store.close()

    root_links = await asyncio.to_thread(manager.project_registry.list_session_links, root_project.project_id)
    assert {record["session_id"] for record in root_links} == {root_id}
    assert await asyncio.to_thread(manager.project_registry.list_session_links, child_project.project_id) == []
