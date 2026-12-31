from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import io
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from zeta.agent.child_context import _child_base_system_prompt
from zeta.agent.tool_results import validated_tool_result
from zeta.core.project_context import load_project_context
from zeta.core.session import SessionManager
from zeta.memory.entry_store import (
    AddOperation,
    MemoryEntry,
    MemoryKind,
    MemorySchema,
    MemorySource,
    ResolveOperation,
)
from zeta.memory.prompt_projection import MEMORY_PROMPT_BYTE_CAP, render_entry_memory
from zeta.project_errors import ProjectRegistryError
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.runtime.project_registry_state import ProjectRegistryState
from zeta.server import event_contract
from zeta.server.runtime import ServerRuntime
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools.project import _inspect_project
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event

load_project_context = partial(
    load_project_context, registry=ProjectRegistryState(None)
)


def _context_projects(registry: ProjectRegistry, project_id: str) -> dict[str, object]:
    project = registry.show_project(project_id)
    return {
        "session_project": project,
        "cwd_project": project,
        "project_projection": registry.project_context_projection(project_id),
    }


def _source(
    seq: int, *, observed_at: str = "2026-10-08T12:00:00Z"
) -> tuple[MemorySource, ...]:
    return (
        MemorySource(
            session_id="session-1",
            seq_start=seq,
            seq_end=seq,
            origins=("user",),
            observed_at=observed_at,
            evidence_rank=2,
        ),
    )


def _key(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _schema() -> MemorySchema:
    return MemorySchema(
        version=1,
        profile="test",
        kinds=(
            MemoryKind("state", "Current state", "State.", "recent", 80, 100),
            MemoryKind("decisions", "Decisions", "Decisions.", "always", 90, 100),
            MemoryKind("reference", "Reference", "Reference.", "on_demand", 100, 100),
        ),
    )


def _entry_project(tmp_path: Path) -> tuple[Path, Path, ProjectRegistry, str]:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("test", "test", workspace)
    registry.initialize_memory(project.project_id)
    registry._create_entry_memory_for_test(project.project_id, _schema())
    return home, workspace, registry, project.project_id


def _add(
    registry: ProjectRegistry, project_id: str, operations: tuple[AddOperation, ...]
):
    snapshot = registry._entry_memory_state(project_id)
    return registry._compare_and_swap_entries(
        project_id,
        expected_digest=snapshot.digest,
        operations=operations,
        reconciliation_key=_key(str(snapshot.state.generation)),
        now="2026-10-08T12:00:00Z",
    )


def test_prompt_orders_active_entries_by_schema_priority(tmp_path: Path) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    current = _add(
        registry,
        project_id,
        (
            AddOperation(
                "state", "newer state", _source(1, observed_at="2026-10-08T13:00:00Z")
            ),
            AddOperation("decisions", "older decision", _source(2)),
            AddOperation("reference", "hidden reference", _source(3)),
            AddOperation(
                "decisions",
                "newer decision",
                _source(4, observed_at="2026-10-08T14:00:00Z"),
            ),
        ),
    )
    decision_ids = [
        entry.id
        for entry in current.state.entries.values()
        if isinstance(entry, MemoryEntry) and entry.kind == "decisions"
    ]
    accepted_state = next(
        entry
        for entry in current.state.entries.values()
        if isinstance(entry, MemoryEntry) and entry.kind == "state"
    )
    entries = dict(current.state.entries)
    entries[accepted_state.id] = dataclasses.replace(
        accepted_state, accepted_at="2026-10-08T15:00:00Z", accepted_by="user"
    )
    projection = render_entry_memory(
        dataclasses.replace(current.state, entries=entries),
        now="2026-10-08T15:00:00Z",
    )

    assert projection.block.index("newer decision") < projection.block.index(
        "older decision"
    )
    assert projection.block.index("older decision") < projection.block.index(
        "newer state"
    )
    assert "hidden reference" not in projection.block
    assert all(entry_id in projection.block for entry_id in decision_ids)
    assert "<zeta-automatic-notes>" in projection.block


def test_resolve_and_expire_leave_next_composed_prompt(tmp_path: Path) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    added = _add(
        registry,
        project_id,
        (
            AddOperation("state", "resolved item", _source(1)),
            AddOperation(
                "state",
                "expired item",
                _source(2),
                expires_at="2026-10-08T12:30:00Z",
            ),
            AddOperation("decisions", "kept item", _source(3)),
        ),
    )
    resolved_id = next(
        entry.id
        for entry in added.state.entries.values()
        if isinstance(entry, MemoryEntry) and entry.text == "resolved item"
    )
    updated = registry._compare_and_swap_entries(
        project_id,
        expected_digest=added.digest,
        operations=(ResolveOperation(resolved_id, _source(4)),),
        reconciliation_key=_key("resolve"),
    )
    projection = render_entry_memory(updated.state, now="2026-10-08T13:00:00Z")

    assert "resolved item" not in projection.block
    assert "expired item" not in projection.block
    assert "kept item" in projection.block


def test_prompt_cap_prioritizes_always_kinds_for_168_entries(tmp_path: Path) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    operations = tuple(
        AddOperation(
            "decisions" if index < 20 else "state",
            f"entry-{index:03d}-" + "x" * 300,
            _source(index + 1),
        )
        for index in range(168)
    )
    state = registry._entry_memory_state(project_id).state
    for offset in range(0, len(operations), 50):
        state = _add(registry, project_id, operations[offset : offset + 50]).state

    projection = render_entry_memory(state, now="2026-10-08T13:00:00Z")

    assert len(projection.block.encode()) <= 32 * 1024
    assert all(f"entry-{index:03d}-" in projection.block for index in range(20))
    assert projection.omitted_count > 0
    assert "state:" in projection.block
    assert "read-only `project` tool" in projection.block


def test_prompt_cap_keeps_complete_entries_and_reports_omissions(
    tmp_path: Path,
) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    operations = tuple(
        AddOperation("state", f"entry-{index}-" + "x" * 4000, _source(index + 1))
        for index in range(20)
    )
    state = _add(registry, project_id, operations).state
    projection = render_entry_memory(state, now="2026-10-08T13:00:00Z")

    assert len(projection.block.encode()) <= MEMORY_PROMPT_BYTE_CAP
    assert projection.omitted_count > 0
    assert f"omitted entries: {projection.omitted_count}" in projection.block
    assert not projection.block.endswith("x")


def _fill(registry: ProjectRegistry, project_id: str, operations: tuple[AddOperation, ...]):
    state = registry._entry_memory_state(project_id).state
    for offset in range(0, len(operations), 50):
        state = _add(registry, project_id, operations[offset : offset + 50]).state
    return state


def test_prompt_cap_reserves_room_for_state_behind_99_large_decisions(
    tmp_path: Path,
) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    state = _fill(
        registry,
        project_id,
        tuple(
            AddOperation("decisions", f"decision-{index:03d}-" + "d" * 600, _source(index + 1))
            for index in range(99)
        )
        + tuple(
            AddOperation("state", f"state-{index}-" + "s" * 300, _source(200 + index))
            for index in range(5)
        ),
    )

    projection = render_entry_memory(state, now="2026-10-08T13:00:00Z")

    assert len(projection.block.encode()) <= MEMORY_PROMPT_BYTE_CAP
    assert all(f"state-{index}-" in projection.block for index in range(5)), "state left out of the prompt"
    shown = sum(f"decision-{index:03d}-" in projection.block for index in range(99))
    assert shown > 0
    assert projection.omitted_count == 99 - shown
    assert f"omitted entries: {99 - shown} (decisions: {99 - shown})" in projection.block


def test_project_tool_pages_state_left_out_of_the_prompt(tmp_path: Path) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    state = _fill(
        registry,
        project_id,
        tuple(
            AddOperation("decisions", f"decision-{index:03d}-" + "d" * 1_000, _source(index + 1))
            for index in range(99)
        )
        + tuple(
            AddOperation("state", f"state-{index:02d}-" + "s" * 1_000, _source(200 + index))
            for index in range(60)
        ),
    )
    block = render_entry_memory(state, now="2026-10-08T13:00:00Z").block
    hidden = [
        entry.id
        for entry in state.entries.values()
        if isinstance(entry, MemoryEntry) and entry.kind == "state" and entry.text not in block
    ]
    assert hidden
    project = registry.show_project(project_id)
    tools = SimpleNamespace(
        project_registry=registry, project_id=project_id, cwd=Path(project.canonical_integration_root)
    )
    seen: list[str] = []
    arguments: dict[str, object] = {"action": "inspect", "kind": "state"}
    for _ in range(10):
        result = asyncio.run(_inspect_project(tools, arguments))
        assert result["isError"] is False
        structured = result["structuredContent"]
        seen.extend(entry["id"] for entry in structured["memory"]["entries"])
        if structured.get("next_offset") is None:
            break
        arguments = {"action": "inspect", "kind": "state", "offset": structured["next_offset"]}
    assert set(hidden) <= set(seen), "state left out of the prompt is unreachable through project"
    assert len(seen) == 60 and arguments.get("offset")

    # The paged call and its result reach the TUI and the serve wire unchanged.
    call = ToolCall("project-call", "project", arguments)
    end = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=validated_tool_result(result, "project-call"),
    )
    output = io.StringIO()
    card = render_event(end)
    assert isinstance(card, Fold) and card.summary.plain == f"⏺ project action=inspect kind=state offset={arguments['offset']}"
    Console(file=output, width=200, force_terminal=False).print(card.full)
    rendered = output.getvalue()
    assert f"kind=state offset={arguments['offset']}" in rendered
    assert f"state entries from offset {arguments['offset']}" in rendered
    assert "no more" in rendered
    wire = event_contract.tool_end(end)
    assert wire["tool_call"]["arguments"] == arguments
    assert wire["tool_result"]["structured_content"]["next_offset"] is None


def test_project_memory_page_never_returns_its_own_offset(tmp_path: Path) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    added = _fill(
        registry,
        project_id,
        (AddOperation("state", "resolved", _source(1)), AddOperation("state", "big " + "s" * 4_000, _source(2))),
    )
    resolved = next(e.id for e in added.entries.values() if isinstance(e, MemoryEntry) and e.text == "resolved")
    snapshot = registry._entry_memory_state(project_id)
    registry._compare_and_swap_entries(
        project_id,
        expected_digest=snapshot.digest,
        operations=(ResolveOperation(resolved, _source(3)),),
        reconciliation_key=_key("resolve"),
    )
    projection = registry.memory_transactions.read(project_id)

    assert [row["id"] for row in projection.view(kind="state")["inactive"]] == [resolved]
    assert projection.view(kind="state", offset=1)["inactive"] == []
    with pytest.raises(ProjectRegistryError, match="offset 0 does not fit"):
        projection.view(byte_cap=2_048, kind="state")


def test_format_one_prompt_block_is_byte_identical_golden(tmp_path: Path) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace-v1"
    workspace.mkdir()
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("legacy", "test", workspace)
    registry.initialize_memory(project.project_id)
    registry.update_memory(project.project_id, {"state.md": "# State\n\nA < B.\n"})

    context = load_project_context(
        cwd=workspace,
        repo_root=workspace,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        session_project=project,
        cwd_project=project,
        project_projection=registry.project_context_projection(project.project_id),
    )
    assert context.memory_offset is not None and context.memory_length is not None
    block = context.system_prompt[
        context.memory_offset : context.memory_offset + context.memory_length
    ]
    memory_root = home / "projects" / project.project_id / "memory"
    expected_sections = []
    for name, body in (
        ("brief.md", "# Brief\n"),
        ("state.md", "# State\n\nA &lt; B.\n"),
        ("backlog.md", "# Backlog\n"),
        ("changelog.md", "# Changelog\n"),
        ("decisions.md", "# Decisions\n"),
    ):
        expected_sections.append(
            f'<zeta-project-instructions source="{memory_root / name}">\n'
            f"{body}\n</zeta-project-instructions>"
        )
    assert block == (
        f"<zeta-project-memory>\nproject-id: {project.project_id}\n"
        + "\n\n".join(expected_sections)
        + "\n</zeta-project-memory>"
    )


def test_memory_read_refuses_generated_mirror_after_pointer_loss(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = ProjectRegistry(tmp_path / "home" / "projects")
    project_id = registry.create_project("legacy", "test", workspace).project_id
    registry.update_memory(project_id, {"brief.md": "# Brief\n\nreal fact\n"})
    registry.load_memory_for_context(project_id)
    (registry.root / project_id / "memory-current.json").unlink()

    with pytest.raises(ProjectRegistryError, match="not authoritative"):
        registry.memory_transactions.read(project_id)


def test_format_two_outer_budget_keeps_short_complete_entry(tmp_path: Path) -> None:
    home, workspace, registry, project_id = _entry_project(tmp_path)
    _add(
        registry,
        project_id,
        (
            AddOperation("decisions", "short retained entry", _source(1)),
            AddOperation("state", "large omitted entry " + "x" * 4_000, _source(2)),
        ),
    )

    context = load_project_context(
        cwd=workspace,
        repo_root=workspace,
        zeta_home=home,
        byte_cap=1_000,
        catalog=SkillCatalog.empty(),
        **_context_projects(registry, project_id),
    )

    assert "short retained entry" in context.system_prompt
    assert "large omitted entry" not in context.system_prompt
    assert context.memory_offset is not None


def test_active_run_prompt_is_byte_stable_after_memory_commit(tmp_path: Path) -> None:
    home, workspace, registry, project_id = _entry_project(tmp_path)
    _add(registry, project_id, (AddOperation("state", "before", _source(1)),))
    context = load_project_context(
        cwd=workspace,
        repo_root=workspace,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        **_context_projects(registry, project_id),
    )
    active_prompt = context.system_prompt
    changed_text = "UNIQUE-MEMORY-COMMIT-AFTER-SNAPSHOT"
    _add(registry, project_id, (AddOperation("decisions", changed_text, _source(2)),))

    assert context.system_prompt == active_prompt
    assert changed_text not in active_prompt
    assert (
        changed_text
        in load_project_context(
            cwd=workspace,
            repo_root=workspace,
            zeta_home=home,
            catalog=SkillCatalog.empty(),
            **_context_projects(registry, project_id),
        ).system_prompt
    )


def test_same_cwd_child_inherits_parent_memory_snapshot(tmp_path: Path) -> None:
    home, workspace, registry, project_id = _entry_project(tmp_path)
    _add(registry, project_id, (AddOperation("state", "parent snapshot", _source(1)),))
    context = load_project_context(
        cwd=workspace,
        repo_root=workspace,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        **_context_projects(registry, project_id),
    )
    parent_prompt = context.system_prompt
    _add(registry, project_id, (AddOperation("state", "new memory", _source(2)),))
    loop = SimpleNamespace(
        context_assembler=SimpleNamespace(system_prompt=parent_prompt),
        store=SimpleNamespace(cwd=str(workspace)),
    )

    assert (
        _child_base_system_prompt(loop, str(workspace)).system_prompt is parent_prompt
    )
    equivalent_cwd = str(workspace / ".." / workspace.name)
    assert (
        _child_base_system_prompt(loop, equivalent_cwd).system_prompt is parent_prompt
    )
    symlink_cwd = tmp_path / "workspace-link"
    symlink_cwd.symlink_to(workspace, target_is_directory=True)
    assert (
        _child_base_system_prompt(loop, str(symlink_cwd)).system_prompt is parent_prompt
    )
    assert "new memory" not in parent_prompt


def test_fresh_cwd_child_loads_current_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workspace, registry, project_id = _entry_project(tmp_path)
    _add(
        registry,
        project_id,
        (AddOperation("state", "current child memory", _source(1)),),
    )
    parent_cwd = tmp_path / "parent"
    parent_cwd.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    loop = SimpleNamespace(
        context_assembler=SimpleNamespace(system_prompt="parent prompt"),
        store=SimpleNamespace(cwd=str(parent_cwd)),
        active_home=str(home),
        tool_registry=SimpleNamespace(
            skill_catalog=SkillCatalog.empty(),
            project_registry_state=ProjectRegistryState(registry),
        ),
        root_project_id=project_id,
        project_registry=registry,
    )

    child_prompt = _child_base_system_prompt(loop, str(workspace)).system_prompt
    assert isinstance(child_prompt, str)
    assert "current child memory" in child_prompt


@pytest.mark.asyncio
async def test_serve_resume_rebuilds_identity_and_memory_components(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "serve-workspace"
    workspace.mkdir()
    home.mkdir(mode=0o700)
    (home / "AGENTS.md").write_text("identity before", encoding="utf-8")
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = await asyncio.to_thread(
        registry.create_project, "serve", "test", workspace
    )
    await asyncio.to_thread(registry.initialize_memory, project.project_id)
    await asyncio.to_thread(
        registry.update_memory,
        project.project_id,
        {"state.md": "# State\n\nmemory before\n"},
    )

    first_runtime = ServerRuntime(home, cwd=workspace, provider="codex")
    metadata = await first_runtime.create_session()
    first_prompt = first_runtime.loop.context_assembler.system_prompt.content[0].text
    assert metadata.prompt_recipe == "default"
    assert metadata.prompt_components

    (home / "AGENTS.md").write_text("identity after", encoding="utf-8")
    await asyncio.to_thread(
        registry.update_memory,
        project.project_id,
        {"state.md": "# State\n\nmemory after\n"},
    )
    assert (
        await first_runtime.resume_session(metadata.session_id)
    ).session_id == metadata.session_id
    assert (
        first_runtime.loop.context_assembler.system_prompt.content[0].text
        == first_prompt
    )
    await first_runtime.close()

    resumed_runtime = ServerRuntime(home, cwd=tmp_path, provider="codex")
    resumed_metadata = await resumed_runtime.resume_session(metadata.session_id)
    resumed_prompt = resumed_runtime.loop.context_assembler.system_prompt.content[
        0
    ].text
    assert resumed_metadata.prompt_recipe == "default"
    default_component = resumed_metadata.prompt_components["default_context"]
    assert (
        default_component["digest"]
        == hashlib.sha256(resumed_prompt.encode()).hexdigest()
    )
    assert default_component["length"] == len(resumed_prompt)
    await resumed_runtime.close()

    assert "identity after" in resumed_prompt
    assert "identity before" not in resumed_prompt
    assert "memory after" in resumed_prompt
    assert "memory before" not in resumed_prompt


@pytest.mark.asyncio
async def test_serve_unknown_recipe_preserves_custom_bytes_and_refreshes_owned_memory(
    tmp_path: Path,
) -> None:
    home, workspace, registry, project_id = await asyncio.to_thread(
        _entry_project, tmp_path
    )
    await asyncio.to_thread(
        _add,
        registry,
        project_id,
        (AddOperation("state", "memory before", _source(1)),),
    )
    context = await asyncio.to_thread(
        lambda: load_project_context(
            cwd=workspace,
            repo_root=workspace,
            zeta_home=home,
            catalog=SkillCatalog.empty(),
            **_context_projects(registry, project_id),
        )
    )
    assert context.memory_offset is not None
    assert context.memory_length is not None
    assert context.memory_digest is not None
    custom_prefix = "CUSTOM-LEGACY-PROMPT\n"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        lambda: manager.create(
            provider="codex",
            model="offline",
            cwd=workspace,
            system_prompt=custom_prefix + context.system_prompt,
            context_files=context.files,
            skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(),
            project_id=project_id,
            auto_project=False,
            project_memory_offset=context.memory_offset + len(custom_prefix),
            project_memory_length=context.memory_length,
            project_memory_digest=context.memory_digest,
        )
    )
    session_id = opened.metadata.session_id
    opened.store.close()
    await asyncio.to_thread(
        _add,
        registry,
        project_id,
        (AddOperation("state", "memory after", _source(2)),),
    )

    runtime = ServerRuntime(home, cwd=tmp_path, provider="codex")
    metadata = await runtime.resume_session(session_id)
    resumed_prompt = runtime.loop.context_assembler.system_prompt.content[0].text
    await runtime.close()

    assert resumed_prompt.startswith(custom_prefix)
    assert "memory before" in resumed_prompt
    assert "memory after" in resumed_prompt
    assert metadata.prompt_recipe is None


def test_format_two_projection_is_fixture_only(tmp_path: Path) -> None:
    home, workspace, registry, project_id = _entry_project(tmp_path)
    _add(registry, project_id, (AddOperation("state", "fixture entry", _source(1)),))
    context = load_project_context(
        cwd=workspace,
        repo_root=workspace,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        **_context_projects(registry, project_id),
    )
    assert "fixture entry" in context.system_prompt

    production = registry.create_project("production", "test", tmp_path / "production")
    registry.initialize_memory(production.project_id)
    assert registry.memory_state(production.project_id).contents.keys() == {
        "brief.md",
        "state.md",
        "backlog.md",
        "changelog.md",
        "decisions.md",
    }


def _count_blob_decodes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    from zeta.memory import entry_history

    calls = [0]
    decode = entry_history.state_from_bytes

    def counted(payload: bytes):
        calls[0] += 1
        return decode(payload)

    # test-contract: seam count blob decodes on the memory read path
    monkeypatch.setattr(entry_history, "state_from_bytes", counted)
    return calls


def test_unchanged_memory_blob_decodes_once_across_projections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    _add(
        registry,
        project_id,
        (
            AddOperation("state", "memo state", _source(1)),
            AddOperation("decisions", "memo decision", _source(2)),
        ),
    )
    calls = _count_blob_decodes(monkeypatch)

    first = registry.project_context_projection(project_id)
    second = registry.project_context_projection(project_id)
    stored = registry._entry_memory_state(project_id)

    assert calls[0] == 1, f"an unchanged blob was decoded {calls[0]} times"
    assert first == second
    assert len(stored.state.entries) == 2

    stored.state.entries.clear()
    assert len(registry._entry_memory_state(project_id).state.entries) == 2
    assert registry.project_context_projection(project_id) == first

    changed = _add(
        registry, project_id, (AddOperation("state", "memo change", _source(3)),)
    )
    calls[0] = 0
    third = registry.project_context_projection(project_id)
    assert changed.digest != stored.digest
    assert calls[0] == 1
    assert third != first
    assert "memo change" in str(third)


def test_memoized_memory_read_matches_a_fresh_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

    from zeta.memory import entry_history, safety
    from zeta.memory.entry_store import state_from_bytes
    from zeta.memory.entry_views import redact_entry_state

    _home, _workspace, registry, project_id = _entry_project(tmp_path)
    added = _add(
        registry,
        project_id,
        tuple(
            AddOperation(
                ("state", "decisions", "reference")[index % 3],
                f"entry {index} gateway sentinel-memo-{index % 2}",
                _source(index + 1),
            )
            for index in range(12)
        ),
    )
    first_id = next(iter(added.state.entries))
    resolved = registry._compare_and_swap_entries(
        project_id,
        expected_digest=added.digest,
        operations=(ResolveOperation(first_id, _source(20)),),
        reconciliation_key=_key("resolve"),
        now="2026-10-08T12:00:00Z",
    )
    pattern = re.compile(r"\bsentinel-memo-1\b")
    # test-contract: seam simulate a widened detector so redaction changes entries
    monkeypatch.setattr(safety, "_TOKEN_PATTERNS", (*safety._TOKEN_PATTERNS, pattern))
    blob = registry.root / project_id / "memory-versions" / "blobs" / resolved.digest
    fresh = state_from_bytes(blob.read_bytes())
    fresh_redacted = redact_entry_state(fresh)
    assert fresh_redacted != fresh

    for _ in range(2):
        redacted = registry._entry_memory_state(project_id)
        assert redacted.state == fresh_redacted
        assert (redacted.digest, redacted.version) == (resolved.digest, resolved.version)
        projection = registry.project_context_projection(project_id)
        with monkeypatch.context() as cold:
            # test-contract: seam force the uncached path as the parity oracle
            cold.setattr(entry_history, "_BLOB_STATES", entry_history._BlobStateMemo())
            assert registry.project_context_projection(project_id) == projection
    with registry._project_lock(project_id, "memory", exclusive=False) as project_fd:
        stored = registry._stored_entry_snapshot_locked(project_fd)
    assert stored.state == fresh
