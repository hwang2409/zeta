from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import pytest

from zeta.memory.entry_store import (
    AddOperation,
    ExpireOperation,
    MemoryEntry,
    MemoryKind,
    MemorySchema,
    MemorySource,
    MissingEntry,
    ResolveOperation,
    SupersedeOperation,
    UpdateOperation,
    apply_operations,
    canonical_state_bytes,
    state_digest,
    state_from_bytes,
    state_to_dict,
    validate_state,
)
from zeta.project_errors import ProjectRegistryError
from zeta.project_registry import ProjectRegistry


def _schema() -> MemorySchema:
    return MemorySchema(
        version=1,
        profile="test",
        kinds=(
            MemoryKind(
                key="state",
                name="State",
                description="Current project state.",
                prompt_mode="recent",
                prompt_priority=80,
                prompt_max_entries=100,
                default_expiry_days=30,
            ),
            MemoryKind(
                key="decisions",
                name="Decisions",
                description="Binding project decisions.",
                prompt_mode="always",
                prompt_priority=90,
                prompt_max_entries=100,
            ),
        ),
    )


def _source(seq: int = 1) -> tuple[MemorySource, ...]:
    return (
        MemorySource(
            session_id="session-1",
            seq_start=seq,
            seq_end=seq,
            origins=("user",),
            observed_at="2026-10-08T12:00:00Z",
            evidence_rank=2,
        ),
    )


def _key(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _registry(tmp_path: Path) -> tuple[ProjectRegistry, str]:
    root = tmp_path / "projects"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = ProjectRegistry(root)
    project = registry.create_project("test", "test", workspace)
    registry.initialize_memory(project.project_id)
    return registry, project.project_id


def _entry_values(registry: ProjectRegistry, project_id: str) -> list[MemoryEntry]:
    state = registry._entry_memory_state(project_id).state
    return [value for value in state.entries.values() if isinstance(value, MemoryEntry)]


def test_entry_operations_are_atomic_and_validate_links(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", "Alpha", _source()),),
        reconciliation_key=_key("add-alpha"),
    )
    entry_id = next(iter(added.state.entries))

    with pytest.raises(ProjectRegistryError, match="entry"):
        registry._compare_and_swap_entries(
            project_id,
            expected_digest=added.digest,
            operations=(
                UpdateOperation(entry_id, _source(2), text="Changed"),
                ResolveOperation("m_missing", _source(2)),
            ),
            reconciliation_key=_key("invalid-group"),
        )

    unchanged = registry._entry_memory_state(project_id)
    assert unchanged.digest == added.digest
    entry = unchanged.state.entries[entry_id]
    assert isinstance(entry, MemoryEntry)
    assert entry.text == "Alpha"

    malformed_entries = dict(unchanged.state.entries)
    malformed_entries[entry_id] = dataclasses.replace(
        entry, superseded_by=("m_00000000000000000000000000000000",)
    )
    with pytest.raises(ProjectRegistryError, match="dangling"):
        validate_state(dataclasses.replace(unchanged.state, entries=malformed_entries))


def test_supersede_creates_reciprocal_links(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("decisions", "Use A.", _source()),),
        reconciliation_key=_key("add-a"),
    )
    old_id = next(iter(added.state.entries))

    result = registry._compare_and_swap_entries(
        project_id,
        expected_digest=added.digest,
        operations=(
            SupersedeOperation(
                (old_id,), "decisions", "Use B.", _source(2)
            ),
        ),
        reconciliation_key=_key("replace-a-with-b"),
    )
    entries = _entry_values(registry, project_id)
    old = next(entry for entry in entries if entry.id == old_id)
    replacement = next(entry for entry in entries if entry.id != old_id)
    assert old.status == "superseded"
    assert old.superseded_by == (replacement.id,)
    assert replacement.supersedes == (old.id,)
    assert result.receipts[0].target_ids == (old.id,)
    assert result.receipts[0].result_ids == (replacement.id,)


def test_entry_cas_rejects_stale_base(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", "First", _source()),),
        reconciliation_key=_key("first"),
    )

    with pytest.raises(ProjectRegistryError, match="digest mismatch"):
        registry._compare_and_swap_entries(
            project_id,
            expected_digest=initial.digest,
            operations=(AddOperation("state", "Stale", _source(2)),),
            reconciliation_key=_key("stale"),
        )


def test_inactive_body_ages_out_after_retention_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.project_memory_history as history

    monkeypatch.setattr(history, "MAX_RETAINED_VERSIONS", 4)
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", "Old body", _source()),),
        reconciliation_key=_key("old"),
    )
    old_id = next(iter(added.state.entries))
    current = registry._compare_and_swap_entries(
        project_id,
        expected_digest=added.digest,
        operations=(SupersedeOperation((old_id,), "state", "New body", _source(2)),),
        reconciliation_key=_key("supersede"),
    )
    replacement_id = next(entry_id for entry_id in current.state.entries if entry_id != old_id)
    assert isinstance(current.state.entries[old_id], MemoryEntry)

    for seq in range(3, 7):
        current = registry._compare_and_swap_entries(
            project_id,
            expected_digest=current.digest,
            operations=(UpdateOperation(replacement_id, _source(seq), text=f"New {seq}"),),
            reconciliation_key=_key(f"update-{seq}"),
        )

    compacted = current.state.entries[old_id]
    assert isinstance(compacted, MissingEntry)
    assert compacted.id == old_id
    assert "Old body" not in json.dumps(state_to_dict(current.state))


def test_memory_accept_and_undo_target_entry_ids(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", "Automatic", _source()),),
        reconciliation_key=_key("automatic"),
    )
    entry_id = next(iter(added.state.entries))

    accepted = registry._accept_memory_entry(project_id, entry_id)
    accepted_entry = accepted.state.entries[entry_id]
    assert isinstance(accepted_entry, MemoryEntry)
    assert accepted_entry.automatic is True
    assert accepted_entry.accepted_by == "user"
    assert accepted_entry.accepted_at is not None

    undone = registry._undo_memory_entry(project_id, entry_id)
    restored = undone.state.entries[entry_id]
    assert isinstance(restored, MemoryEntry)
    assert restored.accepted_at is None
    assert restored.accepted_by is None
    assert undone.receipts[0].target_ids == (entry_id,)


def test_resolve_and_expire_transition_active_entries(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(
            AddOperation("state", "Open work", _source()),
            AddOperation("state", "Temporary state", _source()),
        ),
        reconciliation_key=_key("two-active-entries"),
    )
    first_id, second_id = added.state.entries

    transitioned = registry._compare_and_swap_entries(
        project_id,
        expected_digest=added.digest,
        operations=(
            ResolveOperation(first_id, _source(2)),
            ExpireOperation(second_id, "validity window ended"),
        ),
        reconciliation_key=_key("two-transitions"),
    )

    first = transitioned.state.entries[first_id]
    second = transitioned.state.entries[second_id]
    assert isinstance(first, MemoryEntry) and first.status == "resolved"
    assert isinstance(second, MemoryEntry) and second.status == "expired"
    assert [receipt.type for receipt in transitioned.receipts] == ["resolve", "expire"]


def test_reconciliation_key_deduplicates_entry_transaction(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    key = _key("same-range-and-fragment")
    first = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", "Only once", _source()),),
        reconciliation_key=key,
    )
    repeated = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", "Must not apply", _source()),),
        reconciliation_key=key,
    )

    assert first.changed is True
    assert repeated.changed is False
    assert repeated.version == first.version
    assert repeated.state == first.state
    assert len(repeated.state.entries) == 1


def test_entry_cas_reads_each_retained_manifest_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.project_memory_history as history

    monkeypatch.setattr(history, "MAX_RETAINED_VERSIONS", 6)
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", "State 1", _source()),),
        reconciliation_key=_key("rec-1"),
    )
    entry_id = next(iter(added.state.entries))
    current = added
    versions_by_key = {_key("rec-1"): added.version}
    for seq in range(2, 6):
        key = _key(f"rec-{seq}")
        current = registry._compare_and_swap_entries(
            project_id,
            expected_digest=current.digest,
            operations=(UpdateOperation(entry_id, _source(seq), text=f"State {seq}"),),
            reconciliation_key=key,
        )
        versions_by_key[key] = current.version

    project_root = registry.root / project_id
    pointer_before = json.loads((project_root / "memory-current.json").read_text())
    history_before = pointer_before["history"]
    assert len(history_before) == 6
    versions_dir = project_root / "memory-versions" / "versions"
    versions_stat = versions_dir.stat()
    versions_dir_id = (versions_stat.st_dev, versions_stat.st_ino)

    opened_manifests: list[str] = []
    real_open = os.open

    def record_manifest_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]
        dir_fd = kwargs.get("dir_fd")
        if isinstance(dir_fd, int) and isinstance(path, str) and path.endswith(".json"):
            info = os.fstat(dir_fd)
            if (info.st_dev, info.st_ino) == versions_dir_id:
                opened_manifests.append(path)
        return fd

    # test-contract: complexity prove CAS reads each retained manifest at most once
    monkeypatch.setattr(os, "open", record_manifest_open)

    published = registry._compare_and_swap_entries(
        project_id,
        expected_digest=current.digest,
        operations=(UpdateOperation(entry_id, _source(6), text="State 6"),),
        reconciliation_key=_key("rec-6"),
    )
    assert published.changed is True
    assert Counter(opened_manifests) == {f"{version}.json": 1 for version in history_before}
    assert opened_manifests == [f"{version}.json" for version in reversed(history_before)]

    pointer_after = json.loads((project_root / "memory-current.json").read_text())
    assert pointer_after["current"] == published.version
    assert pointer_after["history"] == [*history_before[1:], published.version]
    assert not (versions_dir / f"{history_before[0]}.json").exists()

    opened_manifests.clear()
    duplicate_key = _key("rec-4")
    duplicate = registry._compare_and_swap_entries(
        project_id,
        expected_digest=current.digest,
        operations=(UpdateOperation(entry_id, _source(7), text="Must not apply"),),
        reconciliation_key=duplicate_key,
    )
    assert duplicate.changed is False
    assert duplicate.version == versions_by_key[duplicate_key]
    assert duplicate.digest == published.digest
    expected_reverse_prefix = [
        f"{version}.json"
        for version in reversed(pointer_after["history"])
    ]
    stop_index = expected_reverse_prefix.index(f"{versions_by_key[duplicate_key]}.json")
    assert opened_manifests == expected_reverse_prefix[: stop_index + 1]
    assert Counter(opened_manifests) == {
        name: 1 for name in expected_reverse_prefix[: stop_index + 1]
    }


def test_old_state_preserves_unknown_expiry_provenance(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(
            AddOperation(
                "state",
                "Legacy state",
                _source(),
                expires_at="2026-11-07T12:00:00.000000Z",
            ),
        ),
        reconciliation_key=None,
        now="2026-10-08T12:00:00Z",
    )
    raw = state_to_dict(added.state)
    entry_raw = next(iter(raw["entries"].values()))  # type: ignore[union-attr]
    assert isinstance(entry_raw, dict)
    entry_raw.pop("expiry_is_default", None)

    old_payload = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    restored = state_from_bytes(old_payload)
    original_digest = hashlib.sha256(old_payload).hexdigest()
    assert canonical_state_bytes(restored) == old_payload
    assert state_digest(restored) == original_digest
    entry = next(iter(restored.entries.values()))
    assert isinstance(entry, MemoryEntry)
    assert entry.expiry_is_default is None

    updated, _ = apply_operations(
        restored,
        (UpdateOperation(entry.id, _source(2)),),
        reconciliation_key=None,
        automatic=True,
        now="2026-10-09T00:00:00Z",
    )
    updated_entry = updated.entries[entry.id]
    assert isinstance(updated_entry, MemoryEntry)
    assert updated_entry.expires_at == "2026-11-07T12:00:00.000000Z"
    assert updated_entry.expiry_is_default is None


def test_widened_secret_detector_redacts_stored_entries_on_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from zeta.memory import safety

    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    text = "gateway credential sentinel-credential-123 for staging"
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("state", text, _source()),),
        reconciliation_key=_key("add"),
    )
    entry_id = next(iter(added.state.entries))
    pattern = re.compile(r"\bsentinel-credential-123\b")
    # test-contract: seam simulate a future detector without shipping new patterns
    monkeypatch.setattr(safety, "_SECRET_PATTERNS", (*safety._SECRET_PATTERNS, pattern))
    # test-contract: seam apply the same simulated pattern to redaction
    monkeypatch.setattr(safety, "_TOKEN_PATTERNS", (*safety._TOKEN_PATTERNS, pattern))

    try:
        loaded = registry._entry_memory_state(project_id)
    except ProjectRegistryError as exc:
        pytest.fail(f"widening the detector must not prevent reading memory: {exc}")
    expected = "gateway credential [secret omitted] for staging"
    assert loaded.state.entries[entry_id].text == expected
    assert (loaded.digest, loaded.version) == (added.digest, added.version)
    projection, error = registry.memory_transactions.read_for_context(project_id)
    assert error is None
    assert expected in projection.mirror_files()["state"]
    assert expected in registry._entry_memory_mirrors(project_id)["state"]
    mirror = registry.root / project_id / "memory" / "state.md"
    assert expected in mirror.read_text()
    assert "sentinel-credential-123" not in mirror.read_text()
    assert "redacted" in caplog.text
    assert "sentinel-credential-123" not in caplog.text

    resolved = registry._compare_and_swap_entries(
        project_id,
        expected_digest=loaded.digest,
        operations=(ResolveOperation(entry_id, _source(2)),),
        reconciliation_key=_key("resolve"),
    )
    assert resolved.state.entries[entry_id].status == "resolved"
    assert resolved.state.entries[entry_id].text == expected
    _, before, after = registry._entry_memory_version(project_id, resolved.version)
    assert before.entries[entry_id].text == after.entries[entry_id].text == expected
    undone = registry._undo_entry_transaction(project_id, resolved.version)
    assert undone.state.entries[entry_id].status == "active"
    assert undone.state.entries[entry_id].text == expected
    monkeypatch.undo()
    assert registry._entry_memory_state(project_id).state.entries[entry_id].text == text


def test_entry_state_is_canonical_bounded_and_uses_shared_secret_safety(
    tmp_path: Path,
) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    assert state_from_bytes(canonical_state_bytes(initial.state)) == initial.state

    with pytest.raises(ProjectRegistryError, match="secret"):
        registry._compare_and_swap_entries(
            project_id,
            expected_digest=initial.digest,
            operations=(
                AddOperation(
                    "state",
                    "api_key=abcdefghijklmnopqrstuvwxyz",
                    _source(),
                ),
            ),
            reconciliation_key=_key("secret"),
        )
    with pytest.raises(ProjectRegistryError, match="entry text"):
        registry._compare_and_swap_entries(
            project_id,
            expected_digest=initial.digest,
            operations=(AddOperation("state", "x" * 4097, _source()),),
            reconciliation_key=_key("oversized"),
        )
    with pytest.raises(ProjectRegistryError, match="outside supplied evidence"):
        registry._compare_and_swap_entries(
            project_id,
            expected_digest=initial.digest,
            operations=(AddOperation("state", "Wrong range", _source(2)),),
            reconciliation_key=_key("wrong-evidence"),
            evidence=("session-1", 1, 1),
        )


def test_no_public_path_can_create_or_activate_format_two(tmp_path: Path) -> None:
    registry, project_id = _registry(tmp_path)
    registry.update_memory(project_id, {"state.md": "# Current state\nformat one\n"})
    snapshot = registry.memory_snapshot(project_id)
    registry.compare_and_swap_memory(
        project_id,
        expected_digest=snapshot.digest,
        updates={"backlog.md": "# Backlog\nstill format one\n"},
        provenance={"session_id": "session-1", "seq_start": 1, "seq_end": 1},
    )
    source_workspace = tmp_path / "source-workspace"
    source_workspace.mkdir()
    source_registry = ProjectRegistry(tmp_path / "source-projects")
    source_project = source_registry.create_project(
        "source", "source", source_workspace
    )
    source_registry.update_memory(
        source_project.project_id, {"brief.md": "# Brief\nimported format one\n"}
    )
    before_import = registry.memory_snapshot(project_id)
    registry.import_memory(
        project_id,
        source_registry.export_memory(source_project.project_id),
        expected_digest=before_import.digest,
    )

    pointer = json.loads(
        (registry.root / project_id / "memory-current.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (
            registry.root
            / project_id
            / "memory-versions"
            / "versions"
            / f"{pointer['current']}.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest.get("format", 1) == 1
    assert isinstance(manifest["snapshot"], dict)
    assert not any(
        name.startswith(("entry_memory", "create_entry_memory"))
        for name in dir(registry)
    )

    fixture = registry._create_entry_memory_for_test(project_id, _schema())
    assert fixture.state.format == 2


@pytest.mark.parametrize("step", ["snapshot", "manifest", "publish"])
def test_entry_store_crash_publication_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())

    def fail_at(actual: str) -> None:
        if actual == step:
            raise OSError("injected publication failure")

    monkeypatch.setattr(registry, "_memory_transaction_step", fail_at)
    with pytest.raises(OSError, match="injected"):
        registry._compare_and_swap_entries(
            project_id,
            expected_digest=initial.digest,
            operations=(AddOperation("state", "Published", _source()),),
            reconciliation_key=_key(f"crash-{step}"),
        )

    visible = registry._entry_memory_state(project_id).state
    entries = [entry for entry in visible.entries.values() if isinstance(entry, MemoryEntry)]
    assert [entry.text for entry in entries] == (["Published"] if step == "publish" else [])

@pytest.mark.parametrize("invalid_rank", [0, 7, True])
def test_memory_source_evidence_rank_is_canonical_and_bounded(
    tmp_path: Path, invalid_rank: object
) -> None:
    registry, project_id = _registry(tmp_path)
    initial = registry._create_entry_memory_for_test(project_id, _schema())
    added = registry._compare_and_swap_entries(
        project_id,
        expected_digest=initial.digest,
        operations=(AddOperation("decisions", "Use Postgres.", _source()),),
        reconciliation_key=_key("ranked-source"),
    )
    entry = next(
        value for value in added.state.entries.values() if isinstance(value, MemoryEntry)
    )
    encoded = canonical_state_bytes(added.state)
    assert json.loads(encoded)["entries"][entry.id]["sources"][0]["evidence_rank"] == 2
    assert state_from_bytes(encoded) == added.state

    invalid_source = dataclasses.replace(entry.sources[0], evidence_rank=invalid_rank)
    invalid_entry = dataclasses.replace(entry, sources=(invalid_source,))
    invalid_state = dataclasses.replace(
        added.state, entries={entry.id: invalid_entry}
    )
    with pytest.raises(ProjectRegistryError, match="entry source"):
        canonical_state_bytes(invalid_state)


@pytest.mark.parametrize(
    ("text", "expected", "secret"),
    [
        (
            "api_key = sk_exampleabcdefghijklmnopqrstuvwx1234",
            "[secret omitted]",
            "sk_exampleabcdefghijklmnopqrstuvwx1234",
        ),
        (
            "use token=ghp_abcdefghijklmnopqrstuvwx now",
            "use token=[secret omitted] now",
            "ghp_abcdefghijklmnopqrstuvwx",
        ),
        (
            "secret: AKIAABCDEFGHIJKLMNOP end",
            "[secret omitted] end",
            "AKIAABCDEFGHIJKLMNOP",
        ),
        (
            "key AKIAABCDEFGHIJKLMNOP and password=hunter22",
            "key [secret omitted] and [secret omitted]",
            "hunter22",
        ),
        (
            "API_KEY=sk_live_abcdefghijklmnopqrst;PASSWORD: hunter2",
            "[secret omitted]",
            "hunter2",
        ),
        ("nothing here", "nothing here", ""),
    ],
)
def test_redact_secrets_overlapping_patterns_yield_one_clean_marker(
    text: str, expected: str, secret: str
) -> None:
    from zeta.memory.safety import REDACTED_SECRET, redact_secrets

    redacted = redact_secrets(text)
    assert redacted == expected
    marker_fragments = {
        REDACTED_SECRET[i : i + 4] for i in range(len(REDACTED_SECRET) - 3)
    }
    leaked = [
        fragment
        for fragment in (secret[i : i + 4] for i in range(len(secret) - 3))
        if fragment in redacted and fragment not in marker_fragments
    ]
    assert leaked == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('use password="fake words"; next', 'use [secret omitted]; next'),
        ("use password='fake \"words\"'; next", 'use [secret omitted]; next'),
        (r'use password="fake \"words"; next', 'use [secret omitted]; next'),
        (r'use password="fake words\\"; next', 'use [secret omitted]; next'),
        ("use password='fake words\nmore text", 'use [secret omitted]'),
        ('use password="fake words\\', 'use [secret omitted]'),
        ('password=bare;secret="fake words" next', '[secret omitted] next'),
        ("password=\"fake secret='words\" next", '[secret omitted] next'),
    ],
)
def test_redact_secrets_quoted_assignments(text: str, expected: str) -> None:
    from zeta.memory.safety import redact_secrets

    assert redact_secrets(text) == expected


_SK_DASH_KEYS = [
    "sk-test-0000000000000000",
    "sk-proj-AbCdEfGhIjKlMnOpQrStUv0123456789",
    "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx-0123456789_ab",
]


@pytest.mark.parametrize("key", _SK_DASH_KEYS)
@pytest.mark.parametrize("template", ["{}", "use {} now", "{}\nnext line", "first\n{}"])
def test_dash_style_sk_keys_are_detected_and_redacted(key: str, template: str) -> None:
    from zeta.memory.safety import REDACTED_SECRET, contains_secret, redact_secrets

    text = template.format(key)
    assert redact_secrets(text) == template.format(REDACTED_SECRET)
    assert contains_secret(text)


@pytest.mark.parametrize(
    "text",
    [
        "task-abcdefghijklmnopqrstu",
        "risk-assessment-framework-v2",
        "desk-0123456789abcdefgh",
        "sk-abc",
    ],
)
def test_sk_lookalikes_are_not_secrets(text: str) -> None:
    from zeta.memory.safety import contains_secret, redact_secrets

    assert redact_secrets(text) == text
    assert not contains_secret(text)


@pytest.mark.parametrize(
    ("sensitive", "prefix", "suffix"),
    [
        pytest.param("DB_PASSWORD=hunter2hunter2", "export ", "", id="db-password"),
        pytest.param("APP_API_KEY = obviously-fake", "", " next", id="prefixed-api-key"),
        pytest.param("xoxb-" + "0-" + "fake" * 5, "token ", ";", id="slack-bot"),
        pytest.param("xoxp-" + "0-" + "fake" * 5, "token ", ";", id="slack-user"),
        pytest.param("xapp-" + "1-" + "fake" * 5, "token ", ";", id="slack-app"),
        pytest.param("xoxa-" + "0-" + "fake" * 5, "", "", id="slack-legacy-app"),
        pytest.param("xoxc-" + "0-" + "fake" * 5, "", "", id="slack-browser"),
        pytest.param("xoxr-" + "0-" + "fake" * 5, "", "", id="slack-legacy-refresh"),
        pytest.param("xoxs-" + "0-" + "fake" * 5, "", "", id="slack-legacy-session"),
        pytest.param("xoxe-" + "1-" + "fake" * 5, "", "", id="slack-refresh"),
        pytest.param("xoxe.xoxb-" + "1-" + "fake" * 5, "", "", id="slack-rotating"),
        pytest.param("sk-learn-" + "0" * 20, "use ", ".", id="sk-learn-with-digits"),
        pytest.param(
            "sk-learn-pipeline-" + "fakejqwz" * 4, "", "", id="sk-learn-provider-length",
        ),
        pytest.param(
            "sk-learn-prefix-" + "notalive" * 7 + "fakekey", "", "", id="sk-learn-long-key",
        ),
        pytest.param(
            "sk-learn-" + "publications-collection-appendix", "", "", id="sk-learn-above-cap",
        ),
        pytest.param(
            "sk-learn-" + "documentation-draft-notes", "", "", id="sk-learn-long-segment",
        ),
        pytest.param(
            "sk-learn-" + "pipeline-tuning--notes", "", "", id="sk-learn-double-hyphen",
        ),
        pytest.param(
            "sk-learn-" + "pipeline-FAKE0-notes", "", "", id="sk-learn-mixed-case-digit",
        ),
        pytest.param(None, "sk-learn-publications-collection-summary", "", id="prose-at-cap"),
        pytest.param(None, "use sk-learn-pipeline-tuning-notes here", "", id="prose-slug"),
        pytest.param(None, "password rotation and token budget", "", id="ordinary-words"),
        pytest.param(None, "token xoxb-example", "", id="short-slack-lookalike"),
    ],
)
def test_secret_detector_assignments_and_token_lookalikes(
    sensitive: str | None, prefix: str, suffix: str
) -> None:
    from zeta.memory.safety import REDACTED_SECRET, contains_secret, redact_secrets

    text = prefix + (sensitive or "") + suffix
    expected = prefix + (REDACTED_SECRET if sensitive is not None else "") + suffix
    assert contains_secret(text) is (sensitive is not None)
    assert redact_secrets(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"api_key": "fake_value_one"}', '{"[secret omitted]}'),
        ("{'password': 'fakepass'}", "{'[secret omitted]}"),
        ('{"access_token":"tok_fake1234567890"}', '{"[secret omitted]}'),
        ('{"client_secret": "fake-secret-9999"}', '{"[secret omitted]}'),
        ("export AWS_SECRET_ACCESS_KEY=fakeAWSsecret", "export [secret omitted]"),
        ("secret_key=fake next", "[secret omitted] next"),
        ("gho_" + "f" * 36, "[secret omitted]"),
        ("token ghs_" + "0" * 36 + ".", "token [secret omitted]."),
        ("GHP_" + "a" * 36, "[secret omitted]"),
        ("ASIA" + "FAKE" * 4 + " expires", "[secret omitted] expires"),
    ],
)
def test_quoted_keys_key_suffixes_and_session_tokens_are_secrets(
    text: str, expected: str
) -> None:
    from zeta.memory.safety import contains_secret, redact_secrets

    assert contains_secret(text)
    assert redact_secrets(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "the token_count is 5",
        "api_key_name = 'x'",
        "access_token_count = 5",
        "client_secret_name = 'x'",
        "secretary = 'x'",
        "password_hint: required",
        "secrets: inherit",
        "the secret key: rotate it",
        'case "password":\n    pass',
        'headers = {"password_field": name}',
        "ghost_writer_function_name_here",
        "GHS_SOMETHING_CONSTANT_NAME",
        "GHO_ACCOUNT_CONFIGURATION_VALUE",
        "ASIAN_FOOD_CATEGORY_LONG",
    ],
)
def test_key_name_lookalikes_are_not_secrets(text: str) -> None:
    from zeta.memory.safety import contains_secret, redact_secrets

    assert not contains_secret(text)
    assert redact_secrets(text) == text


_JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    ".eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ"
    ".SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"token {_JWT} expired", "token [secret omitted] expired"),
        (f'{{"access_token_jwt": "{_JWT}"}}', '{"access_token_jwt": "[secret omitted]"}'),
        (f"Authorization: Bearer {_JWT}", "Authorization: Bearer [secret omitted]"),
        (
            "authorization: bearer abcDEF0123456789opaque_tok",
            "authorization: bearer [secret omitted]",
        ),
        (
            "Bearer dGhpcyBpcyBhIGxvbmcgdG9rZW4=; next",
            "Bearer [secret omitted]; next",
        ),
    ],
)
def test_jwt_and_bearer_tokens_are_detected_and_redacted(
    text: str, expected: str
) -> None:
    from zeta.memory.safety import contains_secret, redact_secrets

    assert redact_secrets(text) == expected
    assert contains_secret(text)


@pytest.mark.parametrize(
    "text",
    [
        "version 1.2.3 and 10.20.30",
        "zeta.server.handlers.session_history",
        "eyJ",
        "eyJhbGc.abcd.efgh",
        "see docs.example-company.com/path",
        "id 123e4567-e89b-12d3-a456-426614174000",
        "Bearer short",
        "the bearer of bad news",
    ],
)
def test_jwt_and_bearer_lookalikes_are_not_secrets(text: str) -> None:
    from zeta.memory.safety import contains_secret, redact_secrets

    assert redact_secrets(text) == text
    assert not contains_secret(text)
