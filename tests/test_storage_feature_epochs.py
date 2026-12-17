from __future__ import annotations

import ast
import asyncio
import io
import json
import tokenize
from pathlib import Path

import pytest

from tests.test_attention import _session
from zeta import storage_format
from zeta.memory.auto import AutoMemoryReconciler
from zeta.project_errors import ProjectRegistryError
from zeta.project_registry import ProjectRegistry
from zeta.skills import SkillCatalog
from zeta.storage_format import StorageFormatError, advance, open_writer
from zeta.tools.registry import ToolRegistry


def test_feature_epochs_are_fixed_int_literals() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "zeta" / "storage_format.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    feature_epochs = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "FEATURE_EPOCHS"
    )
    assert isinstance(feature_epochs.value, ast.Dict)
    for key, value in zip(feature_epochs.value.keys, feature_epochs.value.values):
        key_text = ast.unparse(key)
        source = ast.unparse(value)
        assert isinstance(value, ast.Constant) and type(value.value) is int, (
            f"FEATURE_EPOCHS[{key_text}] must be a fixed int literal, not {source}; "
            "a feature's epoch must not move when WRITER_EPOCH changes"
        )


def _writer_epoch_tokens(path: Path, source: str) -> list[str]:
    # token-level: only real WRITER_EPOCH name references count, not strings or
    # comments. an aliased import still carries the name on its import line.
    return [
        f"{path}:{token.start[0]}"
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.NAME and token.string == "WRITER_EPOCH"
    ]


def test_writer_epoch_token_only_in_storage_format() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src" / "zeta"
    scanned = sorted(source_root.rglob("*.py"))
    assert scanned, f"no python files found under {source_root}"
    violations = [
        hit
        for path in scanned
        if path != source_root / "storage_format.py"
        for hit in _writer_epoch_tokens(path, path.read_text())
    ]
    assert not violations, (
        "WRITER_EPOCH must stay inside src/zeta/storage_format.py. for a feature "
        "gate, compare against FEATURE_EPOCHS[...] / feature_enabled(); for the "
        "writer's own epoch, call storage_format.writer_epoch(). offenders: "
        + ", ".join(violations)
    )


@pytest.mark.parametrize(
    "source",
    [
        # an aliased import cannot hide the name: the import line carries it.
        "from zeta.storage_format import WRITER_EPOCH as epoch\nx = epoch",
        # a direct comparison use.
        "if home_epoch == WRITER_EPOCH: pass",
    ],
)
def test_writer_epoch_token_checker_flags_real_references(
    source: str, tmp_path: Path
) -> None:
    assert _writer_epoch_tokens(tmp_path / "sample.py", source)


def test_writer_epoch_token_checker_ignores_strings_and_comments() -> None:
    source = '"""doc that names WRITER_EPOCH"""\n# WRITER_EPOCH in a comment\n'
    assert not _writer_epoch_tokens(Path("sample.py"), source)


@pytest.mark.parametrize("case", ["repair", "memory", "attention"])
def test_epoch5_home_writes_survive_a_new_writer_epoch(tmp_path, monkeypatch, case):
    advance(tmp_path, expected_epoch=0, target_epoch=5)
    opened = _session(tmp_path)
    opened.store.close()
    monkeypatch.setattr(storage_format, "WRITER_EPOCH", storage_format.WRITER_EPOCH)

    if case == "repair":
        # the real conversation-store constructor repairs a torn tail.
        import zeta.core.store._log as log_module
        from zeta.core.store import ConversationStore

        monkeypatch.setattr(log_module, "WRITER_EPOCH", storage_format.WRITER_EPOCH, raising=False)
        path = opened.store.path
        with path.open("ab") as handle:
            handle.write(b'{"seq": 99, "id": "torn"')
        repaired = ConversationStore(path.parent.parent, session_id=opened.store.session_id)
        try:
            assert list(path.parent.glob("conversation.quarantine.*"))
        finally:
            repaired.close()
        return

    if case == "memory":
        # recovery_committed writes through the real reconciler state path.
        import zeta.memory.auto as auto_module

        monkeypatch.setattr(auto_module, "WRITER_EPOCH", storage_format.WRITER_EPOCH, raising=False)
        registry = ProjectRegistry(tmp_path / "projects")
        project = registry.create_project("memory", "scope", tmp_path)
        registry.initialize_memory(project.project_id)
        lease = open_writer(tmp_path)
        reconciler = AutoMemoryReconciler(
            registry=registry,
            project_id=project.project_id,
            session_id=opened.store.session_id,
            session_dir=opened.store.session_dir,
            invoke=lambda *_args: "unused",
            storage_lease=lease,
        )
        try:
            try:
                asyncio.run(
                    reconciler.recovery_committed(
                        quarantine_id="q1", retained_last_sequence=0, memory_review_required=True
                    )
                )
            except ProjectRegistryError:
                pass
            state_path = opened.store.session_dir / "memory-reconcile.json"
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
            assert state.get("recovery_quarantine_id") == "q1"
        finally:
            asyncio.run(reconciler.close())
        return

    # request_attention is the real non-decision request path and uses the observed epoch.
    from zeta import attention_records

    monkeypatch.setattr(attention_records, "ATTENTION_KIND_EPOCH", storage_format.WRITER_EPOCH, raising=False)
    attention = _session(tmp_path)
    registry_tools = ToolRegistry(
        tmp_path, session_store=attention.store, skill_catalog=SkillCatalog.empty()
    )
    try:
        try:
            result = asyncio.run(
                registry_tools.definitions_by_name["request_attention"].handler(
                    {"title": "answer", "why": "context", "kind": "answer"}
                )
            )
        except (StorageFormatError, ValueError):
            result = {"structuredContent": {"kind": None}}
        assert result["structuredContent"]["kind"] == "answer"
    finally:
        asyncio.run(registry_tools.close())
        attention.store.close()


@pytest.mark.platform
def test_operation_storage_follows_a_collapsed_port_epoch(tmp_path, monkeypatch):
    from zeta.core.session import SessionManager
    from zeta.core.session_operation import OPERATION_FILE, InitialSessionSettings
    from zeta.core.session_operation.transaction import PreparedInitialSession

    # Model a port from 22 to 23, not a migration of an epoch-24 development
    # home. The actual predecessor and epoch must be selected at port time.
    predecessor, collapsed = 22, 23
    operation = storage_format.StorageFeature.IDEMPOTENT_NEW_SESSION
    monkeypatch.setattr(storage_format, "WRITER_EPOCH", collapsed)
    monkeypatch.setitem(storage_format.FEATURE_EPOCHS, operation, collapsed)

    def prepare():
        return PreparedInitialSession(InitialSessionSettings("codex", "offline", str(tmp_path), "ask"))

    advance(tmp_path, expected_epoch=0, target_epoch=predecessor)
    with open_writer(tmp_path) as lease:
        assert lease.observed_epoch == predecessor
        assert not storage_format.feature_enabled(lease.observed_epoch, operation)

    advance(tmp_path, expected_epoch=predecessor)
    assert storage_format.verify(tmp_path, capability=collapsed).writer_epoch == collapsed
    with (
        pytest.raises(StorageFormatError, match="newer than writer capability"),
        open_writer(tmp_path, capability=predecessor),
    ):
        pytest.fail("the predecessor opened the advanced home")
    manager = SessionManager(tmp_path)
    created = asyncio.run(manager.create_or_recover_operation("port-proof", {}, prepare=prepare))
    try:
        marker = manager.sessions_dir / created.generation.session_id / OPERATION_FILE
        assert json.loads(marker.read_bytes())["version"] == 1
    finally:
        created.close()


@pytest.mark.platform
def test_window_ledger_and_publication_require_separate_epochs(tmp_path):
    from zeta.core.session import SessionManager
    from zeta.core.session_files import SessionError
    from zeta.core.session_operation import InitialSessionSettings
    from zeta.core.session_operation.transaction import PreparedInitialSession
    from zeta.core.session_tree_budget import (
        BudgetError,
        BudgetLimits,
        BudgetWindowPolicy,
        SessionTreeBudget,
    )

    feature = storage_format.StorageFeature.SESSION_TREE_BUDGET_WINDOWS
    assert storage_format.FEATURE_EPOCHS[feature] == 25
    ledger_name = "session_tree_budget.json"

    def home_at(home, epoch):
        advance(home, expected_epoch=0, target_epoch=epoch)
        root = home / "sessions" / "root"
        root.mkdir(parents=True)
        return SessionTreeBudget(home, "root", "a" * 32), root / ledger_name

    old, old_sidecar = home_at(tmp_path / "old", 24)
    new, new_sidecar = home_at(tmp_path / "new", 25)
    limits, policy = BudgetLimits(5, 100, 5), BudgetWindowPolicy((70, 90))
    with pytest.raises(BudgetError, match="windows require an advanced storage epoch"):
        old._initialize(limits, window_policy=policy)
    assert not old_sidecar.exists()
    initial = new._initialize(limits, window_policy=policy)
    assert json.loads(new_sidecar.read_bytes())["version"] == 2
    assert asyncio.run(new.snapshot()) == initial
    old_sidecar.write_bytes(new_sidecar.read_bytes())
    with pytest.raises(BudgetError, match="windows require an advanced storage epoch"):
        asyncio.run(old.snapshot())
    assert old_sidecar.read_bytes() == new_sidecar.read_bytes()
    with (
        pytest.raises(StorageFormatError, match="newer than writer capability"),
        open_writer(tmp_path / "new", capability=24),
    ):
        pytest.fail("a predecessor writer opened an epoch-25 home")

    feature = storage_format.StorageFeature.SESSION_TREE_BUDGET_WINDOW_PUBLICATION
    assert storage_format.FEATURE_EPOCHS[feature] == 26
    public_home = tmp_path / "public"
    advance(public_home, expected_epoch=0, target_epoch=26)
    with (
        pytest.raises(StorageFormatError, match="newer than writer capability"),
        open_writer(public_home, capability=25),
    ):
        pytest.fail("a slice 1 writer opened an epoch-26 home")
    wire = {"session_tree_budget": {"request_limit": 5, "token_limit": 100, "provider_turn_limit": 5},
            "session_tree_budget_window": policy.to_wire()}

    def prepare():
        return PreparedInitialSession(InitialSessionSettings("codex", "offline", str(tmp_path), "ask", limits, policy))

    with pytest.raises(SessionError, match="windowed session creation requires an advanced storage epoch"):
        asyncio.run(SessionManager(tmp_path / "new").create_or_recover_operation("window", wire, prepare=prepare))
    manager = SessionManager(public_home)
    operation = asyncio.run(manager.create_or_recover_operation("window", wire, prepare=prepare))
    try:
        assert operation.opened.store.session_dir.joinpath("new-session-operation.json").is_file()
    finally:
        operation.close()
