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
@pytest.mark.asyncio
async def test_main_epoch_16_advances_all_final_shapes_to_17(tmp_path):
    from dataclasses import asdict

    from tests.test_notification_context_registry import (
        TASK,
        _register,
        _rows,
        _task_catalog,
    )
    from tests.test_session_tree_budget_windows import _MIDNIGHT, Clock
    from zeta.core.session import SessionManager
    from zeta.core.session_operation import OPERATION_FILE, InitialSessionSettings
    from zeta.core.session_operation.transaction import PreparedInitialSession
    from zeta.core.session_tree_budget import (
        BudgetLimits,
        BudgetWindowPolicy,
        SessionTreeBudget,
    )
    from zeta.core.store import ConversationStore

    predecessor, port = 16, 17
    # main's tool timing took port + 1; the telemetry port (port + 2) owns SESSION_INCARNATION only;
    # attention message replies took port + 3; child-run spawn took port + 4.
    assert storage_format.writer_epoch() == port + 4
    feature = storage_format.StorageFeature
    shipped = {
        feature.SESSION_TREE_BUDGET,
        feature.DELIVERY_TOOL_POLICY,
        feature.DELIVERY_TOOL_POLICY_ACCEPTANCE,
        feature.DELIVERY_TOOL_POLICY_DEFERRED,
        feature.DELIVERY_TOOL_POLICY_CHILD,
        feature.NOTIFICATION_CONTEXT,
        feature.STAGED_NOTIFICATION_CONTEXT,
    }
    assert {key for key, epoch in storage_format.FEATURE_EPOCHS.items() if epoch == predecessor} == shipped
    assert {key for key, epoch in storage_format.FEATURE_EPOCHS.items() if epoch == port} == {
        feature.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION,
        feature.IDEMPOTENT_NEW_SESSION,
        feature.SESSION_TREE_BUDGET_WINDOWS,
    }
    assert {key: epoch for key, epoch in storage_format.FEATURE_EPOCHS.items() if port < epoch <= port + 4} == {
        feature.TOOL_TIMING: port + 1,
        feature.SESSION_INCARNATION: port + 2,
        feature.ATTENTION_MESSAGE_REPLY: port + 3,
        feature.IDEMPOTENT_CHILD_RUN_SPAWN: port + 4,
    }
    limits, policy = BudgetLimits(5, 100, 5), BudgetWindowPolicy((70, 90))
    wire = {"session_tree_budget": asdict(limits), "session_tree_budget_window": policy.to_wire()}

    def prepare(window=None):
        return PreparedInitialSession(InitialSessionSettings("codex", "offline", str(tmp_path), "ask", limits, window))

    advance(tmp_path, expected_epoch=0, target_epoch=predecessor)
    import subprocess
    import sys

    from tests.support.owned import hang_guard

    session_dir = tmp_path / "sessions" / "root"
    # A subprocess pinned to the predecessor epoch owns the lease until it exits.
    write_epoch_16 = r'''
import asyncio, json, sys
from pathlib import Path
import pytest
from tests.test_notification_context_registry import TASK, _register, _rows, _task_catalog
from zeta.core.session_tree_budget import BudgetError, BudgetLimits, BudgetWindowPolicy, SessionTreeBudget
from zeta.core.store import ConversationStore
from zeta.storage_format import StorageFormatError, advance

async def run(home):
    legacy_dir = home / "sessions" / "legacy-budget"
    legacy_dir.mkdir(parents=True)
    legacy = SessionTreeBudget(home, legacy_dir.name, "a" * 32)
    await legacy.create(BudgetLimits(5, 100, 5))
    store = await asyncio.to_thread(ConversationStore, home / "sessions", session_id="root")
    try:
        owner = SessionTreeBudget(home, store.session_id, store.execution_lease.epoch)
        with pytest.raises(BudgetError, match="windows require an advanced storage epoch"):
            await owner.create(BudgetLimits(5, 100, 5), window_policy=BudgetWindowPolicy((70, 90)))
        assert not (store.session_dir / "session_tree_budget.json").exists()
        await asyncio.to_thread(_task_catalog, store, [TASK])
        receipt = await _register(store)
        assert _rows(store)[0]["data"]["version"] == 1
        with pytest.raises(StorageFormatError, match="active writers"):
            await asyncio.to_thread(advance, home, expected_epoch=16, target_epoch=17)
        print(json.dumps(receipt))
    finally:
        await asyncio.to_thread(store.close)

asyncio.run(run(Path(sys.argv[1])))
'''
    completed = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-c", write_epoch_16, str(tmp_path)],
        check=False, capture_output=True, text=True, timeout=hang_guard(),
    )
    assert completed.returncode == 0, completed.stderr

    old_receipt = json.loads(completed.stdout)
    legacy_path = session_dir.parent / "legacy-budget" / "session_tree_budget.json"
    legacy_bytes = legacy_path.read_bytes()
    clock = Clock()

    await asyncio.to_thread(advance, tmp_path, expected_epoch=predecessor, target_epoch=port)
    assert storage_format.verify(tmp_path).writer_epoch == port
    with pytest.raises(StorageFormatError, match="newer than writer capability 16"):
        await asyncio.to_thread(open_writer, tmp_path, capability=predecessor)
    legacy = SessionTreeBudget(tmp_path, legacy_path.parent.name, "a" * 32)
    assert BudgetLimits.from_counters((await legacy.snapshot()).limits) == limits
    assert legacy_path.read_bytes() == legacy_bytes
    reopened = await asyncio.to_thread(ConversationStore, session_dir.parent, session_id=session_dir.name)
    try:
        assert await _register(reopened, terminal_association=True) == {
            **old_receipt, "duplicate": True, "status": "registered",
        }
        other = "task-000000000002"
        await asyncio.to_thread(_task_catalog, reopened, [TASK, other])
        await _register(reopened, task=other, terminal_association=True)
        assert _rows(reopened)[1]["data"]["version"] == 2
        budget = SessionTreeBudget(tmp_path, reopened.session_id, reopened.execution_lease.epoch, clock=clock)
        await budget.create(limits, window_policy=policy)
        assert json.loads((session_dir / "session_tree_budget.json").read_bytes())["version"] == 2
        clock.now = _MIDNIGHT
        (event,) = await budget._pending_window_events()
        assert not (await reopened.append_budget_window_event_async(event)).duplicate
    finally:
        reopened.close()

    manager = await asyncio.to_thread(SessionManager, tmp_path)
    try:
        for version, params, window in ((1, {}, None), (2, wire, policy)):
            created = await manager.create_or_recover_operation(
                f"epoch-proof-{version}", params, prepare=lambda window=window: prepare(window),
            )
            try:
                artifact = created.opened.store.session_dir / OPERATION_FILE
                assert json.loads(artifact.read_bytes())["version"] == version
            finally:
                created.close()
    finally:
        manager._storage_lease.close()


def test_idempotent_child_run_spawn_fixed_at_shared_epoch_21() -> None:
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
    literal_epochs = {
        ast.unparse(key): value.value
        for key, value in zip(feature_epochs.value.keys, feature_epochs.value.values)
        if isinstance(value, ast.Constant) and type(value.value) is int
    }
    feature = storage_format.StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN
    assert literal_epochs["StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN"] == 21
    assert storage_format.FEATURE_EPOCHS[feature] == 21
    assert storage_format.writer_epoch() == 21
    assert not storage_format.feature_enabled(20, feature)
    assert storage_format.feature_enabled(21, feature)
    upgrade = storage_format.storage_upgrade(20)
    assert upgrade is not None
    assert upgrade.target_epoch == 21
    assert upgrade.features == (feature,)
