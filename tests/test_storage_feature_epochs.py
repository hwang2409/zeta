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
from zeta.memory.auto_storage import AutoMemoryStorage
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
        reconciler = AutoMemoryReconciler(
            registry=registry,
            project_id=project.project_id,
            session_id=opened.store.session_id,
            session_dir=opened.store.session_dir,
            invoke=lambda *_args: "unused",
            storage=AutoMemoryStorage(open_writer(tmp_path)),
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
                    {"ask": "answer", "why": "context", "kind": "answer"}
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
    # attention message replies took port + 3; shared epoch 21 (port + 4) owns
    # RELAY_ASSIGNMENT_SENDERS, MCP_MEMORY_EXCLUSION, and IDEMPOTENT_CHILD_RUN_SPAWN;
    # epoch 22 (port + 5) owns SESSION_TREE_BUDGET_RESIDENT_V1; epoch 23 (port + 6) owns
    # SESSION_TREE_BUDGET_MUTATION; epoch 24 (port + 7) owns EVICTION_VIEW_ZLIB;
    # epoch 25 (port + 8) owns OPENAI_ACCOUNTS; epoch 26 (port + 9) owns
    # SESSION_TREE_BUDGET_RESIDENT_CEILINGS; epoch 27 (port + 10) owns MODEL_CATALOG_TERMINAL_ERROR;
    # epoch 28 (port + 11) owns REPLY_CAUSE; epoch 29 (port + 12) owns ATTENTION_DEFAULT;
    # epoch 30 (port + 13) owns CATALOG_LOGIN_ID and MODEL_LISTING;
    # epoch 32 (port + 15) owns INBOX_RETIREMENT (31 is unassigned);
    # epoch 33 (port + 16) owns FLEET_DELIVERY; epoch 34 (port + 17) owns CHILD_NOTICE_DISPOSITION;
    # epoch 35 (port + 18) owns CHILD_CANCEL_REASON; epoch 36 (port + 19) owns COMPACT_COMPLETION_MIRROR;
    # epoch 37 (port + 20) owns WEB_DEVICES, ACCOUNT_POOL, and ACCOUNT_FAILOVER;
    # epoch 38 (port + 21) owns CHILD_PARK and WATCH_INPUT.
    assert storage_format.writer_epoch() == port + 21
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
    post_port = {key: epoch for key, epoch in storage_format.FEATURE_EPOCHS.items() if epoch > port}
    assert post_port == {
        feature.TOOL_TIMING: port + 1,
        feature.SESSION_INCARNATION: port + 2,
        feature.ATTENTION_MESSAGE_REPLY: port + 3,
        feature.RELAY_ASSIGNMENT_SENDERS: port + 4,
        feature.MCP_MEMORY_EXCLUSION: port + 4,
        feature.IDEMPOTENT_CHILD_RUN_SPAWN: port + 4,
        feature.SESSION_TREE_BUDGET_RESIDENT_V1: port + 5,
        feature.SESSION_TREE_BUDGET_MUTATION: port + 6,
        feature.EVICTION_VIEW_ZLIB: port + 7,
        feature.OPENAI_ACCOUNTS: port + 8,
        feature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS: port + 9,
        feature.MODEL_CATALOG_TERMINAL_ERROR: port + 10,
        feature.REPLY_CAUSE: port + 11,
        feature.ATTENTION_DEFAULT: port + 12,
        feature.CATALOG_LOGIN_ID: port + 13,
        feature.MODEL_LISTING: port + 13,
        feature.INBOX_RETIREMENT: port + 15,
        feature.FLEET_DELIVERY: port + 16,
        feature.CHILD_NOTICE_DISPOSITION: port + 17,
        feature.CHILD_CANCEL_REASON: port + 18,
        feature.COMPACT_COMPLETION_MIRROR: port + 19,
        feature.WEB_DEVICES: port + 20,
        feature.ACCOUNT_POOL: port + 20,
        feature.ACCOUNT_FAILOVER: port + 20,
        feature.CHILD_PARK: port + 21,
        feature.WATCH_INPUT: port + 21,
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


@pytest.mark.asyncio
async def test_epoch20_preserves_inert_legacy_relay_authority_and_disables_sender_feature(tmp_path, caplog):
    from tests.support.fake_backend import FakeBackend
    from tests.support.server_client import open_serve_tcp, request
    from tests.test_relay_inbox import _message
    from zeta.core.session import SessionManager
    from zeta.project_inbox import ProjectInbox
    from zeta.server import ZetaServer

    feature = storage_format.StorageFeature.RELAY_ASSIGNMENT_SENDERS
    assert storage_format.FEATURE_EPOCHS[feature] == 21
    advance(tmp_path, expected_epoch=0, target_epoch=20)

    def seed():
        registry = ProjectRegistry(tmp_path / "projects")
        manager = SessionManager(tmp_path)
        try:
            project = registry.create_project("test", "epoch 20", tmp_path).project_id
            opened = manager.create(provider="codex", model="offline", cwd=tmp_path, project_id=project)
            path = opened.store.session_dir / "meta.json"
            sid = opened.metadata.session_id
            opened.store.close()
            path.write_text(json.dumps(json.loads(path.read_text()) | {"relay_authority": "trusted_assignment"}))
            return project, sid, path
        finally:
            manager._storage_lease.close()
            registry._storage_lease.close()

    project, sid, path = await asyncio.to_thread(seed)
    server = ZetaServer(home=tmp_path, cwd=tmp_path, port=0, provider="codex", auto_memory=False,
                        backend_factory=lambda *_: (FakeBackend([]), "offline"))
    try:
        await server.start()
        reader, writer = await open_serve_tcp(server)
        try:
            async def rpc(method, params):
                return (await request(reader, writer, method, method, params))[-1]

            hello = await rpc("hello", {"protocol_version": "1.2", "features": [
                "resume_attach", "relay_assignment_senders_v1",
            ]})
            assert "relay_assignment_senders_v1" not in hello["result"]["capabilities"]["features"]
            params = {"session_id": sid}
            session = (await rpc("resume", params))["result"]["session"]
            assert session["relay_authority"] == "information" and "relay_assignment_senders" not in session
            assert "relay_assignment_senders" not in (await rpc("session_settings", params))["result"]
            update = await rpc("set_settings", params | {"relay_assignment_senders": ["remote/p/A"]})
            assert update["error"]["code"] == -32602
            assert storage_format.storage_upgrade(20).notice() in update["error"]["message"]
            loop = server.controllers.attached().runtime.loop
            assert await loop.slash_relay_authority("set remote/p/A") == storage_format.storage_upgrade(20).notice()
            assert "result" in await rpc("rename_session", params | {"name": "preserve legacy"})
            inbox = ProjectInbox(server.manager.project_registry, sessions_root=tmp_path / "sessions")
            message = _message(project, project) | {"to_session_id": sid}
            await asyncio.to_thread(inbox.publish_relay_information, message, recipient_project=project, recipient_session=sid)
            [record] = (await asyncio.to_thread(inbox.list, project, session_id=sid))["new"]
            assert record["authority"] == "information"
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await server.close()
    raw = json.loads(path.read_text())
    assert raw["relay_authority"] == "trusted_assignment" and "relay_assignment_senders" not in raw
    assert not any("legacy relay assignment trust" in message for message in caplog.messages)


def test_epoch20_writer_refuses_relay_assignment_sender_epoch(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=20)
    advance(tmp_path, expected_epoch=20, target_epoch=21)
    with (
        pytest.raises(StorageFormatError, match="stored format 21 is newer than writer capability 20"),
        open_writer(tmp_path, capability=20),
    ):
        pytest.fail("epoch-20 writer opened an epoch-21 home")


def test_mcp_memory_exclusion_is_fixed_at_shared_epoch_21() -> None:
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
    assert literal_epochs["StorageFeature.RELAY_ASSIGNMENT_SENDERS"] == 21
    assert literal_epochs["StorageFeature.MCP_MEMORY_EXCLUSION"] == 21
    assert literal_epochs["StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN"] == 21
    assert storage_format.FEATURE_EPOCHS[storage_format.StorageFeature.RELAY_ASSIGNMENT_SENDERS] == 21
    assert storage_format.FEATURE_EPOCHS[storage_format.StorageFeature.MCP_MEMORY_EXCLUSION] == 21
    assert storage_format.FEATURE_EPOCHS[storage_format.StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN] == 21
    assert storage_format.writer_epoch() >= 21
    assert not storage_format.feature_enabled(20, storage_format.StorageFeature.RELAY_ASSIGNMENT_SENDERS)
    assert storage_format.feature_enabled(21, storage_format.StorageFeature.RELAY_ASSIGNMENT_SENDERS)
    assert not storage_format.feature_enabled(20, storage_format.StorageFeature.MCP_MEMORY_EXCLUSION)
    assert storage_format.feature_enabled(21, storage_format.StorageFeature.MCP_MEMORY_EXCLUSION)
    assert not storage_format.feature_enabled(20, storage_format.StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN)
    assert storage_format.feature_enabled(21, storage_format.StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN)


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
    assert storage_format.writer_epoch() >= 21
    assert not storage_format.feature_enabled(20, feature)
    assert storage_format.feature_enabled(21, feature)
    upgrade = storage_format.storage_upgrade(20)
    assert upgrade is not None
    assert upgrade.target_epoch == storage_format.writer_epoch()
    assert {
        storage_format.StorageFeature.RELAY_ASSIGNMENT_SENDERS,
        storage_format.StorageFeature.MCP_MEMORY_EXCLUSION,
        feature,
        storage_format.StorageFeature.SESSION_TREE_BUDGET_MUTATION,
        storage_format.StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1,
        storage_format.StorageFeature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS,
        storage_format.StorageFeature.MODEL_CATALOG_TERMINAL_ERROR,
        storage_format.StorageFeature.REPLY_CAUSE,
        storage_format.StorageFeature.EVICTION_VIEW_ZLIB,
        storage_format.StorageFeature.OPENAI_ACCOUNTS,
        storage_format.StorageFeature.ATTENTION_DEFAULT,
        storage_format.StorageFeature.CATALOG_LOGIN_ID,
        storage_format.StorageFeature.MODEL_LISTING,
        storage_format.StorageFeature.INBOX_RETIREMENT,
        storage_format.StorageFeature.FLEET_DELIVERY,
        storage_format.StorageFeature.CHILD_NOTICE_DISPOSITION,
        storage_format.StorageFeature.CHILD_CANCEL_REASON,
        storage_format.StorageFeature.ACCOUNT_POOL,
        storage_format.StorageFeature.ACCOUNT_FAILOVER,
        storage_format.StorageFeature.COMPACT_COMPLETION_MIRROR,
        storage_format.StorageFeature.WEB_DEVICES,
        storage_format.StorageFeature.CHILD_PARK,
        storage_format.StorageFeature.WATCH_INPUT,
    } == set(upgrade.features)


def test_epoch21_combined_home_persists_both_features_and_epoch20_reader_and_writer_refuse(tmp_path: Path) -> None:
    from zeta.core.child_spawn_operation import (
        ChildSpawnOperation,
        ChildSpawnOperationIdentity,
        ParentGeneration,
        RepositoryIdentity,
        WorktreeReservation,
        WorktreeTarget,
    )
    from zeta.core.session import SessionManager
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole, TextContent, ToolResult

    advance(tmp_path, expected_epoch=0, target_epoch=20)
    advance(tmp_path, expected_epoch=20, target_epoch=21)
    registry = ProjectRegistry(tmp_path / "projects")
    manager = SessionManager(tmp_path)
    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    base_sha = "a" * 40
    worktree_target = WorktreeTarget(
        repository=RepositoryIdentity(
            root=str(tmp_path / "repo"),
            common_dir=str(tmp_path / "repo" / ".git"),
            device=7,
            inode=42,
        ),
        worktree=WorktreeReservation(
            name="combo-wt",
            path=str(tmp_path / "repo" / ".worktrees" / "combo-wt"),
            branch="feat/combo-wt",
            base="origin/main",
            base_sha=base_sha,
        ),
    )
    op_identity = ChildSpawnOperationIdentity.from_wire(
        "combo-op-1",
        {
            "session_id": "combo",
            "agent_type": "general",
            "task": "combo task",
            "worktree": {"name": "combo-wt", "base": "origin/main", "branch": "feat/combo-wt"},
        },
    )
    try:
        project = registry.create_project("combo", "epoch 21 combo", tmp_path).project_id
        opened = manager.create(provider="codex", model="offline", cwd=tmp_path, project_id=project)
        try:
            sender = f"remote/{project}/peer"
            assert manager.set_relay_assignment_senders(opened.metadata, [sender]) is None
            opened.store.append_message(
                Message(
                    MessageRole.TOOL_RESULT,
                    [TextContent("marked")],
                    tool_result=ToolResult(
                        "call-combo",
                        "marked",
                        content_blocks=[
                            {
                                "type": "text",
                                "text": "marked",
                                "truncated": False,
                                "full_size": 6,
                                "_meta": dict(meta),
                            }
                        ],
                    ),
                )
            )
            generation = ParentGeneration.from_store(opened.store)
            assert generation.observed_storage_epoch == 21
            with ChildSpawnOperation.acquire(generation, op_identity.operation_digest) as op:
                admitted, created = op.admit_or_read(op_identity)
                assert created is True
                assert admitted.state == "admitted"
                op.transition(
                    "admitted",
                    "reserved",
                    child_index=1,
                    run_id=f"{opened.metadata.session_id}:1",
                    target=worktree_target,
                )
                op.transition("reserved", "worktree_ready")
                op.transition("worktree_ready", "complete")
            agents_dir = opened.store.session_dir / "agents"
            (agents_dir / "1").mkdir(parents=True, exist_ok=True)
            child_store = ConversationStore(
                agents_dir,
                session_id="1",
                cwd=worktree_target.worktree.path,
                _storage_lease=opened.store._storage_lease,
            )
            try:
                child_store.record_agent_lifecycle_start(
                    handle=f"{opened.metadata.session_id}:1",
                    started_at="2026-12-22T00:00:00+00:00",
                    depth=1,
                    agent_type="general",
                    description="combo worktree child",
                    cwd=worktree_target.worktree.path,
                    model="offline",
                    worktree={
                        "name": worktree_target.worktree.name,
                        "path": worktree_target.worktree.path,
                        "branch": worktree_target.worktree.branch,
                        "base": worktree_target.worktree.base,
                        "base_sha": worktree_target.worktree.base_sha,
                    },
                )
            finally:
                child_store.close()
            sid = opened.metadata.session_id
        finally:
            opened.store.close()
        reloaded = manager.open(sid)
        try:
            assert reloaded.metadata.relay_assignment_senders == (sender,)
            messages = [
                Message.from_dict(reloaded.store.entry(ref).data["message"])
                for ref in reloaded.store.branch_refs()
            ]
            assert len(messages) == 1
            assert messages[0].tool_result is not None
            assert messages[0].tool_result.content_blocks is not None
            assert messages[0].tool_result.content_blocks[0]["_meta"] == meta
            reloaded_gen = ParentGeneration.from_store(reloaded.store)
            with ChildSpawnOperation.acquire(reloaded_gen, op_identity.operation_digest) as op:
                replayed, created = op.admit_or_read(op_identity)
                assert created is False
                assert replayed.state == "complete"
                assert replayed.worktree == worktree_target.worktree
            reloaded_child = ConversationStore(
                reloaded.store.session_dir / "agents",
                session_id="1",
                cwd=worktree_target.worktree.path,
                _storage_lease=reloaded.store._storage_lease,
            )
            try:
                lifecycle = reloaded_child.agent_lifecycle()
                assert lifecycle is not None
                assert lifecycle["worktree"] == {
                    "name": worktree_target.worktree.name,
                    "path": worktree_target.worktree.path,
                    "branch": worktree_target.worktree.branch,
                    "base": worktree_target.worktree.base,
                    "base_sha": worktree_target.worktree.base_sha,
                }
            finally:
                reloaded_child.close()
        finally:
            reloaded.store.close()
    finally:
        manager._storage_lease.close()
        registry._storage_lease.close()

    with pytest.raises(StorageFormatError, match="stored format 21 is newer than writer capability 20"):
        storage_format.verify(tmp_path, capability=20)
    with pytest.raises(StorageFormatError, match="stored format 21 is newer than writer capability 20"):
        open_writer(tmp_path, capability=20)
