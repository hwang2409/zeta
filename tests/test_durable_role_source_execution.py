"""Original-source authority for the role scheduler, without root activation."""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import replace

import pytest

from zeta.accounts.session import SessionAccountContext
from zeta.accounts.store import AccountStore
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.core.child_spawn_operation import ParentGeneration
from zeta.core.session_files import reservation_path
from zeta.core.session_links import ChildLineagePublisher
from zeta.core.session_metadata import SessionMetadata
from zeta.core.session_tree_budget import SessionTreeBudget
from zeta.core.store import ConversationStore
from zeta.durable_roles.records import RoleError, RoleRef
from zeta.durable_roles.source_execution import (
    ChildAction,
    ReservedSpawn,
    SourceExecution,
    route_child,
    route_reserved_spawn,
)
from zeta.project_registry import ProjectRegistry
from zeta.storage_format import advance, open_writer

pytestmark = pytest.mark.platform

ORIGINAL = "1" * 32
SUCCESSOR = "2" * 32
NESTED = f"{ORIGINAL}:3:7"
STAMP = "2026-01-01T00:00:00+00:00"


def _write(path, value):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.fixture
def trees(tmp_path):
    home = tmp_path / ".zeta"
    advance(home, expected_epoch=0)
    with open_writer(home) as writer, ExitStack() as stack:
        registry = ProjectRegistry(home / "projects", _storage_lease=writer)
        project = registry.create_project("role fixture", "checkpoint").project_id
        inputs = {}
        for root in (ORIGINAL, SUCCESSOR):
            meta = SessionMetadata.new(
                session_id=root, provider="anthropic", model="test", cwd=str(tmp_path),
                retained_tail=4, compaction_budget=4096, project_id=project,
            )
            _write(home / "sessions" / root / "meta.json", meta.to_dict())
            store = stack.enter_context(ConversationStore(
                home / "sessions", session_id=root, _storage_lease=writer, _must_exist=True,
            ))
            inputs[root] = {
                "home": home, "project_id": project, "root_id": root, "store": store,
                "owner": BackgroundAgentOwner(store),
                "account_context": SessionAccountContext(home, AccountStore(home), None, meta),
                "tree_budget": SessionTreeBudget(home, root, store.execution_lease.epoch),
                "lineage_publisher": ChildLineagePublisher(registry, store.session_dir, writer),
                "permit": lambda _root, _ref: True,
            }
        yield inputs


def _sources(trees):
    return {root: SourceExecution(**inputs) for root, inputs in trees.items()}


def _nested(trees, **overrides):
    return _write(trees[ORIGINAL]["store"].session_dir / "agents/3/agents/7/agent_lifecycle.json", {
        "handle": NESTED, "depth": 2, "state": "running", "started_at": STAMP,
        "agent_type": "general", "current_step": "working", **overrides,
    })


def _allow(_action, _root, _ref):
    return True


def test_nested_handle_keeps_entire_original_execution_bundle(trees):
    sources = _sources(trees)
    _nested(trees)
    _write(trees[SUCCESSOR]["store"].session_dir / "agents/3/agents/7/agent_lifecycle.json", {
        "handle": f"{SUCCESSOR}:3:7", "depth": 2, "state": "running", "started_at": STAMP,
        "agent_type": "general", "current_step": "different tree, same leaf numbers",
    })
    requested = []

    def permit(action, root, item):
        requested.append((action, root, item))
        return True

    routed = route_child(sources, NESTED, ChildAction.QUESTION, permit=permit)
    original = trees[ORIGINAL]
    source = routed.source
    assert requested == [
        (ChildAction.QUESTION, ORIGINAL, None),
        (ChildAction.QUESTION, ORIGINAL, RoleRef("child", ORIGINAL, NESTED)),
    ]
    assert routed.run_id == NESTED
    assert routed.action is ChildAction.QUESTION
    assert source is sources[ORIGINAL]
    assert source.store is original["store"]
    assert source.root_dir == original["store"].session_dir
    assert source.parent_generation == ParentGeneration.from_store(original["store"])
    assert source.execution is original["store"].execution_lease
    assert source.account_context is original["account_context"]
    assert source.tree_budget is original["tree_budget"]
    assert source.lineage_publisher is original["lineage_publisher"]
    assert source.owner is original["owner"]
    assert source.policies is source.owner.deferred_policies
    assert source.channel is source.owner.conversation_channel


@pytest.mark.parametrize("dependency", ["store", "owner", "account_context", "tree_budget", "lineage_publisher"])
def test_rejects_dependencies_from_the_successor(trees, dependency):
    with pytest.raises(RoleError, match="unavailable"):
        SourceExecution(**{**trees[ORIGINAL], dependency: trees[SUCCESSOR][dependency]})


def test_same_root_budget_from_retired_incarnation_is_not_authority(trees):
    inputs = trees[ORIGINAL]
    stale = SessionTreeBudget(inputs["home"], ORIGINAL, "c" * 32)
    with pytest.raises(RoleError, match="unavailable"):
        SourceExecution(**{**inputs, "tree_budget": stale})


def test_reserved_source_cannot_be_bound(trees):
    inputs = trees[ORIGINAL]
    _write(reservation_path(inputs["home"], ORIGINAL), {})
    with pytest.raises(RoleError, match="unavailable"):
        SourceExecution(**inputs)


@pytest.mark.parametrize("denied_item", [None, RoleRef("child", ORIGINAL, NESTED)])
def test_denial_does_not_probe_source_or_child(trees, denied_item):
    _nested(trees)
    sources = _sources(trees)

    class NoLookupOnDenial(dict):
        def get(self, *args):
            pytest.fail("denied route probed source ownership")

    def permit(_action, _root, item):
        return item != denied_item

    with pytest.raises(RoleError, match="role source route unavailable"):
        route_child(NoLookupOnDenial(sources), NESTED, ChildAction.SEND, permit=permit)


def test_history_permission_does_not_authorize_control_and_revocation_is_seen(trees):
    sources = _sources(trees)
    _nested(trees)
    allowed = {ChildAction.HISTORY}

    def permit(action, _root, _item):
        return action in allowed

    assert route_child(sources, NESTED, ChildAction.HISTORY, permit=permit).run_id == NESTED
    with pytest.raises(RoleError, match="role source route unavailable"):
        route_child(sources, NESTED, ChildAction.CANCEL, permit=permit)
    allowed.clear()
    with pytest.raises(RoleError, match="role source route unavailable"):
        route_child(sources, NESTED, ChildAction.HISTORY, permit=permit)


@pytest.mark.parametrize("damage", ["missing", "wrong-handle", "wrong-depth", "symlink"])
def test_original_run_authority_fails_closed(trees, damage):
    sources = _sources(trees)
    if damage == "wrong-handle":
        _nested(trees, handle=f"{SUCCESSOR}:3:7")
    elif damage == "wrong-depth":
        _nested(trees, depth=1)
    elif damage == "symlink":
        path = _nested(trees)
        target = path.with_name("other-lifecycle.json")
        path.rename(target)
        path.symlink_to(target)
    with pytest.raises(RoleError, match="role source route unavailable"):
        route_child(sources, NESTED, ChildAction.REPLAY, permit=_allow)


def test_reserved_spawn_keeps_exact_old_parent_and_operation_after_switch(trees):
    reservation = ReservedSpawn(ORIGINAL, "lane/spawn/ticket-1/attempt-1")
    sources = _sources(trees)

    # Only the source recorded when the slot was reserved can open this op.
    def permit(item):
        return item == reservation

    routed = route_reserved_spawn(sources, reservation, permit=permit)
    assert routed.source is sources[ORIGINAL]
    assert routed.source.parent_generation == ParentGeneration.from_store(trees[ORIGINAL]["store"])
    assert routed.reservation is reservation
    with pytest.raises(RoleError, match="role source route unavailable"):
        route_reserved_spawn(sources, replace(reservation, source_root=SUCCESSOR), permit=permit)
    with pytest.raises(RoleError, match="role source route unavailable"):
        route_reserved_spawn({SUCCESSOR: sources[SUCCESSOR]}, reservation, permit=permit)


def test_released_source_cannot_route_even_with_current_permission(trees):
    sources = _sources(trees)
    _nested(trees)
    sources[ORIGINAL].store.close()
    with pytest.raises(RoleError, match="role source route unavailable"):
        route_child(sources, NESTED, ChildAction.SEND, permit=_allow)
    with pytest.raises(RoleError, match="role source route unavailable"):
        route_reserved_spawn(sources, ReservedSpawn(ORIGINAL, "lane/op"), permit=lambda _: True)
