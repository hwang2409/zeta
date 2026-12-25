from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from datetime import timedelta

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.test_authority_policy import TARGET, make_trust
from zeta.authority import (
    AdmissionFacts,
    AuthorityPolicy,
    AuthorityRefusal,
    store,
    wire,
)
from zeta.authority.session import OperationReserved, SessionPreparation
from zeta.core import session_tree_budget as budget_module
from zeta.core.session import SessionManager
from zeta.core.session_operation import InitialSessionSettings, OperationIdentity
from zeta.core.session_operation import transaction as operation_module
from zeta.core.session_operation.transaction import PreparedInitialSession
from zeta.core.session_tree_budget import (
    BudgetCounters,
    BudgetLimits,
    BudgetRefusal,
    BudgetSource,
    BudgetUsageError,
    BudgetWindowPolicy,
    SessionTreeBudget,
)

PARAMS = {"session_tree_budget": {"request_limit": 20, "provider_turn_limit": 20, "token_limit": 100},
          "session_tree_budget_window": {"kind": "utc_day", "warning_percents": [80]}}
PAYLOAD = wire.canonical(PARAMS)
ID = "same-operation"
SESSION_ID = OperationIdentity.from_wire(ID, PARAMS).session_id


class SimulatedCrash(RuntimeError):
    pass


@pytest.fixture
def session_home(tmp_path):
    trust = make_trust(tmp_path)
    bootstrap_signed(trust)
    manager = SessionManager(tmp_path)
    trust.policy = AuthorityPolicy(tmp_path, sessions=manager, clock=trust.clock)
    try:
        yield trust, manager
    finally:
        manager._storage_lease.close()


def bootstrap_signed(trust, *, device="receiver", project="example", child_spawn=False, **policy_updates):
    from cryptography.hazmat.primitives.asymmetric import ec

    from tests.test_mesh_authority_upgrade import bootstrap_v2, prove

    key = ec.generate_private_key(ec.SECP256R1())
    scope = {"projects": [project], "machines": [device], "conditions": []}
    capabilities = (("child.spawn",) if child_spawn else ()) + ("session.create", "work.request")
    descriptor = bootstrap_v2(trust, key, kind="secure_enclave", grants=[
        {**scope, "capability": name} for name in capabilities
    ], **policy_updates)
    tbs = trust.certificate(issuer_root_key_id=descriptor["root_key_id"],
                            **({"capability_ceiling": list(capabilities)} if child_spawn else {}),
                            target_ceiling={"device_ids": [device], "project_ids": [project]})["tbs"]
    trust.session_certificate = trust.policy.install_certificate(
        {"tbs": tbs, "root_proof": prove(key, descriptor, "certificate", tbs)},
    )
    trust.root_sign = lambda tbs: {"tbs": tbs, "root_proof": prove(key, descriptor, "policy", tbs)}


def provision_budget(home):
    trust = make_trust(home)
    bootstrap_signed(trust)
    manager = SessionManager(home)
    trust.policy = AuthorityPolicy(home, sessions=manager, clock=trust.clock)
    try:
        admitted = mesh_admit(trust)
        return SessionTreeBudget(home, admitted.effect["id"], "a" * 32)
    finally:
        manager._storage_lease.close()


def prepare(home, *, legacy=False):
    return PreparedInitialSession(
        InitialSessionSettings("codex", "test-model", str(home), "ask",
                               BudgetLimits.from_mapping(PARAMS["session_tree_budget"]),
                               None if legacy else BudgetWindowPolicy((80,))), project_id="example",
    )


def mesh_admit(trust, *, operation=ID, facts=None, **envelope):
    facts = facts or AdmissionFacts(session=SessionPreparation(lambda _: prepare(trust.home)))
    return trust.policy.admit(trust.envelope("session.create", PAYLOAD, operation=operation, certificate_id=trust.session_certificate, **envelope),
                              PAYLOAD, TARGET, facts)


def session_path(trust, name):
    return trust.home / "sessions" / SESSION_ID / name


@pytest.mark.platform
@pytest.mark.asyncio
async def test_v3_midnight_atomically_charges_both_scopes_once(session_home):
    trust, manager = session_home
    receipt = await asyncio.to_thread(mesh_admit, trust)
    assert receipt.effect == {"kind": "admission", "id": SESSION_ID}
    assert (await asyncio.to_thread(mesh_admit, trust)).receipt_id == receipt.receipt_id
    artifact = json.loads(session_path(trust, "new-session-operation.json").read_bytes())
    assert (artifact["version"], artifact["initial_settings_state"]) == (2, "complete")
    opened = await asyncio.to_thread(manager.open, SESSION_ID)
    opened.store.close()

    from datetime import datetime

    provisioned = json.loads(session_path(trust, "session_tree_budget.json").read_bytes())["total"]["updated_at"]

    class Clock:
        now = datetime.fromisoformat(provisioned).replace(hour=23, minute=59, second=59, microsecond=999999)

        def utc_now(self):
            return self.now

    clock = Clock()
    owner = SessionTreeBudget(trust.home, SESSION_ID, "a" * 32, clock=clock)
    # Begin on the provisioned UTC bucket, then settle after renewal.
    initial = await owner.combined_snapshot()
    assert (initial.accounting_state, initial.total.limits.tokens, initial.utc_day.limits.tokens) == ("dual", 30, 20)
    start_day = initial.utc_day.window_id
    first = await (await owner.admit_turn(BudgetSource(SESSION_ID, "foreground"))).admit_attempt()
    clock.now += timedelta(days=1)
    await first.settle({"input_tokens": 17, "output_tokens": 5})
    await first.settle({"input_tokens": 17, "output_tokens": 5})
    snap = await owner.combined_snapshot()
    assert snap.total.used == BudgetCounters(requests=1, tokens=22, provider_turns=1)
    assert snap.utc_day.used == BudgetCounters(requests=0, tokens=0, provider_turns=0)
    ledger = json.loads(session_path(trust, "session_tree_budget.json").read_bytes())
    assert ledger["windows"][start_day]["used"]["tokens"] == 22
    second = await (await owner.admit_turn(BudgetSource(SESSION_ID, "foreground"))).admit_attempt()
    with pytest.raises(BudgetUsageError):
        await second.settle({"input_tokens": True})
    final = await owner.combined_snapshot()
    assert (final.total.used.tokens, final.utc_day.used.tokens, final.in_flight) == (22, 0, 0)
    third = await (await owner.admit_turn(BudgetSource(SESSION_ID, "foreground"))).admit_attempt()
    await third.settle({"input_tokens": 8, "output_tokens": 0})
    with pytest.raises(BudgetRefusal):
        await owner.admit_turn(BudgetSource(SESSION_ID, "foreground"))


@pytest.mark.platform
@pytest.mark.parametrize("cut", ["before-artifact", "before-v3", "before-accept", "before-finalize"])
def test_exact_retry_and_expired_reconciler_own_each_crash_cut(session_home, monkeypatch, cut):
    trust, manager = session_home
    with monkeypatch.context() as fault:
        if cut == "before-artifact":
            def create(*args, **kwargs):
                raise SimulatedCrash

            fault.setattr(manager, "create", create)
        elif cut == "before-v3":
            publish = budget_module.atomic_publish_file

            def before_v3(fd, name, data):
                if name == "session_tree_budget.json":
                    raise SimulatedCrash
                return publish(fd, name, data)

            fault.setattr(budget_module, "atomic_publish_file", before_v3)
        elif cut == "before-accept":
            commit = store.Transaction.commit

            def before_accept(transaction, state, now):
                if any(row["state"] == "accepted" for row in state["replay"]):
                    raise SimulatedCrash
                return commit(transaction, state, now)

            fault.setattr(store.Transaction, "commit", before_accept)
        else:
            publish = operation_module.atomic_publish_file

            def before_complete(fd, name, data):
                if name == "new-session-operation.json" and json.loads(data)["initial_settings_state"] == "complete":
                    raise SimulatedCrash
                return publish(fd, name, data)

            fault.setattr(operation_module, "atomic_publish_file", before_complete)
        with pytest.raises(SimulatedCrash):
            mesh_admit(trust)
    (entry,) = trust.stored()["replay"]
    assert entry["state"] == ("accepted" if cut == "before-finalize" else "pending")
    assert (len(entry["preparation_digest"]), entry["session_operation_digest"][:32]) == (64, SESSION_ID)
    trust.clock.now += timedelta(minutes=10)
    admission = mesh_admit(trust)
    trust.policy.reconcile()
    after, = trust.stored()["replay"]
    assert after["preparation_digest"] == entry["preparation_digest"]
    if cut in {"before-artifact", "before-v3"}:
        assert (after["state"], admission.reason) == ("denied", "effect_not_started")
        assert not session_path(trust, "new-session-operation.json").exists()
    else:
        assert (after["state"], admission.result) == ("accepted", "permit")
        assert json.loads(session_path(trust, "new-session-operation.json").read_bytes())["initial_settings_state"] == "complete"


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("winner", ["ordinary", "mesh"])
async def test_ordinary_and_mesh_serialize_the_same_operation(session_home, winner):
    trust, manager = session_home
    if winner == "ordinary":
        ordinary = await manager.create_or_recover_operation(ID, PARAMS, prepare=lambda: prepare(trust.home), resident=None)
        ordinary.close()
        original = session_path(trust, "session_tree_budget.json").read_bytes()
        with pytest.raises(AuthorityRefusal, match="^operation_reserved$"):
            await asyncio.to_thread(mesh_admit, trust)
        assert json.loads(original)["version"] == 2
        assert not trust.stored()["replay"]
        assert session_path(trust, "session_tree_budget.json").read_bytes() == original
    else:
        await asyncio.to_thread(mesh_admit, trust)
        original = session_path(trust, "session_tree_budget.json").read_bytes()
        with pytest.raises(OperationReserved, match="^operation_reserved$"):
            await manager.create_or_recover_operation(ID, PARAMS, prepare=lambda: prepare(trust.home), resident=None)
        assert json.loads(original)["version"] == 3
        assert session_path(trust, "session_tree_budget.json").read_bytes() == original


@pytest.mark.platform
@pytest.mark.asyncio
async def test_cancelled_ordinary_transaction_publishes_complete_before_mesh_checks(session_home, monkeypatch):
    trust, manager = session_home
    ready, finish = threading.Event(), threading.Event()
    initialize = SessionTreeBudget._initialize

    def gated(owner, *args, **kwargs):
        ready.set()
        assert finish.wait(hang_guard(15))
        return initialize(owner, *args, **kwargs)

    # test-contract: seam stop after authority acquisition, before budget publication
    monkeypatch.setattr(SessionTreeBudget, "_initialize", gated)
    ordinary = asyncio.create_task(manager.create_or_recover_operation(
        ID, PARAMS, prepare=lambda: prepare(trust.home), resident=None,
    ))
    mesh = None
    try:
        assert await asyncio.to_thread(ready.wait, hang_guard(15))
        ordinary.cancel()
        mesh = asyncio.create_task(asyncio.to_thread(mesh_admit, trust))
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(ordinary, what="ordinary transaction cancellation")
        with pytest.raises(AuthorityRefusal, match="^operation_reserved$"):
            await await_or_fail(mesh, what="losing mesh claim")
        assert json.loads(session_path(trust, "new-session-operation.json").read_bytes())["initial_settings_state"] == "complete"
        assert not trust.stored()["replay"]
    finally:
        finish.set()
        await await_or_fail(asyncio.gather(ordinary, *([mesh] if mesh else []), return_exceptions=True),
                            what="release both transaction workers")


@pytest.mark.platform
def test_terminal_denial_retry_does_not_depend_on_current_policy_or_local_preparation(session_home):
    trust, _manager = session_home
    denied = AdmissionFacts(denied=True, session=SessionPreparation(lambda _: prepare(trust.home)))
    first = mesh_admit(trust, facts=denied)
    next_policy = trust.successor(budgets={**trust.successor()["budgets"], "max_daily_observed_tokens": 1})
    trust.policy.activate_policy(trust.root_sign(next_policy), trust.policy.inspect().state_revision)
    raw = trust.record.read_bytes()
    second = mesh_admit(trust, facts=replace(denied, denied=False, session=None))
    assert first == second
    assert second.reason == "policy_denied"
    assert trust.record.read_bytes() == raw
    assert not session_path(trust, "new-session-operation.json").exists()


@pytest.mark.platform
def test_expired_mismatch_globally_refuses_and_emits_only_on_set_change(session_home, monkeypatch, caplog):
    import hashlib

    trust, _ = session_home
    unrelated = trust.envelope("work.request", b"work", operation="unrelated", certificate_id=trust.session_certificate)
    previous = trust.policy.admit(unrelated, b"work", TARGET, AdmissionFacts())
    commit = store.Transaction.commit

    def before_accept(transaction, state, now):
        if any(row["capability"] == "session.create" and row["state"] == "accepted" for row in state["replay"]):
            raise SimulatedCrash
        return commit(transaction, state, now)

    with monkeypatch.context() as fault:
        fault.setattr(store.Transaction, "commit", before_accept)
        with pytest.raises(SimulatedCrash):
            mesh_admit(trust)
    artifact = session_path(trust, "new-session-operation.json")
    original = artifact.read_bytes()
    changed = original.replace(b'test-model', b'changed-model')
    artifact.write_bytes(changed)
    trust.clock.now += timedelta(minutes=10)
    stored = trust.record.read_bytes()
    row = next(row for row in trust.stored()["replay"] if row["capability"] == "session.create")
    identity = {"operation_key_digest": row["receipt_id"].removeprefix("sha256:"),
                "session_operation_digest": row["session_operation_digest"], "reason": "artifact_mismatch",
                "artifact_digest": hashlib.sha256(changed).hexdigest(), "budget_config_digest": None}
    expected = {"count": 1, "digest": hashlib.sha256(b"zeta.mesh.mismatch-set.v1\0" + wire.canonical([identity])).hexdigest()}

    def events():
        return [record.body for record in caplog.records if record.message == "mesh_authority_effect_mismatch"]

    verifier = AuthorityPolicy(trust.home, clock=trust.clock)
    assert verifier.inspect().receiving == "invalid"
    for operation in (
        lambda: trust.policy.admit(unrelated, b"work", TARGET, AdmissionFacts()),
        lambda: trust.policy.activate_policy(trust.root_sign(trust.successor()), 1),
        lambda: mesh_admit(trust), trust.policy.reconcile,
    ):
        with pytest.raises(AuthorityRefusal, match="^invalid_session_reservation$"):
            operation()
    assert events() == [expected]
    assert (trust.record.read_bytes(), artifact.read_bytes()) == (stored, changed)

    # Restore the evidence, then replay the original crash image.
    artifact.write_bytes(original)
    assert verifier.inspect().receiving != "invalid"
    assert trust.policy.admit(unrelated, b"work", TARGET, AdmissionFacts()) == previous
    trust.record.write_bytes(stored)  # test-contract: durability replay the exact crash image
    artifact.write_bytes(changed)
    assert verifier.inspect().receiving == "invalid"
    assert events() == [expected, expected]


@pytest.mark.platform
@pytest.mark.parametrize('damage', ['missing_artifact', 'bad_ledger'])
@pytest.mark.parametrize('first', ['inspect', 'admit', 'activate', 'reconcile'])
def test_fresh_policy_refuses_missing_or_corrupt_accepted_effect(session_home, damage, first):
    trust, manager = session_home
    assert mesh_admit(trust).effect == {'kind': 'admission', 'id': SESSION_ID}
    assert AuthorityPolicy(trust.home, clock=trust.clock).inspect().receiving == 'ready'
    if damage == 'missing_artifact':
        session_path(trust, 'new-session-operation.json').unlink()
    else:
        session_path(trust, 'session_tree_budget.json').write_bytes(b'{}')
    raw = trust.record.read_bytes()
    revision = trust.stored()['state_revision']
    fresh = AuthorityPolicy(trust.home, sessions=manager, clock=trust.clock)

    def check(name):
        if name == 'inspect':
            assert fresh.inspect().receiving == 'invalid'
            return
        request = {
            'admit': lambda: fresh.admit(trust.envelope('work.request', b'', operation='unrelated', certificate_id=trust.session_certificate),
                                         b'', TARGET, AdmissionFacts()),
            'activate': lambda: fresh.activate_policy(trust.root_sign(trust.successor()), revision),
            'reconcile': fresh.reconcile,
        }
        with pytest.raises(AuthorityRefusal, match='^invalid_session_reservation$'):
            request[name]()

    check(first)
    for name in ('inspect', 'admit', 'activate', 'reconcile'):
        check(name)
    assert trust.record.read_bytes() == raw


@pytest.mark.platform
@pytest.mark.asyncio
async def test_v3_invalid_usage_and_dead_attempt_recovery_do_not_charge_tokens(session_home):
    trust, _ = session_home
    await asyncio.to_thread(mesh_admit, trust)
    previous = 'a' * 32
    original = SessionTreeBudget(trust.home, SESSION_ID, previous)
    source = BudgetSource(SESSION_ID, 'foreground')
    for usage in ({'input_tokens': True, 'output_tokens': 2}, {'input_tokens': 1, 'output_tokens': -1},
                  {'input_tokens': 1}):
        attempt = await (await original.admit_turn(source)).admit_attempt()
        with pytest.raises(BudgetUsageError):
            await attempt.settle(usage)
    abandoned = await (await original.admit_turn(source)).admit_attempt()
    reopened = SessionTreeBudget(trust.home, SESSION_ID, 'b' * 32)
    assert (await reopened.combined_snapshot()).in_flight == 1
    await reopened.retire_stale(frozenset({previous}))
    await abandoned.settle({'input_tokens': 9, 'output_tokens': 1})
    recovered = await reopened.combined_snapshot()
    assert recovered.in_flight == 0
    assert recovered.total.used == recovered.utc_day.used == BudgetCounters(4, 0, 4)


@pytest.mark.platform
@pytest.mark.parametrize("initial", ["pristine", "spent", "assigned", "v2", "old-dual", "hybrid", "malformed"])
def test_signed_retry_converts_only_exact_pristine_resident(session_home, monkeypatch, initial):
    from datetime import UTC, datetime

    trust, _ = session_home
    publish = budget_module.atomic_publish_file
    sidecar = session_path(trust, "session_tree_budget.json")

    def before_v3(fd, name, raw):
        if name == sidecar.name:
            raise SimulatedCrash
        return publish(fd, name, raw)

    with monkeypatch.context() as fault:
        fault.setattr(budget_module, "atomic_publish_file", before_v3)
        with pytest.raises(SimulatedCrash):
            mesh_admit(trust)
    assert not sidecar.exists()
    before = trust.record.read_bytes()
    now = datetime.now(UTC)
    daily = budget_module._WindowLedger.initial_resident(SESSION_ID, now)._payload()
    current = daily["current_window_id"]
    if initial == "spent":
        daily["windows"][current]["used"]["provider_turns"] = 1
    elif initial == "assigned":
        daily["windows"][current]["assignment_ids"] = ["a" * 32]
    elif initial == "v2":
        daily = budget_module._WindowLedger.initial(
            SESSION_ID, daily["config"]["limits"], BudgetWindowPolicy((80,)), now,
        )._payload()
    elif initial == "old-dual":
        daily["total"] = {"used": dict.fromkeys(daily["config"]["limits"], 0)}
    elif initial == "hybrid":
        daily["last_token_settlement"] = None
    elif initial == "malformed":
        daily["config"]["unknown"] = True
    raw = budget_module._ledger_bytes(daily, canonical=True)
    sidecar.touch(mode=0o600)
    sidecar.write_bytes(raw)
    if initial != "pristine":
        with pytest.raises(AuthorityRefusal, match="invalid_session_reservation"):
            mesh_admit(trust)
        assert (sidecar.read_bytes(), trust.record.read_bytes()) == (raw, before)
        return
    first = mesh_admit(trust)
    reconciled = sidecar.read_bytes()
    saved = json.loads(reconciled)
    assert saved["last_token_settlement"] is None
    assert saved["config"]["signed"]["total_limits"]["tokens"] == 30
    assert saved["config"]["signed"]["utc_day_limits"]["tokens"] == 20
    assert saved["windows"] == daily["windows"]
    assert mesh_admit(trust).receipt_id == first.receipt_id
    assert sidecar.read_bytes() == reconciled


@pytest.mark.platform
@pytest.mark.asyncio
async def test_cross_day_settlement_retention_survives_atomic_publish_cut(session_home, monkeypatch):
    from datetime import datetime

    trust, manager = session_home
    await asyncio.to_thread(mesh_admit, trust)
    sidecar = session_path(trust, "session_tree_budget.json")
    day = json.loads(sidecar.read_bytes())["current_window_id"]

    class Clock:
        now = datetime.fromisoformat(day + "T23:59:59Z")

        def utc_now(self):
            return self.now

    clock = Clock()
    opened = await asyncio.to_thread(manager.open, SESSION_ID)
    owner = SessionTreeBudget(trust.home, SESSION_ID, opened.store.execution_lease.epoch, clock=clock)
    try:
        resident = await owner.open_resident(opened.store.execution_lease)
        assert resident.assignments.limit == budget_module.RESIDENT_ASSIGNMENT_LIMIT
        assert resident.limits.tokens == budget_module.RESIDENT_LIMITS.token_limit
        await owner.create(budget_module.RESIDENT_LIMITS, window_policy=budget_module.RESIDENT_WINDOW_POLICY,
                           assignment_limit=budget_module.RESIDENT_ASSIGNMENT_LIMIT)
    finally:
        await asyncio.to_thread(opened.store.close)
    source = BudgetSource(SESSION_ID, "foreground")
    attempt = await (await owner.admit_turn(source)).admit_attempt()
    before = sidecar.read_bytes()
    (marker,) = json.loads(before)["in_flight_attempts"]
    clock.now += timedelta(days=1)
    usage = {"input_tokens": 2, "output_tokens": 1}
    publish = budget_module.atomic_publish_file

    def cut(fd, name, raw):
        if name == sidecar.name:
            raise SimulatedCrash
        return publish(fd, name, raw)

    with monkeypatch.context() as fault:
        fault.setattr(budget_module, "atomic_publish_file", cut)
        with pytest.raises(SimulatedCrash):
            await attempt.settle(usage)
    assert sidecar.read_bytes() == before
    await attempt.settle(usage)
    after = sidecar.read_bytes()
    saved = json.loads(after)
    assert saved["last_token_settlement"] == {
        "attempt_id": marker["id"], "window_id": day, "observed_tokens": 3,
        "daily_tokens_after": 3, "lifetime_tokens_after": 3, "settled_at": budget_module._stamp(clock.now),
    }
    assert not saved["in_flight_attempts"]
    assert all(event["window_id"] != day for event in saved["outbox"])
    assert saved["windows"][day]["used"]["tokens"] == saved["total"]["used"]["tokens"] == 3
    assert saved["windows"][saved["current_window_id"]]["used"]["tokens"] == 0
    await attempt.settle(usage)
    assert sidecar.read_bytes() == after
    second = await (await owner.admit_turn(source)).admit_attempt()
    await second.settle({"input_tokens": 0, "output_tokens": 0})
    saved = json.loads(sidecar.read_bytes())
    assert day not in saved["windows"]
    assert saved["last_token_settlement"]["observed_tokens"] == 0
    assert saved["last_token_settlement"]["lifetime_tokens_after"] == 3


@pytest.mark.platform
def test_launcher_budget_is_bounded_by_exact_accepted_node(session_home):
    from pathlib import Path

    from zeta.config.tool_policy import ToolPolicy
    from zeta.orchestrator_launcher.budget import publish, resolve
    from zeta.orchestrator_launcher.policy import Headless, Profile, Selection

    trust, manager = session_home
    node = replace(TARGET, session_id=mesh_admit(trust).effect["id"])
    prepared = prepare(trust.home)
    profile = Profile(("example",), "codex", "test-model", ("test-model",), "deny",
                      ToolPolicy.create(None, ("bash",)), BudgetLimits(8, 80, 6), ())
    selection = Selection("example", Headless(Path("/unused")), profile, "test-model", "a" * 64)
    with trust.policy._transaction() as transaction:
        state = transaction.read()
        for wrong in (replace(node, device_id="other"), replace(node, session_id="9" * 32)):
            with pytest.raises(AuthorityRefusal, match="invalid_session_reservation"):
                resolve(manager, state, wrong, selection, prepared, now=trust.clock.now)
        with pytest.raises(AuthorityRefusal, match="target_mismatch"):
            resolve(manager, state, node, replace(selection, project_id="wrong"), prepared, now=trust.clock.now)
        narrowed, config = resolve(manager, state, node, selection, prepared, now=trust.clock.now)
        assert narrowed.settings.approval_mode == "deny"
        assert narrowed.tool_deny == ("bash",)
        assert narrowed.settings.session_tree_budget == BudgetLimits(8, 30, 6)
        assert config == {"total_limits": {"requests": 8, "tokens": 30, "provider_turns": 6},
                          "utc_day_limits": {"requests": 8, "tokens": 20, "provider_turns": 6},
                          "utc_day_policy": {"kind": "utc_day", "warning_percents": [80]}}
        opened = manager.create(provider="codex", model="test-model", cwd=trust.home,
                                auto_project=False, _before_reference_publication=lambda candidate: publish(manager, candidate, config))
        try:
            ledger = SessionTreeBudget(trust.home, opened.metadata.session_id, opened.store.execution_lease.epoch)
            with ledger._reconciled_evidence(manager.observed_storage_epoch, opened.store.directory_fd) as (stored, used):
                assert stored == config and not used
        finally:
            opened.store.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_old_format_budget_roots_deny_mesh_work_without_a_counter(session_home):
    from zeta.core.session_tree_budget import BudgetConfig
    from zeta.storage_format import WRITER_EPOCH, advance

    trust, _ = session_home
    home = trust.home / "budget-home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    limits = BudgetLimits(10, 1000, 10)
    owners = {}
    for name, root in (("v1", "1" * 32), ("v4", "4" * 32), ("cleared", "c" * 32)):
        (home / "sessions" / root).mkdir(parents=True)
        owner = SessionTreeBudget(home, root, "a" * 32)
        await owner.create(limits)
        if name != "v1":
            await owner.set_config(f"op-{name}", BudgetConfig(limits, None))
        owners[name] = owner
    turn = await owners["cleared"].admit_turn(BudgetSource("c" * 32, "foreground"))
    live = await turn.admit_attempt()
    await owners["cleared"].set_config("op-clear", None)
    states = {name: (await owner.combined_snapshot()) for name, owner in owners.items()}
    assert {name: snap.accounting_state for name, snap in states.items()} == {
        "v1": "no_daily_counter", "v4": "no_daily_counter", "cleared": "unconfigured"}
    # A cleared root still reports the attempt that holds a live marker.
    assert states["cleared"].in_flight == 1
    for name, owner in owners.items():
        envelope = trust.envelope("work.request", b"", operation=f"work-{name}", certificate_id=trust.session_certificate)
        admission = await asyncio.to_thread(trust.policy.admit, envelope, b"", TARGET, AdmissionFacts(budget=owner))
        assert (admission.result, admission.reason) == ("deny", "budget_counter_unavailable"), name
    await live.settle({"input_tokens": 1, "output_tokens": 0})
    await turn.retire()
