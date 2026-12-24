"""Public owner seams for mesh ingress. All keys and homes are disposable."""
from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from tests.support.retention_owner import _age_tree, _run_sweep
from tests.test_attention_reply_close import _env
from tests.test_authority_policy import make_trust, sign
from tests.test_authority_session import mesh_admit
from zeta.attention_records import AttentionStore
from zeta.attention_replies import AttentionReplies, ReplyConflict
from zeta.authority import (
    AdmissionFacts,
    AuthorityPolicy,
    AuthorityRefusal,
    AuthorityRequest,
    AuthorityTarget,
    wire,
)
from zeta.core.abort import AbortGenerationRegistry
from zeta.core.session_tree_budget import SessionTreeBudget
from zeta.project_inbox import InboxConflictError
from zeta.project_inbox_replies import poll_snapshot
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import ToolCall
from zeta.session_retention import RetentionPlanner
from zeta.storage_format import StorageFormatError, open_writer
from zeta.tools.approval_gate import ApprovalAuthority, ApprovalGate

pytestmark = pytest.mark.platform


class Cut(Exception):
    pass


@pytest.fixture
def mesh(tmp_path, request):
    trust = make_trust(tmp_path / ".zeta", epoch=getattr(request, "param", 27))
    scope = {"projects": ["*"], "machines": ["receiver"], "conditions": []}
    trust.bootstrap(grants=[dict(scope, capability=cap) for cap in ("attention.reply", "work.request")])
    registry = ProjectRegistry(trust.home / "projects")
    try:
        project = registry.create_project("authority ingress", "temporary test project").project_id
    finally:
        registry._storage_lease.close()
    cert = trust.install(trust.certificate(capability_ceiling=["attention.reply", "feature.first_port"],
                                           target_ceiling={"device_ids": ["receiver"], "project_ids": [project]}))
    with _env(tmp_path, project=project) as env:
        trust.policy = AuthorityPolicy(env.home, sessions=env.manager, clock=trust.clock)
        budget = mesh_admit(trust, operation="test-budget").effect["id"]
        yield env, trust, cert, SessionTreeBudget(env.home, budget, "a" * 32)


def request(trust, cap, target, payload, *, operation, facts=None, cert=None, operator=False):
    facts = facts or AdmissionFacts()
    signed = trust.envelope(cap, payload, operation=operation, target=asdict(target),
                            one_shot=cert is None, certificate_id=cert)
    if operator:
        tbs = dict(signed["tbs"], authority="operator_originated", source={"class": "imessage", "event_id": "event"})
        signed = sign("envelope", tbs, trust.subject)
        facts = replace(facts, authenticated_delivery=("imessage", "event"))
    return AuthorityRequest(trust.policy, cap, target, facts, signed, payload)


def work(env, trust, budget):
    message = {"from_project": env.project, "from_session": env.sid("A"), "to_project": env.project,
                   "to_session": env.sid("B"), "kind": "question", "title": "work", "body": "inspect the test result"}
    payload = wire.canonical({"from": {"project": env.project, "session": env.sid("A")},
                              "to_project": env.project, "to_session": env.sid("B"), "in_reply_to": None,
                              **{key: message[key] for key in ("kind", "title", "body")}})
    target = AuthorityTarget("receiver", env.project, env.sid("B"))
    return request(trust, "work.request", target, payload, operation="work", facts=AdmissionFacts(budget=budget)), message


@pytest.mark.parametrize("cut", [False, True])
def test_inbox_once_and_retention_after_reservation(mesh, monkeypatch, cut):
    env, trust, _, budget = mesh
    inquiry, data = work(env, trust, budget)
    inbox = env.inbox
    if cut:
        with monkeypatch.context() as patch:
            def interrupted(*_args, **_kwargs):
                raise Cut
            # test-contract: seam interrupt after replay commit but before inbox publication.
            patch.setattr(type(inbox), "_publish_record", interrupted)
            with pytest.raises(Cut):
                inbox.receive(inquiry, **data)
        # test-contract: durability use the reserved id to probe the pre-publication crash cut.
        effects = [row["effect"] for row in trust.stored()["replay"]]
        mid = next(effect["id"] for effect in effects if effect["kind"] == "inbox")
        assert inbox.list(env.project)["new"] == []
        with pytest.raises(InboxConflictError, match="reserved"):
            inbox.send(**data, message_id=mid)
        # No session witness exists until exact retry. Even an unrelated old
        # session cannot be retained away while that reservation is unproved.
        env.kill("A")
        _age_tree(env.session_dir("A"), days=100)
        with RetentionPlanner(env.home, env.manager._storage_lease) as planner:
            _, reasons = _run_sweep(planner, days=30)
            assert reasons[env.sid("A")][1] == "pending inbox reference"
        inquiry = replace(inquiry, policy=AuthorityPolicy(env.home, sessions=env.manager, clock=trust.clock))
    first = inbox.receive(inquiry, **data)
    raw = trust.record.read_bytes()
    retry = inbox.receive(inquiry, **data)
    assert retry.message_id == first.message_id
    assert retry.admission.receipt_id == first.admission.receipt_id and retry.admission.duplicate
    assert trust.record.read_bytes() == raw
    [row] = inbox.list(env.project)["new"]
    assert row["authority"] == "trusted_assignment"
    assert row["mesh_receipt_id"] == first.admission.receipt_id
    assert (row["mesh_principal"], row["mesh_authority"]) == ("operator", "operator")
    assert "mesh_receipt_id" not in inbox.message(env.project, first.message_id)[1]
    assert inbox.claim(env.project, first.message_id, env.sid("B"))["authority"] == "trusted_assignment"
    inbox.done(env.project, first.message_id, env.sid("B"), "done")
    monkeypatch.setattr("zeta.project_inbox.DONE_HISTORY_LIMIT", 0)
    ordinary = inbox.send(**{**data, "from_session": env.sid("B")})
    inbox.claim(env.project, ordinary, env.sid("B"))
    inbox.done(env.project, ordinary, env.sid("B"), "done")
    assert [item["id"] for item in inbox.list(env.project)["done"]] == [first.message_id]
    if not cut:
        env.kill("A")
        _age_tree(env.session_dir("A"), days=100)
    with RetentionPlanner(env.home, env.manager._storage_lease) as planner:
        _, reasons = _run_sweep(planner, days=30)
        assert reasons[env.sid("A")][1] == "pending inbox reference"
    assert inbox.receive(inquiry, **data).message_id == first.message_id
    assert inbox.list(env.project)["new"] == []


@pytest.mark.parametrize("case", ["invalid", "unsigned", "project_denied", "target", "payload"])
def test_inbox_refusals_remain_information(mesh, case):
    env, trust, _, budget = mesh
    inquiry, data = work(env, trust, budget)
    if case == "invalid":
        inquiry = replace(inquiry, envelope={})
    elif case == "unsigned":
        inquiry = replace(inquiry, envelope=None)
    elif case == "project_denied":
        inquiry = replace(inquiry, facts=replace(inquiry.facts, denied=True))
    elif case == "target":
        inquiry = replace(inquiry, target=replace(inquiry.target, device_id="other"))
    else:
        data["body"] = "modified"
    published = env.inbox.receive(inquiry, **data)
    [row] = env.inbox.list(env.project)["new"]
    assert row["id"] == published.message_id and row["authority"] == "information"
    assert "mesh_receipt_id" not in row


def reply(env, trust, attention_id, *, operation, cert=None, operator=False, **fields):
    mid = env.send("A", attention_id, "choose postgres", to_session=env.sid("B"))
    candidate = next(c for c in poll_snapshot(env.inbox, env.project).candidates if c.message_id == mid)
    message = env.inbox.message(env.project, mid)[1]
    payload = wire.canonical({key: message[key] for key in (
        "id", "from", "to_project", "to_session", "kind", "title", "body", "in_reply_to",
    )})
    target = AuthorityTarget("receiver", env.project, env.sid("B"), attention_id)
    return candidate, request(trust, "attention.reply", target, payload, operation=operation,
                              cert=cert, operator=operator, **fields)


@pytest.mark.parametrize("front_door", [False, True])
def test_attention_exact_retry_after_reservation(mesh, monkeypatch, front_door):
    env, trust, cert, _ = mesh
    item = env.ask("B")
    owner = AttentionReplies(env.home, env.sid("B"))
    candidate, inquiry = reply(env, trust, item, operation="reply", cert=cert if front_door else None, operator=front_door)
    with monkeypatch.context() as patch:
        def interrupted(*_args, **_kwargs):
            raise Cut
        patch.setattr(AttentionStore, "replace", interrupted)
        with pytest.raises(Cut):
            owner.record_message_reply(candidate, inquiry)
    assert env.record("B", item).status == "open"
    with pytest.raises(ReplyConflict, match="reserved"):
        owner.resolve_local(item, "a different decision")
    another, changed = reply(env, trust, item, operation="another")
    assert owner.record_message_reply(another, changed).status == "unverified"
    fresh = replace(inquiry, policy=AuthorityPolicy(env.home, sessions=env.manager, clock=trust.clock))
    applied = owner.record_message_reply(candidate, fresh)
    assert applied.status == "applied"
    record = env.record("B", item)
    assert record.decision == "choose postgres"
    proof = record.resolved_by.to_dict()
    assert proof["mesh_receipt_id"] == applied.admission.receipt_id
    assert proof["mesh_authority"] == ("operator_originated" if front_door else "operator")
    before = env.record_bytes("B", item)
    assert owner.record_message_reply(candidate, fresh).status == "duplicate"
    assert env.record_bytes("B", item) == before
    wrong = env.ask("B")
    other, other_request = reply(env, trust, wrong, operation="reply", cert=cert if front_door else None, operator=front_door)
    with pytest.raises(AuthorityRefusal, match="operation_conflict"):
        owner.record_message_reply(other, other_request)
    assert env.record("B", wrong).status == "open"


@pytest.mark.parametrize("case", ["delegated", "invalid", "denied", "unsigned", "target"])
def test_attention_other_replies_stay_open(mesh, case):
    env, trust, cert, _ = mesh
    item = env.ask("B")
    candidate, inquiry = reply(env, trust, item, operation="reply", cert=cert if case == "delegated" else None)
    if case == "invalid":
        inquiry = replace(inquiry, envelope={})
    elif case == "denied":
        inquiry = replace(inquiry, facts=AdmissionFacts(denied=True))
    elif case == "unsigned":
        inquiry = None
    elif case == "target":
        inquiry = replace(inquiry, target=replace(inquiry.target, attention_id="1" * 32))
    result = AttentionReplies(env.home, env.sid("B")).record_message_reply(candidate, inquiry)
    assert result.status == "unverified"
    record = env.record("B", item)
    assert record.status == "open" and record.resolved_by is None
    assert [entry.message_id for entry in record.unverified_replies] == [candidate.message_id]


@pytest.mark.asyncio
async def test_generic_approval_cannot_become_a_root_effect_owner(mesh):
    env, trust, cert, _ = mesh
    cap = "feature.first_port"
    target = AuthorityTarget("receiver", env.project)
    ordinary = request(trust, cap, target, b"named port", operation="front", cert=cert, operator=True)
    root = request(trust, cap, target, b"named port", operation="root")
    action = ApprovalAuthority(cap, ordinary)
    capability = SimpleNamespace()
    gate = ApprovalGate(None, None, lambda resolved: action if resolved is capability else None)
    signal = AbortGenerationRegistry().new_generation()
    call = ToolCall("port", "port_tool", {})

    async def run(**kwargs):
        return await gate.run(call, {}, signal, lambda current: current, capability=capability, **kwargs)

    assert "root_effect_owner_unavailable" in (await run()).result.content
    action = ApprovalAuthority(cap)
    assert "root_effect_owner_unavailable" in (await run()).result.content
    action = ApprovalAuthority(cap, root)
    assert (await run(floor="deny")).result is not None
    before = trust.record.read_bytes()
    assert "root_effect_owner_unavailable" in (await run()).result.content
    assert trust.record.read_bytes() == before


def test_attention_pending_cut_does_not_publish_and_exact_retry_can_apply(mesh, monkeypatch):
    from zeta.authority.store import Transaction

    env, trust, _, _ = mesh
    item = env.ask("B")
    owner = AttentionReplies(env.home, env.sid("B"))
    candidate, inquiry = reply(env, trust, item, operation="pending-reply")
    real_commit = Transaction.commit
    with monkeypatch.context() as patch:
        def interrupted(transaction, state, now):
            real_commit(transaction, state, now)
            raise Cut
        patch.setattr(Transaction, "commit", interrupted)
        with pytest.raises(Cut):
            owner.record_message_reply(candidate, inquiry)
    assert env.record("B", item).status == "open"
    assert trust.stored()["replay"][-1]["state"] == "pending"
    outcome = owner.record_message_reply(candidate, inquiry)
    assert outcome.status == "applied" and outcome.admission.effect == {"kind": "attention", "id": item}


@pytest.mark.asyncio
async def test_approval_rechecks_narrowing_after_the_hook(mesh):
    env, trust, _, _ = mesh
    cap = "repo.merge"
    target = AuthorityTarget("receiver", env.project)
    inquiry = request(trust, cap, target, b'{"force":false}', operation="narrow-after-hook")
    action = ApprovalAuthority(cap, inquiry)

    def narrow(*_):
        nonlocal action
        action = ApprovalAuthority(cap, replace(inquiry, facts=AdmissionFacts(denied=True)))

    gate = ApprovalGate(None, narrow, lambda _: action)
    call = ToolCall("port", "port_tool", {})
    signal = AbortGenerationRegistry().new_generation()
    result = await gate.run(call, {}, signal, lambda current: current, capability=SimpleNamespace())
    assert "mesh authority narrowed" in result.result.content


@pytest.mark.parametrize("mesh", [22], indirect=True)
def test_epoch_22_preserves_mesh_without_verified_attention(mesh):
    env, trust, _, _ = mesh
    assert trust.policy.inspect().receiving == "ready"
    item = env.ask("B")
    candidate, inquiry = reply(env, trust, item, operation="pre-cutover")
    assert AttentionReplies(env.home, env.sid("B")).record_message_reply(candidate, inquiry).status == "unverified"
    record = env.record("B", item)
    assert record.status == "open" and record.resolved_by is None
    assert record.unverified_replies[0].message_id == candidate.message_id


def test_epoch_22_writer_refuses_the_cutover_home(mesh):
    env, trust, _, _ = mesh
    item = env.ask("B")
    candidate, inquiry = reply(env, trust, item, operation="cutover")
    assert AttentionReplies(env.home, env.sid("B")).record_message_reply(candidate, inquiry).status == "applied"
    before = env.record_bytes("B", item)
    with pytest.raises(StorageFormatError), open_writer(env.home, capability=22):
        pytest.fail("epoch-22 writer opened an epoch-23 home")
    assert env.record_bytes("B", item) == before
