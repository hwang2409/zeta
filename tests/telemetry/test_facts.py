"""The committed ordinal is the only authority for lost receipts."""

from dataclasses import asdict, replace

import pytest

from tests.support.capture import SettlingRecorder
from zeta.session_incarnation import create_incarnation, current_owner
from zeta.telemetry import facts
from zeta.telemetry.owner import HomeOwner, ProjectOwner
from zeta.telemetry.receiver import facts as projection
from zeta.telemetry.receiver import store
from zeta.telemetry.receiver.reader import iter_operations


@pytest.fixture
def operation(tmp_path):
    telemetry = tmp_path / 'telemetry'
    telemetry.mkdir(mode=0o700)
    (telemetry / 'home-id').write_text('a' * 32 + '\n')
    path = telemetry / 'telemetry.sqlite3'
    store.open_database(path)
    db = store._connect(path)
    owner = ProjectOwner.for_project('sample')
    opening = facts.Batch(owner, 'b' * 32, facts.Anchor('c' * 32, 1, (), 100, 50), 0,
                          facts.Record(0, 0, facts.Operation(facts.Kind.MODEL, turn_id='turn', parent_id='parent')))
    try:
        yield tmp_path, db, opening
    finally:
        db.close()


def commit(db, home, batch, cutoff=0):
    return projection.commit(db, home, facts.decode(facts.encode(batch)), cutoff, admits_raw=lambda: True)


@pytest.mark.parametrize('committed_before_ack_loss', [True, False])
def test_reconcile_only_missing_suffix(operation, committed_before_ack_loss):
    home, db, opening = operation
    commit(db, home, opening)
    decision = replace(opening, record=facts.Record(1, 1, facts.DecisionFact(facts.Decision.RETRY)))
    if committed_before_ack_loss:
        commit(db, home, decision)
    report = replace(opening, record=None, uncertain=facts.Uncertain(1, 1, 2))
    assert commit(db, home, report) == (None, 0 if committed_before_ack_loss else 1)
    changes = db.total_changes
    assert commit(db, home, report) == (None, 0)
    assert db.total_changes == changes
    terminal = replace(opening, record=facts.Record(2, 3, facts.OperationOutcome(facts.Kind.MODEL, facts.Result.SUCCESS)))
    commit(db, home, terminal)
    page, = iter_operations(home, opening.owner, turn_id='turn')
    assert [row['record_kind'] for row in page['records']] == [
        'open', 'decision' if committed_before_ack_loss else 'loss', 'terminal',
    ]
    assert page['terminal_kind'] == 'success'
    assert page['completeness'] == ('complete' if committed_before_ack_loss else 'telemetry_loss')
    assert iter_operations(home, opening.owner, parent_operation_id='parent') == [page]
    assert iter_operations(home, opening.owner, after=(page['operation_sequence'], page['operation_id'])) == []


def test_expired_report_does_not_recreate_pruned_operation(operation):
    home, db, opening = operation
    commit(db, home, opening)
    assert projection.prune(db, 101) == 1
    report = replace(opening, record=None, uncertain=facts.Uncertain(1, 2, 3))
    for _ in range(2):
        assert commit(db, home, report, cutoff=101) == ('facts_expired_report', 0)
    assert iter_operations(home, opening.owner) == []
    assert db.execute('SELECT count(*) FROM fact_generations').fetchone()[0] == 0


def test_typed_duplicate_conflict_leaves_committed_record_unchanged(operation):
    home, db, opening = operation
    commit(db, home, opening)
    decision = replace(opening, record=facts.Record(1, 1, facts.DecisionFact(facts.Decision.RETRY)))
    assert commit(db, home, decision) == (None, 1)
    assert commit(db, home, decision) == (None, 0)
    conflict = replace(decision, record=facts.Record(1, 1, facts.DecisionFact(facts.Decision.STALL)))
    assert commit(db, home, conflict) == ('facts_idempotence_conflict', 0)
    page, = iter_operations(home, opening.owner)
    assert page['records'][1]['scalar']['trigger'] == 'retry'
    assert page['completeness'] == 'telemetry_loss'


def test_home_owner_cannot_open_model_operation(operation):
    home, db, opening = operation
    with pytest.raises(store.control.ControlRefused, match='content_invalid'):
        commit(db, home, replace(opening, owner=HomeOwner('a' * 32)))
    assert db.execute('SELECT count(*) FROM fact_operations').fetchone()[0] == 0


@pytest.mark.platform
@pytest.mark.parametrize(('fault_stage', 'fault_at'), [
    ('before_fact_commit', 1),
    ('before_fact_commit', 2),
    ('after_fact_commit_before_ack', 2),
    ('after_fact_commit_before_ack', 1),
])
def test_lost_ack_orders_queued_facts_after_receiver_receipt(operation, fault_stage, fault_at):
    from tests.support.owned import hang_guard
    from tests.support.sockets import short_socket_path
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.health import Counts, Reason
    from zeta.telemetry.receiver.capture import CaptureServer
    from zeta.telemetry.recorder import ObservationRecorder

    home, _, opening = operation
    path = home / 'telemetry'
    socket_path = short_socket_path(home, 'facts')
    observed_batches = 0
    sent_fault = False

    def fault(stage, _payload):
        nonlocal observed_batches, sent_fault
        if stage == fault_stage:
            observed_batches += 1
            if observed_batches == fault_at:
                sent_fault = True
                raise EOFError('dropped receipt')

    counts = Counts()
    writer = store.Writer(path / 'telemetry.sqlite3', counts=counts)
    writer.start()
    server = CaptureServer(path, writer, home=home, socket_path=socket_path, fault_hook=fault)
    try:
        server.start()
        recorder = SettlingRecorder(ObservationRecorder.for_owner(home, opening.owner))
        handle = recorder.begin_operation(facts.Operation(facts.Kind.MODEL), socket_path=socket_path)
        handle.decision(facts.DecisionFact(facts.Decision.RETRY))
        handle.finish(facts.OperationOutcome(facts.Kind.MODEL, facts.Result.SUCCESS))
        _WRITER.submit(lambda: None).result(timeout=hang_guard(10))
        assert sent_fault
        if (fault_stage, fault_at) == ('before_fact_commit', 1):
            assert iter_operations(home, opening.owner) == []
            assert observed_batches == 2  # opening and one report, no orphan facts
            assert [row['count'] for row in counts.view() if row['reason'] == Reason.FACTS_EXPIRED_REPORT] == [1]
            return
        page, = iter_operations(home, opening.owner)
        middle = 'decision' if fault_stage == 'after_fact_commit_before_ack' else 'loss'
        assert [row['record_kind'] for row in page['records']] == ['open', middle, 'terminal']
        assert page['terminal_kind'] == 'success'
    finally:
        server.close()
        writer.close()


def test_v9_migration_keeps_observation_sequence_and_starts_with_empty_facts(operation):
    home, db, _ = operation
    with db:
        for table in (
            'volume_coverage', 'hourly_content_volume', 'hourly_retained_size',
            'fact_records', 'fact_operations', 'fact_generations',
        ):
            db.execute(f'DROP TABLE {table}')
        for statement in ('DROP INDEX output_child_run', 'DROP INDEX output_tool_activity',
                          *(f'ALTER TABLE output_attempts DROP COLUMN {column}'
                            for column in ('tool_activity_id', 'child_run_id', 'series_kind')),
                          *(f'ALTER TABLE viewer_meta DROP COLUMN {column}'
                            for column in ('join_identity_since_sequence', 'content_reclaimed_through_ns'))):
            db.execute(statement)
        db.execute('PRAGMA user_version=9')
        db.execute('UPDATE viewer_meta SET committed_sequence=37, schema_version=9')
    path = home / 'telemetry' / 'telemetry.sqlite3'
    for _ in range(2):
        store.open_database(path)
        assert db.execute('PRAGMA user_version').fetchone()[0] == store.SCHEMA_VERSION
        assert tuple(db.execute('SELECT schema_version, committed_sequence FROM viewer_meta').fetchone()) == (10, 37)
        for table in ('fact_records', 'fact_operations', 'fact_generations'):
            assert db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 0


@pytest.mark.parametrize(('kind', 'detail', 'expected'), [
    (facts.Kind.MODEL, facts.DecisionFact(facts.Decision.HOLD, retry_reason=facts.RetryReason.SUBSCRIPTION_LIMIT,
                                        delay_ms=1350), {'retry_reason': 'subscription_limit', 'delay_ms': 1350}),
    (facts.Kind.MODEL, facts.DecisionFact(facts.Decision.RETRY, retry_reason=facts.RetryReason.OTHER,
                                        delay_ms=500, provider_code='new_provider_code'),
     {'retry_reason': 'other', 'delay_ms': 500, 'provider_code': 'new_provider_code'}),
    (facts.Kind.APPROVAL, facts.DecisionFact(facts.Decision.ALLOW_RULE, binding=facts.ApprovalBinding.PATH,
                                            scope=facts.ApprovalScope.SCOPED),
     {'binding': 'path', 'scope': 'scoped'}),
    (facts.Kind.ATTEMPT, facts.OperationOutcome(facts.Kind.ATTEMPT, facts.Result.FAILED,
                                               terminal_code=facts.ProviderTerminal.HEADER_REJECTED),
     {'terminal_code': 'header_rejected'}),
])
def test_source_details_are_queryable(operation, kind, detail, expected):
    home, db, opening = operation
    if kind is facts.Kind.APPROVAL:
        session = home / 'sessions' / 'session'
        session.mkdir(parents=True)
        create_incarnation(session)
        owner = current_owner(home, session.name)
        assert owner is not None
        opening = replace(opening, owner=owner)
    commit(db, home, replace(opening, record=facts.Record(0, 0, facts.Operation(kind))))
    commit(db, home, replace(opening, record=facts.Record(1, 1, detail)))
    page, = iter_operations(home, opening.owner)
    assert {key: page['records'][1]['scalar'][key] for key in expected} == expected


def test_provider_terminal_vocabulary_mirrors_attempts():
    from zeta.telemetry.capture_client import ATTEMPT_TERMINALS

    assert {terminal.value for terminal in facts.ProviderTerminal} == ATTEMPT_TERMINALS | {'other'}


@pytest.mark.parametrize(('identity', 'valid'), [
    ('root:1', True), ('root:1:2', True), ('r' * 64 + ':1' * 16, True),
    ('root:0', False), (':1', False), ('root:1:0', False), ('root:1' + ':1' * 16, False),
])
def test_child_link_accepts_nested_run_ids_only(identity, valid):
    # A nested child's run id is "<root>:<n>:<m>"; its child operations must keep their link.
    link = facts.LinkFact('child', identity)
    if valid:
        facts.validate(link)
    else:
        with pytest.raises(ValueError):
            facts.validate(link)


@pytest.mark.parametrize('value', ['with whitespace', 'p' * 65, 'AKIA0000000000000000'])
def test_only_safe_bounded_provider_codes_are_accepted(value):
    assert facts.open_provider_code(value) is None


def test_approval_binding_vocabulary_mirrors_tool_registry():
    from zeta.tools.registry import ApprovalBinding

    assert {binding.value for binding in facts.ApprovalBinding} == {binding.value for binding in ApprovalBinding} | {'other'}


@pytest.mark.parametrize(('succeeded', 'busy', 'trigger', 'result'), [
    (True, False, 'checkpoint', 'success'),
    (False, True, 'checkpoint_busy', 'refused'),
    (False, False, 'checkpoint', 'failed'),
])
def test_checkpoint_source_mirror(operation, succeeded, busy, trigger, result):
    home, db, _ = operation
    projection.checkpoint(db, home, succeeded=succeeded, busy=busy, before=17000, after=15000)
    row, = iter_operations(home, HomeOwner('a' * 32))
    assert row['terminal_kind'] == result
    scalar = row['records'][1]['scalar']
    assert (scalar['trigger'], scalar['before'], scalar['after']) == (trigger, 17000, 15000)


def test_capacity_state_source_mirror(operation):
    from types import SimpleNamespace

    from zeta.telemetry.health import CapacityState

    home, db, _ = operation
    expected = {
        CapacityState.REFUSING: 'capacity_refused',
        CapacityState.RECLAIMING: 'reclaim',
        CapacityState.RECLAIM_STALLED: 'stall',
        CapacityState.AVAILABLE: 'resume',
    }
    assert set(expected) == set(CapacityState)
    before = SimpleNamespace(capacity_state=CapacityState.AVAILABLE, used_bytes=100)
    for after_state, trigger in expected.items():
        after = SimpleNamespace(capacity_state=after_state, used_bytes=99)
        projection.capacity(db, home, before, after)
        rows = iter_operations(home, HomeOwner('a' * 32))
        assert rows[-1]['records'][1]['scalar']['trigger'] == trigger
        before = after


@pytest.fixture
def source_projection(tmp_path):
    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from zeta.telemetry.attempt_output import _WRITER

    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')

        def readback():
            _WRITER.submit(lambda: None).result(hang_guard())
            return iter_operations(env.home, env.owner)

        yield env.recorder, readback


@pytest.mark.platform
@pytest.mark.parametrize(('branch', 'expected', 'decision'), [
    ('deny_rule', 'scoped', 'deny'),
    ('ask_rule', 'scoped', 'ask'),
    ('allow_rule', 'scoped', 'allow'),
    ('session_grant', 'unscoped', 'allow'),
    ('default_policy', 'unscoped', 'ask'),
])
def test_approval_rule_source_mirror(source_projection, branch, expected, decision):
    from zeta.core.approval import ApprovalPolicy, ApprovalRequest, ApprovalRule
    from zeta.protocol.types import ToolCall
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    rule = ApprovalRule('demo', 'selected-*')
    rules = {
        'deny_rule': {'always_deny': (rule,)},
        'ask_rule': {'always_ask': (rule,)},
        'allow_rule': {'always_allow': (rule,)},
    }
    policy = ApprovalPolicy(**rules.get(branch, {}))
    policy.capture_recorder = recorder
    if branch == 'session_grant':
        policy.remember_allow(ApprovalRequest('request', ToolCall('request', 'demo', {})))
    capability = ResolvedCapability('demo', None, True, 'arg', 'selected-id', ApprovalBinding.NONE, None)
    assert policy.decide(capability).value == decision
    row, = rows()
    scalar = row['records'][1]['scalar']
    assert (scalar['trigger'], scalar['binding'], scalar['scope']) == (branch, 'none', expected)


@pytest.mark.platform
@pytest.mark.parametrize(('state', 'reason'), [
    ('loaded', None), ('missing', 'skill_unavailable'), ('read_failed', 'skill_read_failed'),
])
async def test_skill_load_source_mirror(source_projection, tmp_path, monkeypatch, state, reason):
    import asyncio
    import threading
    from types import SimpleNamespace

    from tests.support.owned import await_or_fail, hang_guard
    from zeta.skills.catalog import SkillCatalog, SkillMeta
    from zeta.telemetry.fact_versions import artifact
    from zeta.telemetry.final_body import tool_observation_scope
    from zeta.tools import skill

    recorder, rows = source_projection
    path = tmp_path / 'skill.md'
    if state == 'loaded':
        path.write_text('---\nname: sample\ndescription: sample skill\n---\nactual loaded body\n')

    catalog = SkillCatalog.empty() if state == 'missing' else SkillCatalog((SkillMeta('sample', 'sample skill', [], path),))
    registry = SimpleNamespace(skill_catalog=catalog)
    if state == 'loaded':
        loop = asyncio.get_running_loop()
        entered = loop.create_future()
        release = threading.Event()

        def blocked_digest(dimension, text):
            loop.call_soon_threadsafe(entered.set_result, threading.get_ident())
            assert release.wait(hang_guard()), 'test did not release skill digest'
            return artifact(dimension, text)

        monkeypatch.setattr(skill, 'artifact', blocked_digest)
        with tool_observation_scope(recorder, 'activity', 'sample-call'):
            task = asyncio.create_task(skill._load(registry, {'name': 'sample'}))
        try:
            digest_thread = await await_or_fail(entered, what='skill digest started')
            assert digest_thread != threading.get_ident()
            assert task.done(), 'successful skill load is still waiting for the blocked telemetry digest'
            assert not task.cancel(), 'telemetry left the successful tool vulnerable to cancellation'
            loaded = task.result()
            assert loaded.strip() == 'actual loaded body'
            expected_digest = artifact(facts.Dimension.SKILL, loaded).value
        finally:
            release.set()
            if not task.done():
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(task, what='skill load cancellation')
    else:
        with (
            tool_observation_scope(recorder, 'activity', 'sample-call'),
            pytest.raises(ValueError if state == 'missing' else FileNotFoundError),
        ):
            await skill._load(registry, {'name': 'sample'})
        expected_digest = None
    row, = rows()
    assert row['terminal_kind'] == ('success' if state == 'loaded' else 'failed')
    assert row['records'][1]['scalar'] == {
        'dimension': 'skill', 'value': expected_digest, 'reason': reason, 'instruction_component': None,
    }


_RETRY_SOURCE_CASES = [
    ('server_error', 'provider_retry'), ('timeout', 'provider_retry'),
    ('transport_error', 'provider_retry'), ('http_error', 'provider_retry'),
    ('stream_error', 'provider_retry'), ('invalid_request_error', 'provider_retry'),
    ('rate_limit_error', 'provider_retry'), ('overloaded_error', 'provider_retry'),
    ('backend_error', 'provider_retry'), ('stream_stall', 'provider_stall'),
    ('account_lock_timeout', 'account_lock_wait'), ('new_provider_code', 'provider_retry'),
]


def test_retry_reason_case_inventory():
    # Subscription selection originates in the hold plan, not the ordinary error classifier.
    assert {reason for reason, _ in _RETRY_SOURCE_CASES if reason != 'new_provider_code'} | {
        'subscription_limit', 'other',
    } == set(facts.RetryReason)


@pytest.mark.platform
@pytest.mark.parametrize(('reason', 'event_kind'), _RETRY_SOURCE_CASES)
async def test_retry_wait_source_mirror(source_projection, reason, event_kind):
    from contextlib import aclosing

    from tests.support.completion import ManualDeadlineClock
    from tests.test_completion_owner import (
        _AttemptBackend,
        _SequenceAttempt,
    )
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.providers.completion import (
        CompletionControl,
        CompletionRetryBudget,
        ResetPolicy,
    )
    from zeta.providers.stream_attempt import AttemptSignal, TransportActivity
    from zeta.telemetry.final_body import logical_call_scope

    recorder, rows = source_projection
    waits = []

    async def wait(delay):
        waits.append(delay)

    class Failure(RuntimeError):
        retryable = True
        retry_after = 1.375
        is_stall = reason == 'stream_stall'

    failure = Failure('retry fixture')
    if reason in {'stream_error', 'invalid_request_error', 'overloaded_error', 'rate_limit_error'}:
        failure.retry_reason = reason
    elif reason == 'http_error':
        failure.status_code = 503
    elif reason != 'backend_error':
        failure.code = reason
    sentinel = AttemptSignal(TransportActivity.MODEL_PROGRESS, StreamEvent(StreamEventType.MESSAGE_END))
    backend = _AttemptBackend([_SequenceAttempt(failure), _SequenceAttempt(sentinel)], ManualDeadlineClock(), wait=wait)
    control = CompletionControl(None, ResetPolicy.NO_RESET, CompletionRetryBudget(), None)
    with logical_call_scope(recorder=recorder, logical_owner_class='session'):
        async with aclosing(backend.complete([], [], control=control)) as run:
            retry = await anext(run)
            assert retry.type is StreamEventType.RETRY and retry.data['kind'] == event_kind
            assert retry.data['reason'] == reason and retry.data['delay'] == 1.375
            selected = [r['scalar'] for row in rows() for r in row['records'] if r['scalar'].get('retry_stage')]
            assert [r['retry_stage'] for r in selected] == ['selected']
            assert backend.created == 1 and waits == []
            assert (await anext(run)).type is StreamEventType.MESSAGE_END
    assert backend.created == 2 and waits == [retry.data['delay']]
    assert control.budget.records[-1] == {
        'attempt': 2, 'reason': reason, 'delay': retry.data['delay'], 'decision': 'retried',
    }
    executed, = [(row, r['scalar']) for row in rows() for r in row['records'] if r['scalar'].get('retry_stage') == 'wait']
    assert executed[0]['terminal_kind'] == 'success'
    assert executed[1] == {**selected[0], 'retry_stage': 'wait'}
    assert (executed[1]['trigger'], executed[1]['retry_reason'], executed[1]['delay_ms'], executed[1]['provider_code']) == (
        'stall' if reason == 'stream_stall' else 'retry',
        'other' if reason == 'new_provider_code' else reason,
        round(retry.data['delay'] * 1000),
        reason if reason == 'new_provider_code' else None,
    )


@pytest.mark.platform
@pytest.mark.parametrize(('branch', 'decision', 'terminal'), [
    ('headless_ask_denied', 'deny', 'refused'),
    ('user_resolution', 'deny', 'refused'),
    ('user_resolution', 'allow', 'authorized'),
    ('abort_race', None, 'cancelled'),
    ('abort_race', 'allow', 'authorized'),
    ('abort_race', 'deny', 'refused'),
])
async def test_approval_settlement_source_mirror(source_projection, tmp_path, monkeypatch, branch, decision, terminal):
    from zeta.core.abort import AbortSignal
    from zeta.core.approval import ApprovalPolicy
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import ToolCall
    from zeta.storage_format import advance
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    abort = AbortSignal()
    advance(tmp_path, expected_epoch=0)
    store = ConversationStore(tmp_path / 'approval-store', cwd=tmp_path)
    policy = ApprovalPolicy(store=store)
    policy.capture_recorder = recorder
    policy.asks_deny = branch == 'headless_ask_denied'
    call = ToolCall('request', 'demo', {})
    capability = ResolvedCapability('demo', None, True, None, None, ApprovalBinding.NONE, None)

    def settle():
        if branch == 'abort_race':
            if decision is not None:
                read = store.approval_state_fresh

                async def resolve_between_read_and_abort(request_id):
                    snapshot = await read(request_id)
                    assert snapshot is not None and snapshot[1] is None
                    assert policy.resolve(call.id, decision)
                    monkeypatch.setattr(store, 'approval_state_fresh', read)
                    return snapshot

                # test-contract: seam force a committed resolution after the waiter's unresolved read.
                monkeypatch.setattr(store, 'approval_state_fresh', resolve_between_read_and_abort)
            abort.abort()
        else:
            assert policy.resolve(call.id, decision)

    try:
        prepared = await policy.prepare_request(
            store, call, capability, key=call.id, rule_cwd=str(tmp_path), target_cwd=lambda: str(tmp_path),
        )
        if branch == 'headless_ask_denied':
            assert prepared is None
        else:
            assert prepared is not None
            assert prepared.request_id == call.id
        result = await policy.authorize(call, abort, capability=capability, on_pending=settle)
        assert result == decision
        saved = await store.approval_state(call.id)
        durable = await policy.durable_resolution(call.id)
        durable_decision = await policy.durable_decision(call.id)
        if branch == 'headless_ask_denied':
            assert durable is None and durable_decision is None
        else:
            assert durable is not None and durable['request_id'] == call.id
            assert durable['decision'] == durable_decision == (decision or 'abort')
        if branch == 'headless_ask_denied':
            assert saved is None
        else:
            assert saved is not None and saved[1] == (decision if decision is not None else 'abort')
    finally:
        store.close()
    published = [row for row in rows() if any(r['scalar'].get('trigger') == 'publish' for r in row['records'])]
    if prepared is None:
        assert published == []
    else:
        publication, = published
        assert publication['terminal_kind'] == 'ask_required'
        assert any(r['scalar'] == {'kind': 'tool', 'identity': prepared.request_id} for r in publication['records'])
        detail, = [r['scalar'] for r in publication['records'] if r['record_kind'] == 'decision']
        assert (detail['binding'], detail['scope']) == ('none', 'other')
    row, = [row for row in rows() if any(record['scalar'].get('trigger') == branch for record in row['records'])]
    assert row['terminal_kind'] == terminal
    assert any(record['scalar'] == {'kind': 'tool', 'identity': call.id} for record in row['records'])


@pytest.mark.platform
@pytest.mark.parametrize('reuse', [False, True])
def test_writer_startup_mirrors_schema_sandbox_and_exact_owner_transition(tmp_path, reuse):
    import os
    import sys
    import time

    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from zeta.core.session import SessionManager
    from zeta.storage_format import advance
    from zeta.telemetry.attempt_output import _WRITER, _birth, _exchange
    from zeta.telemetry.capture_client import FrameType, encode_frame
    from zeta.telemetry.fact_versions import decision
    from zeta.telemetry.health import ProcessHealth

    def seed_identity(path):
        advance(path.parent.parent, expected_epoch=0)
        (path.parent / 'home-id').write_text('a' * 32 + '\n')

    home_owner = HomeOwner('a' * 32)
    with _capture_env(tmp_path, use_default_socket=False, seed_db=seed_identity) as env:
        decision(env.recorder, facts.Kind.SESSION, facts.Decision.ACCEPTED, socket_path=env.socket_path)
        _WRITER.submit(lambda: None).result(hang_guard())
        live, = iter_operations(env.home, env.owner)
        assert live['terminal_kind'] == 'success'
        startup = [row for row in iter_operations(env.home, home_owner) if row['operation_kind'] == 'restart']
        versions = {record['scalar']['dimension']: record['scalar']['value']
                    for row in startup for record in row['records'] if record['record_kind'] == 'version'}
        path = env.telemetry_dir / 'telemetry.sqlite3'
        connection = store._connect(path)
        try:
            page_size = connection.execute('PRAGMA page_size').fetchone()[0]
        finally:
            connection.close()
        health = ProcessHealth()
        assert len({row['generation'] for row in startup}) == 1
        assert {row['order_state'] for row in startup} == {'observed_only'}
        reasons = {record['scalar']['dimension']: record['scalar']['reason']
                   for row in startup for record in row['records'] if record['record_kind'] == 'version'}
        assert reasons['dirty'] == 'not_observable'
        assert reasons['build'] == ('unavailable' if health.sha is None else None)
        assert versions == {
            'zeta': health.version, 'build': health.sha, 'dirty': None,
            'python': '.'.join(map(str, sys.version_info[:3])), 'platform': sys.platform,
            'fact_schema': 1, 'telemetry_schema': store.SCHEMA_VERSION, 'page_size': page_size,
            'sandbox': {'darwin': 'darwin_descriptor_only', 'linux': 'linux_descriptor_only'}[sys.platform],
        }

        manager = SessionManager(env.home)
        try:
            assert manager.delete(env.owner.source_session_id) is None
        finally:
            manager._release_storage_lease()
        assert iter_operations(env.home, env.owner) == []
        new_owner = None
        if reuse:
            session = env.home / 'sessions' / env.owner.source_session_id
            session.mkdir()
            create_incarnation(session)
            new_owner = current_owner(env.home, env.owner.source_session_id)
            assert new_owner is not None and new_owner != env.owner
            assert iter_operations(env.home, new_owner) == []

        pid = os.getpid()
        opening = facts.Batch(
            env.owner, 'd' * 32, facts.Anchor('e' * 32, pid, _birth(pid), time.time_ns(), time.monotonic_ns()),
            0, facts.Record(0, 0, facts.Operation(facts.Kind.SESSION)),
        )
        frame = encode_frame(FrameType.FACT_BATCH, facts.encode(opening))
        reason = _exchange(env.home, env.socket_path, frame, tries=1)
        assert reason == ('source_replaced' if reuse else 'source_absent')
        assert iter_operations(env.home, env.owner) == []
        if new_owner is not None:
            assert iter_operations(env.home, new_owner) == []

    writer = store.Writer(path)
    writer.start()
    try:
        transition, = [row for row in iter_operations(env.home, home_owner)
                       if row['operation_kind'] == 'owner_transition']
        assert transition['terminal_kind'] == ('source_replaced' if reuse else 'source_absent')
        opening = transition['records'][0]['scalar']
        assert opening['subject_owner'] == asdict(env.owner)
        assert opening['current_owner'] == (asdict(new_owner) if new_owner else None)
        assert iter_operations(env.home, env.owner) == []
    finally:
        writer.close()


@pytest.mark.platform
@pytest.mark.parametrize(('branch', 'wake', 'wait_result'), [
    ('elapsed', 'hold_outwaited', 'success'),
    ('relogin', 'resume', 'success'),
    ('switch', 'account_switch', 'failed'),
    ('abandoned', None, None),
    ('subscription', 'hold_outwaited', 'success'),
    ('failed', None, 'failed'),
    ('cancelled', None, 'cancelled'),
])
async def test_provider_hold_wake_mirror(source_projection, tmp_path, branch, wake, wait_result):
    import asyncio
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from tests.support.completion import ManualDeadlineClock
    from tests.test_completion_owner import (
        _AttemptBackend,
        _SequenceAttempt,
    )
    from tests.test_rate_limit_hold import LongRateLimitError
    from zeta.accounts._credential_identity import credential_fingerprint
    from zeta.accounts.exhaustion import SubscriptionLimit
    from zeta.accounts.store import AccountId
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.providers.completion import (
        CompletionControl,
        CompletionRetryBudget,
        ProviderAccountSwitched,
        ResetPolicy,
    )
    from zeta.providers.rate_limit_hold import caller_outwaited
    from zeta.providers.stream_attempt import AttemptSignal, TransportActivity
    from zeta.telemetry.final_body import logical_call_scope

    recorder, rows = source_projection
    credential = tmp_path / 'credential'
    credential.write_text('old')
    account = 1
    waits = []
    comparisons = []
    token_store = SimpleNamespace(path=credential)

    async def wait(delay):
        nonlocal account
        waits.append(delay)
        prior = credential_fingerprint(token_store), account
        if branch == 'failed':
            raise OSError('retry wait failed')
        if branch == 'cancelled':
            raise asyncio.CancelledError
        if branch == 'relogin':
            credential.write_text('new generation')
        elif branch == 'switch':
            account = 2
            credential.write_text('new generation')  # account change takes precedence

        comparisons.append((prior, (credential_fingerprint(token_store), account)))

    error = LongRateLimitError('held')
    if branch == 'subscription':
        error.subscription_limit = SubscriptionLimit(AccountId('codex', 'test'), datetime.now(UTC) + timedelta(seconds=1), 300)
    failure = _SequenceAttempt(error)
    success = _SequenceAttempt(AttemptSignal(TransportActivity.MODEL_PROGRESS, StreamEvent(StreamEventType.MESSAGE_END)))
    backend = _AttemptBackend([failure, success], ManualDeadlineClock(), wait=wait)
    backend.token_store = token_store
    control = CompletionControl(None, ResetPolicy.NO_RESET, CompletionRetryBudget(), None, account_generation=lambda: account)
    with logical_call_scope(recorder=recorder, logical_owner_class='session', group_id='held-call'):
        run = backend.complete([], [], control=control)
        try:
            event = await run.__anext__()
            assert event.type is StreamEventType.RETRY
            assert event.data['kind'] == 'provider_rate_limit_hold'
            assert caller_outwaited(event.data) is True
            opened, selected = rows()
            if branch == 'switch':
                with pytest.raises(ProviderAccountSwitched):
                    await run.__anext__()
            elif branch in {'failed', 'cancelled'}:
                with pytest.raises(OSError if branch == 'failed' else asyncio.CancelledError):
                    await run.__anext__()
            elif branch != 'abandoned':
                assert (await run.__anext__()).type is StreamEventType.MESSAGE_END
        finally:
            await run.aclose()
    assert any(record['scalar'].get('trigger') == 'attempt_opened'
               and record['scalar']['before'] == 1 for record in opened['records'])
    hold, = [record['scalar'] for record in selected['records'] if record['record_kind'] == 'decision']
    assert hold['retry_stage'] == 'selected'
    assert selected['terminal_kind'] == 'success'
    assert hold['trigger'] == 'hold'
    if branch == 'subscription':
        assert event.data['limit'] == 'subscription' and hold['retry_reason'] == 'subscription_limit'
    actual_reason = hold['provider_code'] if hold['retry_reason'] == 'other' else hold['retry_reason']
    assert actual_reason == event.data['reason']
    assert hold['delay_ms'] == round(event.data['delay'] * 1000)
    if branch == 'abandoned':
        assert not waits
        assert rows() == [opened, selected]
        return
    if branch in {'failed', 'cancelled'}:
        _, _, wait_row = rows()
        assert wait_row['terminal_kind'] == wait_result and backend.created == 1
        return
    assert sum(waits) == (event.data['delay'] if branch in {'elapsed', 'subscription'} else 5)
    assert comparisons
    for (old_credential, old_account), (new_credential, new_account) in comparisons:
        assert (old_credential != new_credential) is (branch in {'relogin', 'switch'})
        assert (old_account != new_account) is (branch == 'switch')
    _, _, wait_row, wake_row, *successor = rows()
    if branch == 'switch':
        assert not successor
    else:
        following, = successor
        opened_fact, = [record['scalar'] for record in following['records'] if record['record_kind'] == 'decision']
        product_attempt = control.budget.attempt_records[-1]
        assert (opened_fact['trigger'], opened_fact['before']) == (
            'probe_opened' if product_attempt.get('probe') else 'attempt_opened', product_attempt['attempt'],
        )
    assert wait_row['terminal_kind'] == wait_result
    executed, = [record['scalar'] for record in wait_row['records'] if record['record_kind'] == 'decision']
    assert executed == {**hold, 'retry_stage': 'wait'}
    assert [record['subtype'] for record in wake_row['records'] if record['record_kind'] == 'decision'] == [wake]
    for row in (selected, wait_row, wake_row):
        assert any(record['scalar'] == {'kind': 'call', 'identity': 'held-call'} for record in row['records'])


@pytest.mark.platform
@pytest.mark.parametrize('cut', ['evaluate', 'explicit_deny', 'decide'])
async def test_protected_session_denial_mirror(source_projection, tmp_path, cut):
    from zeta.core.approval import ApprovalDecision, ApprovalPolicy
    from zeta.core.approval._sessions_guard import SESSIONS_PROTECTED
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry

    recorder, rows = source_projection
    sessions = tmp_path / 'sessions'
    sessions.mkdir()
    guard = ApprovalPolicy(default=ApprovalDecision.ALLOW, sessions_dir=sessions)
    guard.capture_recorder = recorder
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    try:
        capability = registry.resolve_call('write', {'path': str(sessions / 'meta.json'), 'content': '{}'})
        if cut == 'decide':
            assert guard.decide(capability) is ApprovalDecision.DENY
        else:
            authorization = (await guard.explicit_deny(capability) if cut == 'explicit_deny'
                             else guard._evaluate_capability(capability, str(tmp_path), None, False))
            assert authorization is not None
            assert (authorization.decision, authorization.reason) == (ApprovalDecision.DENY, SESSIONS_PROTECTED)
    finally:
        await registry.close()
    row, = rows()
    scalar, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'decision']
    assert (scalar['trigger'], scalar['binding'], scalar['scope'], row['terminal_kind']) == (
        'sessions_protected', 'path', 'unscoped', 'refused',
    )


@pytest.mark.platform
@pytest.mark.parametrize('branch', ['open', 'refused', 'exhausted'])
async def test_request_admission_and_dispatch_mirror(source_projection, branch):
    refused = branch == 'refused'
    from tests.support.completion import ManualDeadlineClock
    from tests.test_completion_owner import (
        _AttemptBackend,
        _SequenceAttempt,
    )
    from zeta.core.context_parts.admission import (
        RequestBudgetExceeded,
        SessionRequestAdmission,
    )
    from zeta.protocol.types import (
        Message,
        MessageRole,
        StreamEvent,
        StreamEventType,
        TextContent,
    )
    from zeta.providers.completion import (
        CompletionControl,
        CompletionRetryBudget,
        ResetPolicy,
    )
    from zeta.providers.stream_attempt import AttemptSignal, TransportActivity

    recorder, rows = source_projection
    end = AttemptSignal(TransportActivity.MODEL_PROGRESS, StreamEvent(StreamEventType.MESSAGE_END))
    backend = _AttemptBackend([_SequenceAttempt(end)], ManualDeadlineClock())
    started = []
    messages = [Message(MessageRole.USER, [TextContent('ready')])]
    admission = SessionRequestAdmission(
        estimate=lambda _messages, _tools: 12, budget=lambda: 11 if refused else 12,
        begin_attempt=lambda final, tokens: started.append((final, tokens)), backend=backend,
        inference_span=lambda _backend: None, capture_recorder=recorder,
    )
    if refused:
        with pytest.raises(RequestBudgetExceeded, match='12 of 11 tokens'):
            await admission.admit(messages, [])
        assert not started and backend.created == 0
    else:
        request = await admission.admit(messages, [])
        budget = CompletionRetryBudget(max_attempts=0 if branch == 'exhausted' else 1)
        control = CompletionControl(None, ResetPolicy.NO_RESET, budget, None)
        run = await admission.dispatch(
            backend, request.messages, request.tool_schemas, control=control,
            purpose="foreground", estimated_tokens=request.estimated_tokens,
        )
        try:
            if branch == 'exhausted':
                with pytest.raises(RuntimeError, match='provider retry budget exhausted'):
                    await run.__anext__()
            else:
                assert (await run.__anext__()).type is StreamEventType.MESSAGE_END
        finally:
            await run.aclose()
        assert started == [(request.messages, 12)]
        assert backend.created == (0 if branch == 'exhausted' else 1)
    admitted, *dispatched = rows()
    scalar, = [record['scalar'] for record in admitted['records'] if record['record_kind'] == 'decision']
    assert (scalar['trigger'], scalar['before'], scalar['after'], admitted['terminal_kind']) == (
        ('budget_refused', 12, 11, 'refused') if refused else ('accepted', 12, 12, 'success')
    )
    if refused:
        assert not dispatched
    else:
        dispatch, attempt = dispatched
        assert dispatch['terminal_kind'] == 'success'
        assert [(record['record_kind'], record['subtype']) for record in dispatch['records']] == [
            ('open', 'context'), ('link', 'call'), ('phase', 'dispatch'), ('terminal', 'context'),
        ]
        assert dispatch['records'][-1]['scalar']['count'] == request.estimated_tokens
        assert attempt['operation_kind'] == 'logical_call'
        dispatch_link, = [record['scalar'] for record in dispatch['records'] if record['record_kind'] == 'link']
        attempt_link, = [record['scalar'] for record in attempt['records'] if record['record_kind'] == 'link']
        assert dispatch_link == attempt_link
        attempt_fact, = [record['scalar'] for record in attempt['records'] if record['record_kind'] == 'decision']
        assert (attempt_fact['trigger'], attempt_fact['before'], attempt['terminal_kind']) == (
            ('retry_exhausted', budget.attempts, 'refused') if budget.exhausted
            else ('attempt_opened', budget.attempt_records[0]['attempt'], 'success')
        )


@pytest.mark.platform
def test_retention_quarantine_is_observed_without_attributing_stage(tmp_path):
    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from tests.test_session_retention import (
        _arm_fault_fixture,
        _drive_fault_transaction,
    )
    from zeta.storage_format import advance
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.fact_versions import decision
    from zeta.telemetry.recorder import ObservationRecorder

    def seed_identity(path):
        advance(path.parent.parent, expected_epoch=0)
        (path.parent / 'home-id').write_text('a' * 32 + '\n')

    with _capture_env(tmp_path, seed_db=seed_identity) as env:
        placeholder = env.home / 'sessions' / env.owner.source_session_id
        (placeholder / '.session-incarnation').unlink()
        placeholder.rmdir()
        root = _arm_fault_fixture(env.home)['root']
        recorder = SettlingRecorder(ObservationRecorder.capture(env.home, root))
        assert recorder is not None
        decision(recorder, facts.Kind.SESSION, facts.Decision.ACCEPTED, socket_path=env.socket_path)
        _WRITER.submit(lambda: None).result(hang_guard())
        before, = iter_operations(env.home, recorder.owner)
        assert before['terminal_kind'] == 'success'

    assert not _drive_fault_transaction(env.home, root)
    assert iter_operations(env.home, recorder.owner) == []
    writer = store.Writer(env.telemetry_dir / 'telemetry.sqlite3')
    writer.start()
    try:
        rows = iter_operations(env.home, HomeOwner('a' * 32))
        transition, = [row for row in rows if row['operation_kind'] == 'owner_transition']
        assert transition['terminal_kind'] == 'source_absent'
        opening = transition['records'][0]['scalar']
        assert opening['subject_owner'] == asdict(recorder.owner)
        assert opening['current_owner'] is None
        assert set(opening) == {'subject_owner', 'current_owner', 'observed_at_ns'}
        assert not [row for row in rows if row['operation_kind'] == 'retention']
    finally:
        writer.close()


@pytest.mark.platform
@pytest.mark.parametrize(('outputs', 'source_sizes', 'phases', 'summary_results'), [
    (('brief',), (20,), (('chunk', 1, None),), ('success',)),
    (('', '', ''), (20,), (('chunk', 1, None), ('fallback', None, 'empty_summary')), ('failed', 'failed', 'failed')),
    (('one', 'two', 'combined'), (130, 130), (('map', 2, None), ('reduce', 2, None)), ('success', 'success', 'success')),
    (('y' * 230, '', '', ''), (130, 130),
     (('map', 2, None), ('reduce', 2, None), ('fallback', None, 'empty_summary'),
      ('fallback', None, 'non_reducing')), ('success', 'failed', 'failed', 'failed')),
])
async def test_compaction_phases_and_summary_terminal_mirror(source_projection, outputs, source_sizes, phases, summary_results):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.compaction import CompactionPolicy
    from zeta.protocol.types import Message, MessageRole, TextContent

    recorder, rows = source_projection
    def serialize(_messages, _tools):
        # Drain preceding facts between model calls, not by changing capacity.
        rows()
        return b'{}'

    backend = FakeBackend([ScriptedTurn([TextContent(value)]) for value in outputs], request_serializer=serialize)
    policy = CompactionPolicy(backend, capture_recorder=recorder)
    result = await policy.summarize_chunked(
        [Message(MessageRole.USER, [TextContent('x' * size)]) for size in source_sizes],
        max_source_tokens=60,
    )
    assert result
    assert len(backend.calls) == len(outputs)
    observed = rows()
    actual_phases = [(record['subtype'], record['scalar']['chunk_count'], record['scalar']['fallback_reason'])
                     for row in observed if row['operation_kind'] == 'compaction'
                     for record in row['records'] if record['record_kind'] == 'phase']
    assert sorted(actual_phases) == sorted(phases)
    summaries = [row for row in observed if row['operation_kind'] == 'summary']
    assert [row['terminal_kind'] for row in summaries] == list(summary_results)
    assert all(row['records'][-1]['scalar'].get('count', 0) > 0
               for row in summaries if row['terminal_kind'] == 'success')


@pytest.mark.platform
@pytest.mark.asyncio
async def test_model_cancel_source_mirror(source_projection):
    import asyncio

    from tests.support.completion import ManualDeadlineClock
    from tests.support.owned import await_or_fail
    from tests.test_completion_owner import (
        _AttemptBackend,
        _BlockedAttempt,
        _deadline_control,
    )
    from zeta.telemetry.final_body import logical_call_scope

    recorder, rows = source_projection
    attempt = _BlockedAttempt()
    backend = _AttemptBackend([attempt], ManualDeadlineClock())
    with logical_call_scope(recorder=recorder, logical_owner_class='session', group_id='cancel-model'):
        run = backend.complete([], [], control=_deadline_control(30.0))
        read = asyncio.create_task(run.__anext__())
        try:
            await await_or_fail(attempt.started.wait(), what='model attempt entered its read')
            read.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(read, what='model read cancelled')
        finally:
            attempt.release.set()
            if not read.done():
                read.cancel()
            await await_or_fail(asyncio.gather(read, return_exceptions=True), what='model read joined')
            await run.aclose()
    opened, cancelled = rows()
    assert any(record['subtype'] == 'attempt_opened' for record in opened['records'])
    assert cancelled['operation_kind'] == 'logical_call'
    assert cancelled['terminal_kind'] == 'cancelled'
    assert [(record['subtype'], record['scalar']) for record in cancelled['records']
            if record['record_kind'] == 'link'] == [('call', {'kind': 'call', 'identity': 'cancel-model'})]
    assert [record['subtype'] for record in cancelled['records'] if record['record_kind'] == 'decision'] == ['cancel']


@pytest.mark.platform
@pytest.mark.asyncio
async def test_notification_wake_publication_and_ack_at_receiver(source_projection):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.test_agent import _task_exit_input
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import MessageOrigin, StreamEventType, TextContent
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.storage_format import advance

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    session_dir = recorder.home / 'sessions' / recorder.owner.source_session_id
    def serialize(_messages, _tools):
        rows()  # Admission and assembly submit facts before the provider starts.
        return b'{}'

    with ConversationStore(session_dir) as conversation:
        loop = AgentLoop(
            FakeBackend([ScriptedTurn([TextContent('done')])], request_serializer=serialize), conversation, max_turns=1,
            agent_instance_id='root:1', skill_catalog=SkillCatalog.empty(), capture_recorder=recorder,
        )
        try:
            result = await loop.step_delivery.produce(_task_exit_input('mirror-task'))
            entry, = result.entries
            assert loop.schedule_notification_turn()
            assert not loop.schedule_notification_turn()
            rows()
            loop.cancel_scheduled_notification_turn()
            loop.cancel_scheduled_notification_turn()
            rows()
            events = []
            async for event in loop.run_turn('start', origin=MessageOrigin.USER):
                events.append(event)
                rows()  # Keep the mirror below the separately tested dispatch limit.
            published, = [event for event in events if event.type is StreamEventType.AGENT_NOTIFICATION]
            assert published.data['notification_id'] == entry.id
            assert conversation.agent_notifications() == []
        finally:
            await loop.close()
    observed = []
    for row in rows():
        if row['operation_kind'] == 'notification':
            detail, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'decision']
            links = [record['scalar'] for record in row['records'] if record['record_kind'] == 'link']
            observed.append((detail['trigger'], detail['notification_kind'], links, row['terminal_kind']))
    link = [{'kind': 'notification', 'identity': entry.id}]
    assert published.data['kind'] == entry.data['kind'] == 'task_exited'
    assert observed == [('schedule', None, [], 'success'), ('cancel', None, [], 'success'),
                        ('publish', published.data['kind'], link, 'success'),
                        ('acknowledge', entry.data['kind'], link, 'success')]



def test_notification_kind_vocabulary_matches_durable_source():
    from zeta.core.store._validation import NOTIFICATION_KINDS
    from zeta.telemetry.facts import NotificationKind

    assert {kind.value for kind in NotificationKind if kind is not NotificationKind.OTHER} == set(NOTIFICATION_KINDS)


@pytest.mark.platform
@pytest.mark.parametrize('reuse', [False, True])
def test_owner_change_between_fact_liveness_reads_rolls_back(tmp_path, monkeypatch, reuse):
    import os
    import time
    from contextlib import closing

    from tests.telemetry.test_capture_v2 import _capture_env, _delete_owner
    from zeta.telemetry.attempt_output import _birth, _exchange
    from zeta.telemetry.capture_client import FrameType, encode_frame

    with _capture_env(tmp_path) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')
        pid = os.getpid()
        opening = facts.Batch(
            env.owner, 'd' * 32, facts.Anchor('e' * 32, pid, _birth(pid), time.time_ns(), time.monotonic_ns()),
            0, facts.Record(0, 0, facts.Operation(facts.Kind.SESSION)),
        )
        original = projection._insert
        replacements = []

        def change_owner_after_staging(connection, batch, home):
            result = original(connection, batch, home)
            if batch.operation_id == opening.operation_id:
                assert connection.execute('SELECT 1 FROM fact_operations WHERE operation_id=?',
                                          (opening.operation_id,)).fetchone() is not None
                replacements.append(_delete_owner(home, replace=reuse))
            return result

        # test-contract: seam change the actual source only after SQL is staged and before its liveness recheck.
        monkeypatch.setattr(projection, '_insert', change_owner_after_staging)
        frame = encode_frame(FrameType.FACT_BATCH, facts.encode(opening))
        assert _exchange(env.home, env.socket_path, frame, tries=1) == ('source_replaced' if reuse else 'source_absent')
        new_owner, = replacements
        assert iter_operations(env.home, env.owner) == []
        if reuse:
            assert new_owner is not None and new_owner != env.owner
            assert iter_operations(env.home, new_owner) == []
        with closing(store._connect(env.telemetry_dir / 'telemetry.sqlite3')) as connection:
            assert connection.execute('SELECT 1 FROM fact_operations WHERE operation_id=?',
                                      (opening.operation_id,)).fetchone() is None
            assert connection.execute('SELECT 1 FROM fact_generations WHERE generation=?',
                                      (opening.anchor.generation,)).fetchone() is None


@pytest.mark.platform
@pytest.mark.asyncio
async def test_tool_cancel_request_and_partial_receipt_at_receiver(source_projection):
    import asyncio

    from tests.support.branch_reads import branch_messages
    from tests.support.fake_backend import FakeBackend
    from tests.support.owned import await_or_fail
    from zeta.core.abort import AbortSignal
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import ToolCall, ToolUseContent
    from zeta.runtime.execution import run_handler_with_abort
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.storage_format import advance
    from zeta.telemetry.final_body import tool_observation_scope

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    session_dir = recorder.home / 'sessions' / recorder.owner.source_session_id
    call = ToolCall('mirror-cancelled-tool', 'cancel_me', {})
    entered, release, interrupted = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def handler(_arguments):
        entered.set()
        try:
            await await_or_fail(release.wait(), what='cancelled tool fixture release')
        except asyncio.CancelledError:
            interrupted.set()
            raise
        return 'not cancelled'

    with ConversationStore(session_dir) as conversation:
        loop = AgentLoop(FakeBackend([]), conversation, skill_catalog=SkillCatalog.empty(), capture_recorder=recorder)
        signal = AbortSignal()
        try:
            with tool_observation_scope(recorder, 'b' * 32, call.id):
                task = asyncio.create_task(run_handler_with_abort(handler, {}, signal, None, call.id))
                try:
                    await await_or_fail(entered.wait(), what='tool handler entered')
                    signal.abort()
                    result = await await_or_fail(task, what='tool cancellation completes')
                    assert interrupted.is_set() and result.is_canceled
                finally:
                    release.set()
                    await await_or_fail(asyncio.gather(task, return_exceptions=True), what='tool handler joined')
            requested, = rows()
            assert requested['terminal_kind'] == 'cancelled'
            # test-contract: seam exercise the partial-turn persistence owner, not a fabricated result fact.
            loop._persist_partial_with_cancelled_tools([ToolUseContent(call)], None)
            receipt, = [msg.tool_result for msg in branch_messages(conversation) if msg.tool_result is not None]
            assert receipt.tool_call_id == call.id and receipt.is_canceled
        finally:
            await loop.close()
    assert [(row['operation_kind'], row['terminal_kind'], [r['subtype'] for r in row['records']
            if r['record_kind'] == 'decision'], [r['scalar'] for r in row['records'] if r['record_kind'] == 'link'])
            for row in rows()] == [
                ('tool', 'cancelled', [trigger], [{'kind': 'tool', 'identity': call.id}])
                for trigger in ('cancel', 'cancel_persisted')
            ]


@pytest.mark.platform
@pytest.mark.parametrize('binding', ['path', 'cwd', 'bash'])
@pytest.mark.parametrize('scope', ['scoped', 'unscoped'])
@pytest.mark.parametrize(('trigger', 'rule_field', 'result', 'terminal'), [
    ('deny_rule', 'always_deny', 'deny', 'refused'),
    ('ask_rule', 'always_ask', 'ask', 'ask_required'),
    ('allow_rule', 'always_allow', 'allow', 'authorized'),
])
async def test_approval_bound_rule_at_receiver(source_projection, tmp_path, binding, scope, trigger, rule_field, result, terminal):
    from zeta.core.approval import ApprovalPolicy, ApprovalRule
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    pattern = {'path': str(tmp_path / 'notes.*'), 'cwd': 'chosen-*', 'bash': 'printf *'}[binding]
    try:
        if binding == 'path':
            capability = registry.resolve_call('read', {'path': str(tmp_path / 'notes.txt')})
        elif binding == 'bash':
            capability = registry.resolve_call('bash', {'command': 'printf hello'})
        else:
            capability = ResolvedCapability('demo', None, True, 'target', 'chosen-id', ApprovalBinding.CWD, None)
        policy = ApprovalPolicy(**{rule_field: (ApprovalRule(capability.tool, pattern if scope == 'scoped' else None),)})
        policy.capture_recorder = recorder
        if binding == 'cwd':
            # test-contract: seam the worker owns delegated policy and produces the authorization binding.
            observed = policy._evaluate_capability(capability, str(tmp_path), str(tmp_path), True).decision
        else:
            observed = policy.decide(capability)
        assert observed.value == result
    finally:
        await registry.close()
    row, = rows()
    detail, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'decision']
    assert (detail['trigger'], detail['binding'], detail['scope'], row['terminal_kind']) == (
        trigger, str(capability.binding), scope, terminal,
    )


@pytest.mark.platform
@pytest.mark.parametrize(('default', 'terminal'), [('deny', 'refused'), ('ask', 'ask_required'), ('allow', 'authorized')])
@pytest.mark.parametrize('tool', ['read', 'bash', 'delegated', 'demo'])
async def test_selected_approval_default_at_receiver(source_projection, tmp_path, default, terminal, tool):
    from zeta.core.approval import ApprovalDecision, ApprovalPolicy
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    policy = ApprovalPolicy(default=ApprovalDecision(default))
    policy.capture_recorder = recorder
    try:
        if tool == 'read':
            capability = registry.resolve_call(tool, {'path': str(tmp_path / 'notes.txt')})
        elif tool == 'bash':
            capability = registry.resolve_call(tool, {'command': 'printf hello'})
        else:
            capability = ResolvedCapability(tool, None, True, None, None,
                                            ApprovalBinding.CWD if tool == 'delegated' else ApprovalBinding.NONE, None)
        if tool == 'delegated':
            # test-contract: seam observe the default selected by delegated authorization.
            product = policy._evaluate_capability(capability, str(tmp_path), str(tmp_path), True).decision
        else:
            product = policy.decide(capability)
        assert product is ApprovalDecision(default)
    finally:
        await registry.close()
    row, = rows()
    detail, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'decision']
    assert (detail['trigger'], detail['binding'], detail['scope'], row['terminal_kind']) == (
        'default_policy', str(capability.binding), 'unscoped', terminal,
    )


@pytest.mark.platform
@pytest.mark.parametrize('terminal', ['success', 'refused', 'failed', 'cancelled'])
async def test_compaction_parent_and_terminal_at_receiver(source_projection, terminal):
    import asyncio

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.support.owned import await_or_fail
    from tests.telemetry.test_agent_spans import ScriptedBackend
    from zeta.compaction import SummaryCompletionError
    from zeta.core.context import BudgetExceeded, ContextAssembler
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        ToolCall,
        with_message_origin,
    )
    from zeta.storage_format import advance

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    summary = 'summary outcome'
    scripted_turn = (ScriptedTurn(tool_calls=[ToolCall('summary-tool', 'noop', {})])
                     if terminal == 'failed' else ScriptedTurn([TextContent(summary)]))
    backend = (ScriptedBackend('claude', 'claude-opus-5-5', ['stall']) if terminal == 'cancelled' else
               FakeBackend([scripted_turn], request_serializer=lambda _messages, _tools: (rows(), b'{}')[1]))
    with ConversationStore(recorder.home / 'sessions' / recorder.owner.source_session_id) as store:
        for value in ['old content ' * 10, 'latest request']:
            store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent(value)]), MessageOrigin.USER))
        assembler = ContextAssembler(
            store, token_budget=1024, retained_tail=1, backend=backend,
            system_prompt=('word ' * 2000 if terminal == 'refused' else 'system'),
        )
        assembler.capture_recorder = recorder
        if terminal == 'refused':
            with pytest.raises(BudgetExceeded, match='system prompt and retained tail'):
                await assembler.assemble_context(force=True)
            assert not backend.calls
            assert store.latest_compaction_marker() is None
        elif terminal == 'failed':
            with pytest.raises(SummaryCompletionError):
                await assembler.assemble_context(force=True)
            assert store.latest_compaction_marker() is None
        elif terminal == 'cancelled':
            task = asyncio.create_task(assembler.assemble_context(force=True))
            try:
                await await_or_fail(backend.stalled.wait(), what='summary dispatch')
                rows()
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(task, what='compaction cancellation')
            assert store.latest_compaction_marker() is None
        else:
            result = await assembler.assemble_context(force=True)
            assert result.messages
            marker = store.latest_compaction_marker()
            assert marker is not None and marker.data['summary'] == summary
            assert len(backend.calls) == 1
        observed = rows()
    parent, = [row for row in observed if row['operation_kind'] == 'compaction' and row['parent_id'] is None]
    assert parent['terminal_kind'] == terminal
    children = [row for row in observed if row['operation_kind'] == 'summary']
    if terminal == 'refused':
        assert children == []
    else:
        child, = children
        assert child['parent_id'] == parent['operation_id']
        assert child['terminal_kind'] == terminal
        if terminal == 'success':
            assert child['records'][-1]['scalar']['count'] == len(summary)
            assert parent['records'][-1]['scalar']['count'] == result.token_count


@pytest.mark.platform
async def test_context_notification_visibility_at_receiver(source_projection):
    from tests.test_agent import _task_exit_input
    from zeta.agent.pending_delivery import StepDeliveryFlow
    from zeta.core.context import ContextAssembler
    from zeta.core.store import ConversationStore
    from zeta.storage_format import advance

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    with ConversationStore(recorder.home / 'sessions' / recorder.owner.source_session_id) as store:
        assembler = ContextAssembler(store, token_budget=8000)
        assembler.capture_recorder = recorder
        flow = StepDeliveryFlow(store, context_assembler=assembler)
        entries = [(await flow.produce(_task_exit_input(name))).entries[0] for name in ('first-task', 'second-task')]
        entry_ids = {entry.id for entry in entries}
        prepared = await flow.prepare_request('after_tools', ())
        assert prepared.overflow_message is None
        before = await assembler.assemble()
        pending_rows = rows()
        published = await flow.acknowledge_active()
        assert {entry.id for entry in published.notifications} == entry_ids
        after = await assembler.assemble()
        committed_rows = rows()

    assert all('first-task' not in str(message.to_dict()) for message in before)
    assert any(all(name in str(message.to_dict()) for name in ('first-task', 'second-task')) for message in after)
    before_ids = {row['operation_id'] for row in pending_rows}
    for state, trigger in [(pending_rows, 'notification_pending'),
                           ([row for row in committed_rows if row['operation_id'] not in before_ids], 'notification_included')]:
        counts = [fact['scalar']['after'] for row in state if row['operation_kind'] == 'context'
                  for fact in row['records'] if fact['subtype'] == trigger]
        assert counts == [len(entry_ids)]


@pytest.mark.platform
async def test_context_assembly_exclusions_at_receiver(source_projection):
    from tests.test_agent import _task_exit_input
    from zeta.agent.pending_delivery import StepDeliveryFlow
    from zeta.core.context import ContextAssembler
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        with_message_origin,
    )
    from zeta.storage_format import advance

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    with ConversationStore(recorder.home / 'sessions' / recorder.owner.source_session_id) as store:
        source = store.append_message(Message(MessageRole.ASSISTANT, [TextContent('covered history')]))
        old = store.append_compaction_marker('obsolete summary', source.seq, source.seq)
        store.append_compaction_marker('active summary', source.seq, source.seq, replaces=[old.id])
        tail = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent('current request')]), MessageOrigin.USER))
        corrupted = Message(MessageRole.ASSISTANT, [TextContent('invalid view')]).to_dict()
        store.append_compaction_marker('invalid marker', source.seq, tail.seq, kind='evict',
                                       view=[{'seq': source.seq, 'message': corrupted}] * 2)
        flow = StepDeliveryFlow(store)
        assert len((await flow.produce(_task_exit_input('not-visible'))).entries) == 1
        assembler = ContextAssembler(store, token_budget=8000)
        assembler.capture_recorder = recorder
        assembled = await assembler.assemble()
        branch_size = len(store.context_refs())
        projected, = [row for row in rows() if row['operation_kind'] == 'context']

    assert len(assembled) == 3
    assert assembled[0].role is MessageRole.COMPACTION
    assert assembled[1].content == [TextContent('active summary')]
    assert assembled[-1].content == [TextContent('current request')]
    observed = {r['subtype']: (r['scalar']['before'], r['scalar']['after']) for r in projected['records']
                if r['record_kind'] == 'decision' and r['subtype'] != 'compaction_skipped'}
    assert observed == {
        'included': (branch_size, len(assembled)),
        'excluded_branch': (None, 1), 'excluded_role': (None, 1), 'excluded_superseded': (None, 1),
    }


@pytest.mark.platform
@pytest.mark.parametrize(('binding', 'delegated'), [('path', False), ('path', True), ('cwd', True)])
async def test_approval_request_binding_at_receiver(source_projection, tmp_path, binding, delegated):
    from zeta.core.approval import ApprovalPolicy
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import ToolCall
    from zeta.storage_format import advance
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    advance(tmp_path, expected_epoch=0)
    target = tmp_path / 'notes.txt'
    target.write_text('fixture')
    with ConversationStore(tmp_path / 'approval-store', cwd=tmp_path) as store:
        policy = ApprovalPolicy(store=store)
        policy.capture_recorder = recorder
        call = ToolCall('bound-request', 'demo', {})
        subject = str(target) if binding == 'path' else 'workspace'
        capability = ResolvedCapability('demo', None, True, 'target', subject, ApprovalBinding(binding), None)
        key = ('child:1', call.id) if delegated else call.id
        request = await policy.prepare_request(store, call, capability, key=key,
                                               rule_cwd=str(tmp_path), target_cwd=lambda: str(tmp_path))
        assert request is not None and request.tool_call == call and request.request_id == call.id
        assert request.resolved_path == (str(target.resolve()) if binding == 'path' else None)
        assert request.effective_cwd == (str(tmp_path.resolve()) if binding == 'cwd' else None)
        policy.discard_authorization(key)

    published, = [row for row in rows() if any(record['subtype'] == 'publish' for record in row['records'])]
    assert published['terminal_kind'] == 'ask_required'
    fact, = [record['scalar'] for record in published['records'] if record['subtype'] == 'publish']
    assert (fact['binding'], fact['scope']) == (binding, 'other')
    assert {'kind': 'tool', 'identity': request.request_id} in [record['scalar'] for record in published['records']]


@pytest.mark.platform
@pytest.mark.parametrize('decision', ['allow', 'deny'])
async def test_delegated_resolution_at_receiver(source_projection, tmp_path, decision):
    from zeta.core.abort import AbortSignal
    from zeta.core.approval import ApprovalPolicy
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import ToolCall
    from zeta.storage_format import advance
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    advance(tmp_path, expected_epoch=0)
    with ConversationStore(tmp_path / 'child-store', cwd=tmp_path) as child:
        policy = ApprovalPolicy()
        policy.capture_recorder = recorder
        call = ToolCall('delegated-request', 'demo', {})
        capability = ResolvedCapability('demo', None, True, None, None, ApprovalBinding.NONE, None)
        key = ('child:1', call.id)

        def resolve_pending():
            assert policy.resolve(key, decision)

        async def unexpected_abort():
            pytest.fail('the delegated resolution did not win')

        observed = await policy.authorize_request(
            child, call, capability, AbortSignal(), key=key, rule_cwd=None, target_cwd=lambda: None,
            persist_request=True, execution_token=None, on_pending=resolve_pending, on_resolved=None,
            abort_or_winner=unexpected_abort,
        )
        assert observed == decision
        assert await policy.durable_decision(key) == decision
        assert await policy.durable_resolution(key) == {'request_id': call.id, 'decision': decision}
        assert await child.approval_state(call.id) == (call, decision)

    row, = [row for row in rows() if any(fact['subtype'] == 'user_resolution' for fact in row['records'])]
    assert row['terminal_kind'] == ('authorized' if decision == 'allow' else 'refused')
    assert {'kind': 'tool', 'identity': call.id} in [fact['scalar'] for fact in row['records']]


@pytest.mark.platform
def test_runtime_generation_survives_producer_restart(source_projection):
    import json
    import subprocess
    import sys

    from tests.support.owned import hang_guard
    from zeta.storage_format import advance

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    producer = '''
import asyncio
import json
import sys
import time
from pathlib import Path
from zeta.core.context import ContextAssembler
from zeta.core.store import ConversationStore
from zeta.telemetry.attempt_output import _WRITER
from zeta.telemetry.final_body import process_generation
from zeta.telemetry.recorder import ObservationRecorder
from zeta.telemetry.owner import SessionOwner

async def main(store, recorder):
    assembler = ContextAssembler(store, token_budget=8000)
    assembler.capture_recorder = recorder
    before = time.time_ns(), time.monotonic_ns()
    for _ in range(2):
        await assembler.assemble()
        _WRITER.submit(lambda: None).result(timeout=10)
    print(json.dumps((process_generation(), before, (time.time_ns(), time.monotonic_ns()))))

home, session, incarnation = sys.argv[1:]
home = Path(home)
with ConversationStore(home / 'sessions' / session) as store:
    asyncio.run(main(store, ObservationRecorder(home, SessionOwner(session, incarnation))))
'''

    def produce():
        return json.loads(subprocess.check_output(
            [sys.executable, '-c', producer, str(recorder.home), recorder.owner.source_session_id,
             recorder.owner.source_incarnation_id], text=True, timeout=hang_guard(),
        ))

    first, second = produce(), produce()
    assert first[0] != second[0]
    publications = [row for row in rows() if row['operation_kind'] == 'context']
    assert [row['generation'] for row in publications] == [first[0]] * 2 + [second[0]] * 2
    anchors = []
    for sample, pair in zip((first, second), (publications[:2], publications[2:]), strict=True):
        opening, following = pair
        assert opening['anchor_sequence'] == following['anchor_sequence']
        assert opening['order_state'] == following['order_state'] == 'observed_only'
        assert sample[1][0] <= opening['wall_ns'] == following['wall_ns'] <= sample[2][0]
        assert sample[1][1] <= opening['monotonic_ns'] == following['monotonic_ns'] <= sample[2][1]
        assert 0 <= opening['start_offset'] < following['start_offset']
        anchors.append(opening['anchor_sequence'])
    assert anchors[0] < anchors[1]


@pytest.mark.platform
@pytest.mark.parametrize('delegated', [False, True])
async def test_retained_session_grant_at_receiver(source_projection, tmp_path, delegated):
    from zeta.core.abort import AbortSignal
    from zeta.core.approval import ApprovalPolicy, ApprovalRequest
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import ToolCall
    from zeta.storage_format import advance
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    advance(tmp_path, expected_epoch=0)
    target = tmp_path / 'grant.txt'
    target.write_text('fixture')
    with ConversationStore(tmp_path / 'approval-store', cwd=tmp_path) as store:
        policy = ApprovalPolicy(store=store)
        policy.capture_recorder = recorder
        call = ToolCall('session-grant', 'demo', {})
        policy.remember_allow(ApprovalRequest(call.id, call, subject=str(target.resolve())))
        capability = ResolvedCapability('demo', None, True, 'target', str(target), ApprovalBinding.PATH, None)
        key = ('child:1', call.id) if delegated else call.id
        args = {'rule_cwd': str(tmp_path), 'target_cwd': lambda: str(tmp_path)}
        grant = await policy.authorize_capability(call, capability, request_key=key, **args)
        assert grant.decision.value == 'allow' and grant.execution.target == str(target.resolve())
        assert await policy.prepare_request(store, call, capability, key=key, **args) is None
        assert await policy.authorize_request(
            store, call, capability, AbortSignal(), key=key, **args, persist_request=True,
            execution_token=call.id, on_pending=None, on_resolved=None,
            abort_or_winner=lambda: pytest.fail('already authorized'),
        ) == 'allow'
        assert policy.consume_execution_binding(call.id) is grant.execution
        assert await store.approval_state(call.id) is None

    row, = rows()
    assert row['terminal_kind'] == 'authorized'
    fact, = [r['scalar'] for r in row['records'] if r['subtype'] == 'session_grant']
    assert (fact['binding'], fact['scope']) == ('path', 'scoped')


@pytest.mark.platform
@pytest.mark.parametrize('recover', [False, True])
async def test_settled_path_approval_terminal_at_receiver(source_projection, tmp_path, recover):
    from zeta.core.abort import AbortSignal
    from zeta.core.approval import ApprovalPolicy, ApprovalRequest
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole, ToolCall, ToolUseContent
    from zeta.storage_format import advance
    from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

    recorder, rows = source_projection
    advance(tmp_path, expected_epoch=0)
    path = tmp_path / 'bound.txt'
    path.write_text('fixture')
    with ConversationStore(tmp_path / 'approval-store', cwd=tmp_path) as store:
        policy = ApprovalPolicy(store=store)
        policy.capture_recorder = recorder
        call = ToolCall('bound-terminal', 'demo', {})
        capability = ResolvedCapability('demo', None, True, 'target', str(path), ApprovalBinding.PATH, None)
        if recover:
            await store.append_message_with_approval_requests_async(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [ApprovalRequest(call.id, call).audit_record()],
            )
            assert policy.resolve(call.id, 'allow')
        else:
            request = await policy.prepare_request(store, call, capability, key=call.id,
                                                   rule_cwd=str(tmp_path), target_cwd=lambda: str(tmp_path))
            assert request.resolved_path == str(path.resolve())

        def resolve():
            assert not recover
            assert policy.resolve(call.id, 'allow')

        decision = await policy.authorize(call, AbortSignal(), capability=capability,
                                          execution_token=call.id, on_pending=resolve)
        assert await policy.durable_decision(call.id) == 'allow'
        binding = policy.consume_execution_binding(call.id)
        if recover:
            assert decision == 'deny' and binding is None
            assert policy.denial_reason(call.id) == 'approval binding unavailable; submit a new tool request'
        else:
            assert decision == 'allow' and binding.target == request.resolved_path
            assert policy.denial_reason(call.id) is None
    trigger = 'binding_unavailable' if recover else 'accepted'
    terminal, = [row for row in rows() if any(r['subtype'] == trigger for r in row['records'])]
    assert terminal['terminal_kind'] == ('refused' if recover else 'authorized')
    assert {'kind': 'tool', 'identity': call.id} in [r['scalar'] for r in terminal['records']]
    detail, = [r['scalar'] for r in terminal['records'] if r['subtype'] == trigger]
    assert detail['binding'] == 'path'


@pytest.mark.platform
@pytest.mark.parametrize('reuse', [False, True])
async def test_context_eviction_selected_plan_at_receiver(source_projection, reuse):
    from tests.test_context_eviction import EmptyEvictionPolicy, text, tool_pair
    from zeta.core.context import ContextAssembler
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import (
        MessageOrigin,
        MessageRole,
        TextContent,
        with_message_origin,
    )
    from zeta.storage_format import advance

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    with ConversationStore(recorder.home / 'sessions' / recorder.owner.source_session_id) as store:
        policy = EmptyEvictionPolicy()
        if reuse:
            store.append_message(with_message_origin(text(MessageRole.USER, 'first request'), MessageOrigin.USER))
            for message in tool_pair('read', 'large-result', 'large output ' * 1500):
                store.append_message(message)
            store.append_message(text(MessageRole.ASSISTANT, 'PR #2372 completed. Read result consumed.'))
        store.append_message(with_message_origin(text(MessageRole.USER, 'latest request'), MessageOrigin.USER))
        assembler = ContextAssembler(store, token_budget=700, retained_tail=1, compaction_policy=policy)
        assembler.capture_recorder = recorder
        if reuse:
            first = await assembler.assemble_context()
            marker_count = store.compaction_marker_count()
            assert marker_count == 1
            marker = store.latest_compaction_marker()
            assert marker is not None and marker.data['fact_floor']
            floor, = [message for message in first.messages if message.metadata.get('fact_floor')]
            assert '#2372' in floor.content[0].text
            eviction, = [row for row in rows() if any(r['subtype'] == 'fact_floor' for r in row['records'])]
            assert {'kind': 'target', 'identity': marker.id} in [r['scalar'] for r in eviction['records']]
            detail, = [r['scalar'] for r in eviction['records'] if r['subtype'] == 'fact_floor']
            assert detail['after'] == marker.data['telemetry']['fact_floor_tokens'] == assembler.token_counter(floor)
        final = await assembler.assemble_context(force=True)
        assert store.compaction_marker_count() == int(reuse)
        assert policy.calls == 0
        if reuse:
            assert final.messages == first.messages
        else:
            assert len(final.messages) == 1
            assert final.messages[0].content == [TextContent('latest request')]
    trigger = 'eviction_reused' if reuse else 'eviction_fallback'
    decision, = [r['scalar'] for row in rows() for r in row['records'] if r['subtype'] == trigger]
    assert decision['after'] == (final.token_count if reuse else None)


@pytest.mark.platform
async def test_context_tail_truncation_at_receiver(source_projection):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.test_context_eviction import text, tool_pair
    from zeta.core.context import ContextAssembler
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import (
        MessageOrigin,
        MessageRole,
        TextContent,
        with_message_origin,
    )
    from zeta.storage_format import advance

    recorder, rows = source_projection
    advance(recorder.home, expected_epoch=0)
    with ConversationStore(recorder.home / 'sessions' / recorder.owner.source_session_id) as store:
        older = text(MessageRole.ASSISTANT, 'older context')
        latest = with_message_origin(text(MessageRole.USER, 'latest request'), MessageOrigin.USER)
        for message in [older, latest, *tool_pair('bash', 'tail-call', 'result' * 200)]:
            store.append_message(message)

        def count(message):
            if message.role is MessageRole.USER:
                return 190
            if message.tool_result is not None:
                return max(20, len(message.tool_result.content) // 10)
            if message.metadata.get('compaction_summary'):
                return 5
            return 20

        assembler = ContextAssembler(
            store, token_budget=260, retained_tail=8, token_counter=count,
            backend=FakeBackend([ScriptedTurn([TextContent('summary')])] * 20),
        )
        assembler.capture_recorder = recorder
        final = await assembler.assemble_context()
        assert final.compacted
        assert not any(message.content == older.content for message in final.messages)
        assert any(message.content == latest.content for message in final.messages)
        assert final.token_count <= 260
    tail, = [r['scalar'] for row in rows() for r in row['records'] if r['subtype'] == 'tail_truncated']
    assert tail['after'] == 190 + 20 + 120
