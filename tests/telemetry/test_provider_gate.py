"""Deterministic adapter-gate checks. This does not qualify a host."""

import asyncio
import json

import pytest

from scripts.bench.telemetry_capture_gate import snapshot
from tests.support.owned import await_or_fail, hang_guard
from tests.support.provider_gate import (
    MATRIX,
    ProviderWorkload,
    observed_offers,
    verify_available,
)
from tests.telemetry.test_final_body_adapters import _capture_env
from zeta.subscription_proxy.request import BODY, decode_json
from zeta.telemetry.attempt_output import _WRITER
from zeta.telemetry.capture_client import ATTEMPT_TERMINALS
from zeta.telemetry.facts import ProviderTerminal
from zeta.telemetry.receiver.reader import iter_operations
from zeta.tools.websearch.codex import CODEX_SEARCH_MODEL

pytestmark = pytest.mark.platform


@pytest.mark.parametrize('case', MATRIX)
async def test_provider_gate_full_tree(case, tmp_path):
    with _capture_env(tmp_path) as env:
        workload = ProviderWorkload(case, env.home, full=False, num_ctx=24_576)
        async with observed_offers() as offers:
            sent = await workload.send(env.session_recorder, socket_path=env.socket_path, keep_body=True)
            rows = await asyncio.to_thread(verify_available, env.home, sent, offers, timeout=20)
        assert len(snapshot(env.home)[2]) == len(rows)
        if case == 'websearch':
            assert rows[0]['facts']['logical_owner_class'] == 'model_tool'
        if case == 'ollama':
            assert json.loads(sent[0].body)['options']['num_ctx'] == 24_576


def test_provider_terminal_vocabulary_matches_output_source():
    assert {code.value for code in ProviderTerminal if code is not ProviderTerminal.OTHER} == ATTEMPT_TERMINALS


@pytest.mark.parametrize(('case', 'expected'), [
    ('anthropic', ['success']), ('codex', ['success']), ('ollama', ['success']),
    ('ollama_reset', ['transport_error', 'success']), ('websearch', ['success']), ('raw', ['frame_rejected']), ('raw_connect', ['connect_replay', 'frame_rejected']),
    ('raw_auth', ['auth_replay', 'frame_rejected']), ('raw_transient', ['transient_replay', 'frame_rejected']),
])
async def test_provider_source_mirror_at_reader(case, expected, tmp_path):
    loop = asyncio.get_running_loop()
    committed = asyncio.Event()

    def notify(stage, _data):
        if stage == 'after_fact_commit_before_ack':
            loop.call_soon_threadsafe(committed.set)

    with _capture_env(tmp_path, fault_hook=notify) as env:
        workload = ProviderWorkload(case, env.home, full=False, num_ctx=24_576)
        def drain_preceding_facts():
            # Each offer still uses the real adapter/dispatcher. Drain only
            # preceding budget/retry records before starting the next burst.
            _WRITER.submit(lambda: None).result(hang_guard())

        async with observed_offers(before_offer=drain_preceding_facts) as offers:
            async def wait_for_attempts(predicate):
                assert offers
                while True:
                    committed.clear()
                    page = await asyncio.to_thread(iter_operations, env.home, offers[0].owner)
                    attempts = [row for row in page if row['operation_kind'] == 'provider_attempt']
                    if predicate(attempts):
                        return attempts
                    await await_or_fail(committed.wait(), what='provider attempt fact commit')

            async def after_send(ordinal):
                # Keep this source test below the separately tested 16-slot cap.
                await wait_for_attempts(lambda attempts: len(attempts) == ordinal and any(
                    record['subtype'] == 'model'
                    for record in attempts[-1]['records'] if record['record_kind'] == 'version'
                ))

            await workload.send(env.session_recorder, socket_path=env.socket_path, after_send=after_send)
            attempts = await wait_for_attempts(lambda rows: len(rows) == len(expected) and all(
                row['terminal_kind'] is not None for row in rows
            ))
        terminal_codes = [record['scalar']['terminal_code'] for row in attempts
                          for record in row['records'] if record['record_kind'] == 'terminal']
        assert terminal_codes == expected
        adapter, model = {
            'anthropic': ('anthropic-messages', 'claude-sonnet-4-6'),
            'codex': ('codex-responses', 'gpt-5.4'),
            'ollama': ('ollama-chat', 'qwen3:8b'),
            'websearch': ('codex-websearch', CODEX_SEARCH_MODEL),
            'raw': ('codex-responses', None),
        }[workload.provider]
        previous = None
        for index, row in enumerate(attempts):
            records = row['records']
            links = {record['subtype']: record['scalar']['identity']
                     for record in records if record['record_kind'] == 'link'}
            offer = offers[index]
            assert records[0]['scalar']['attempt_ordinal'] == offer.facts.attempt_ordinal == index
            assert links['attempt'] == offer.attempt
            assert links['call'] == offer.facts.group_id
            versions = {record['subtype']: (record['scalar']['value'], record['scalar']['reason'])
                        for record in records if record['record_kind'] == 'version'}
            assert versions == {
                'adapter': (adapter, None),
                'endpoint': (offer.facts.endpoint_class, None),
                'serializer': (offer.facts.serializer_version, None),
                'method': ('POST', None),
                'media_type': ('application/json', None),
                'provider': ({'raw': 'codex', 'websearch': 'codex', 'anthropic': 'claude'}.get(workload.provider, workload.provider), None),
                'model': (model, 'not_observable' if model is None else None),
            }
            replay = [record['scalar'] for record in records if record['subtype'] == 'replay']
            if index == 0:
                assert replay == []
                assert 'predecessor' not in links
            else:
                assert links['predecessor'] == previous
                detail, = replay
                assert detail['assistant_reset'] is (case == 'ollama_reset')
            previous = links['attempt']


@pytest.mark.parametrize(('case', 'scalar_key', 'count', 'size'), [
    ('anthropic', 'data', 1, 10_000_000),
    ('anthropic_multi', 'data', 2, 10_000_000),
    ('codex', 'image_url', 1, 20_971_520),
    ('codex_multi', 'image_url', 2, 20_971_520),
    ('raw_connect', None, 0, BODY),
    ('escape_large', None, 0, 32 * 1024 * 1024),
])
async def test_full_fixture_reaches_real_wire(case, scalar_key, count, size, tmp_path):
    workload = ProviderWorkload(case, tmp_path, full=True, num_ctx=24_576)
    sent = await workload.send(keep_body=True)
    if scalar_key is not None:
        def values(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key == scalar_key:
                        yield len(child)
                    else:
                        yield from values(child)
            elif isinstance(value, list):
                for child in value:
                    yield from values(child)

        assert list(values(json.loads(sent[0].body))) == [size] * count
    elif case == 'raw_connect':
        assert all(row.size == size and row.body is workload.raw for row in sent)
        assert decode_json(sent[0].body)['model'] == 'gpt-5.4'
    else:
        assert sent[0].size > size


async def test_provider_gate_receiver_outage_then_recovery(tmp_path):
    from scripts.bench.telemetry_capture_gate import (
        provider_outage,
        receiver,
        synthetic_owner,
    )

    # One request per state, no host timing gates or host workload.
    recorder, _ = synthetic_owner(tmp_path)
    home_id = 'a' * 32
    directory = tmp_path / 'telemetry'
    directory.mkdir(mode=0o700)
    (directory / 'home-id').write_text(home_id + '\n')
    workload = ProviderWorkload('ollama', tmp_path, full=False, num_ctx=24_576)
    with (tmp_path / 'receiver.log').open('w+') as log:
        result = await provider_outage(tmp_path, recorder, workload, lambda: receiver(tmp_path, home_id, log))
    assert result['outage'] == 'receiver_unavailable'
    assert result['outage_bytes_read'] == 0
    assert [row['status'] for row in result['recovered']] == ['available']
