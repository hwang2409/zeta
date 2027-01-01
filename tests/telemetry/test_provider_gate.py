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
        if case == 'ollama_reset':
            first, successor = attempts
            page = iter_operations(env.home, offers[0].owner)
            selected, waited = [(row, r['scalar']) for row in page for r in row['records']
                                if r['scalar'].get('retry_stage')]
            assert selected[1]['retry_stage'] == 'selected' and waited[1]['retry_stage'] == 'wait'
            assert first['operation_sequence'] < selected[0]['operation_sequence'] < waited[0]['operation_sequence'] < successor['operation_sequence']
            for row, _ in (selected, waited):
                assert [r['scalar'] for r in row['records'] if r['record_kind'] == 'link'] == [
                    {'kind': 'call', 'identity': offers[0].facts.group_id},
                ]
            assert [r['scalar']['identity'] for r in successor['records'] if r['subtype'] == 'predecessor'] == [offers[0].attempt]
            assert [r['scalar']['identity'] for r in successor['records'] if r['subtype'] == 'attempt'] == [offers[1].attempt]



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

        body = sent[0].identity_body()
        assert list(values(json.loads(body))) == [size] * count
        if case.startswith('anthropic'):  # large Anthropic bodies go to the wire gzip-compressed
            assert sent[0].encoding == 'gzip'
            assert sent[0].body[:2] == b'\x1f\x8b' and sent[0].wire_size == len(sent[0].body) < sent[0].size
            assert len(body) == sent[0].size
        else:
            assert sent[0].encoding is None and sent[0].body == body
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


@pytest.mark.parametrize('terminal', ['upstream_status', 'header_rejected', 'client_disconnected'])
async def test_raw_transport_terminal_at_reader(terminal, tmp_path):
    import httpx

    from tests.support.provider_peers import FakeStreamWriter, codex_sse_response
    from zeta.subscription_proxy.codex_wire import CodexWire

    with _capture_env(tmp_path) as env:
        workload = ProviderWorkload('raw', env.home, full=False, num_ctx=24_576)
        sent = []

        async def upstream(request):
            sent.append(request.content)
            if terminal == 'upstream_status':
                return httpx.Response(400, headers={'content-length': '0'}, content=b'')
            if terminal == 'header_rejected':
                return httpx.Response(200, headers={'content-type': 'text/plain'}, content=b'bad header')
            return codex_sse_response()

        class Client(FakeStreamWriter):
            async def drain(self):
                if terminal == 'client_disconnected':
                    raise ConnectionError('client closed')

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False) as client:
            wire = CodexWire(workload.credentials, _client=client, capture_home=env.home, capture_socket_path=env.socket_path)
            async with observed_offers() as offers:
                writer = Client()
                await wire.exchange(workload.raw, writer, lambda: False)
            assert writer.chunks[0].startswith(b'HTTP/1.1 200 ') is (terminal == 'client_disconnected')
        assert sent == [workload.raw]
        await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
        offer, = offers
        row, = iter_operations(env.home, offer.owner)
        assert row['operation_kind'] == 'provider_attempt'
        detail, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'terminal']
        assert detail['terminal_code'] == terminal
        assert any(r['scalar'] == {'kind': 'attempt', 'identity': offer.attempt} for r in row['records'])


@pytest.mark.parametrize('terminal', ['timeout', 'failed'])
async def test_websearch_terminal_at_reader(terminal, tmp_path):
    import httpx

    from tests.support.provider_gate import _WebClient
    from zeta.core.abort import AbortSignal
    from zeta.providers.codex import CodexBackendError
    from zeta.telemetry.final_body import logical_call_scope
    from zeta.tools.websearch import codex

    with _capture_env(tmp_path) as env:
        workload = ProviderWorkload('websearch', env.home, full=False, num_ctx=24_576)
        sent = []

        async def upstream(request):
            sent.append(json.loads(request.content)['model'])
            if terminal == 'timeout':
                raise httpx.ReadTimeout('header deadline', request=request)
            return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=b'')

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False) as client,
            observed_offers() as offers,
        ):
            with logical_call_scope(recorder=env.session_recorder, logical_owner_class='session', socket_path=env.socket_path):
                with pytest.raises(CodexBackendError):
                    await codex.search(workload.query, AbortSignal(), home=env.home,
                                       account=workload.credentials.account, web_clients=_WebClient(client))
        assert sent == [CODEX_SEARCH_MODEL]
        await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
        offer, = offers
        row, = iter_operations(env.home, offer.owner)
        detail, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'terminal']
        assert row['terminal_kind'] == 'failed' and detail['terminal_code'] == terminal


@pytest.mark.parametrize('terminal', ['generator_closed', 'cancelled'])
async def test_interrupted_provider_transport_at_reader(terminal, tmp_path):
    import httpx

    from zeta.providers.ollama import OllamaBackend
    from zeta.telemetry.final_body import logical_call_scope

    class PartialStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"message":{"role":"assistant","content":"partial"},"done":false}\n'
            blocked.set()
            await await_or_fail(release.wait(), what='stream peer release')

    blocked = asyncio.Event()
    release = asyncio.Event()

    async def upstream(request):
        return httpx.Response(200, stream=PartialStream())

    with _capture_env(tmp_path) as env:
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False) as client:
            backend = OllamaBackend(model='qwen3:8b', base_url='http://127.0.0.1:11434', client=client)
            async with observed_offers() as offers:
                with logical_call_scope(recorder=env.session_recorder, logical_owner_class='session', socket_path=env.socket_path):
                    attempt = backend.create_attempt([], [])
                    try:
                        async for signal in attempt:
                            if signal.event is not None:
                                break
                        else:
                            pytest.fail('provider emitted no assistant delta')
                        if terminal == 'cancelled':
                            async def consume_remaining():
                                async for _ in attempt:
                                    pass

                            read = asyncio.create_task(consume_remaining())
                            try:
                                await await_or_fail(blocked.wait(), what='provider blocked after partial output')
                            finally:
                                read.cancel()
                                try:
                                    with pytest.raises(asyncio.CancelledError):
                                        await asyncio.wait_for(read, hang_guard())
                                finally:
                                    release.set()
                    finally:
                        await attempt.aclose()
        await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
        offer, = offers
        row, = iter_operations(env.home, offer.owner)
        detail, = [record['scalar'] for record in row['records'] if record['record_kind'] == 'terminal']
        assert detail['terminal_code'] == terminal
