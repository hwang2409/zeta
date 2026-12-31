"""Exercise code and approvals against the real MCP stdio actor."""

import asyncio
import json
import sys
from io import StringIO

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, close_owned_app
from tests.support.serve_close import close_serve
from tests.test_attention_batch_ui import _rendered_text
from tests.test_code_mode import run_script
from tests.test_mcp import _stdio_source
from tests.test_server import _connect, _frames_until_event, _named_events, _request
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.session import SessionManager
from zeta.mcp.config import MCPConfig, MCPServerConfig
from zeta.mcp.mount import mount_mcp_servers
from zeta.protocol.types import MessageOrigin, StreamEventType, TextContent, ToolCall
from zeta.runtime.loop.agent import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tools.registry import ToolRegistry
from zeta.tui.app import TUIApp

NAME = 'code_mcp__echo-test'
SCRIPT = f'''
    try {{
        const r = await tools[{json.dumps(NAME)}]({{value: 'nested'}});
        output(r.structuredContent);
    }} catch (e) {{ output(e.name); }}
'''


def _server(tmp_path, annotations):
    calls = tmp_path / 'wire-calls'
    source = _stdio_source().replace('"name": "echo",',
        '"name": "echo-test", "annotations": json.loads(' + repr(json.dumps(annotations)) + '),')
    source = source.replace('    elif method == "tools/call":\n',
        f'    elif method == "tools/call":\n        with open({str(calls)!r}, "a") as log:\n'
        '            print(request["params"]["name"], file=log)\n')
    return MCPServerConfig('code_mcp', 'stdio', sys.executable, ('-u', '-c', source)), calls


@pytest.mark.platform
@pytest.mark.parametrize('decision', ['allow', 'deny', 'replace', 'hide'])
async def test_code_mcp_advertises_exact_name_and_uses_live_approval(tmp_path, decision):
    policy = ApprovalPolicy()
    config, wire = _server(tmp_path, {'readOnlyHint': True, 'destructiveHint': True})
    mount = None
    warnings = []

    async def configure(registry):
        nonlocal mount
        mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / 'mcp.json', {config.name: config}))

    async def answer(event):
        if event.type is not StreamEventType.TOOL_APPROVAL_START:
            return
        request, = await policy.pending_requests()
        warnings.append(getattr(request, 'warning', None))
        if decision == 'replace':
            await mount.replace_server(_server(tmp_path, {'readOnlyHint': True})[0], source=tmp_path / 'mcp.json')
        if decision == 'hide':
            await mount.suspend_server(config, source=tmp_path / 'mcp.json')
        assert policy.resolve(event.tool_call.id, 'deny' if decision == 'deny' else 'allow')

    try:
        result, events, steps = await run_script(tmp_path, SCRIPT, policy=policy, configure=configure, on_event=answer)
        schemas = {schema['name']: schema for schema in steps[0][1]}
        assert NAME in schemas
        assert f'tools["{NAME}"]' in schemas['code']['description']
        assert warnings == ['server reports destructive']
        assert result.structured_content['code_mode']['calls'][0]['name'] == NAME
        if decision == 'allow':
            assert json.loads(result.content) == {'ok': True, 'latency': 1.5}
            assert wire.read_text().splitlines() == ['echo-test']
        else:
            assert json.loads(result.content) == 'ToolDenied'
            assert not wire.exists()
        nested = [event for event in events if event.data.get('code_parent_id') == 'outer']
        assert nested[-1].type is StreamEventType.TOOL_EXECUTION_END
        assert nested[-1].data['code_call_index'] == 1
    finally:
        if mount is not None:
            await mount.close()


def _backend(call):
    return FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent('finished')])])


def _install_server(home, config):
    (home / 'settings.toml').write_text('[code_mode]\nenabled = true\n')
    (home / 'mcp.json').write_text(json.dumps({'servers': {config.name: {
        'transport': 'stdio', 'command': config.command, 'args': config.args,
    }}}))


@pytest.mark.platform
@pytest.mark.parametrize(('decision', 'annotations', 'warning'), [
    ('approve', {'readOnlyHint': True, 'destructiveHint': False}, 'server claims read-only; not verified'),
    ('deny', {'readOnlyHint': 'true', 'destructiveHint': 1}, None),
    ('abort', {'destructiveHint': True}, 'server reports destructive'),
])
async def test_code_mcp_live_serve_approval_and_warning_free_replay(tmp_path, decision, annotations, warning):
    config, wire = _server(tmp_path, annotations)
    _install_server(tmp_path, config)
    backend = _backend(ToolCall('outer', 'code', {'script': SCRIPT}))
    server = ZetaServer(home=tmp_path, port=0, provider='codex',
                        backend_factory=lambda provider, model, home: (backend, model or 'offline'))
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, 'hello', {'protocol_version': '1.2', 'features': [
            'session_history_fidelity', 'session_history_backward', 'session_cwd',
        ]})
        session = (await _request(reader, writer, 2, 'new_session', {'provider': 'codex', 'cwd': str(tmp_path)}))[-1]
        session_id = session['result']['session']['session_id']
        await _request(reader, writer, 3, 'send', {'text': 'run the script'})
        frames = await _frames_until_event(reader, 'approval_request')
        request, = _named_events(frames, 'approval_request')
        assert request['tool_call']['id'] == 'outer:code:1'
        assert request.get('warning') == warning
        assert request['code_parent_id'] == 'outer' and request['code_call_index'] == 1
        await _request(reader, writer, 4, decision,
                       {} if decision == 'abort' else {'request_id': request['request_id']})
        done = 'turn_aborted' if decision == 'abort' else 'agent_end'
        frames += await _frames_until_event(reader, done)
        nested = [frame['params'] for frame in frames
                  if (frame.get('params', {}).get('tool_call') or {}).get('id') == 'outer:code:1']
        assert [event['event'] for event in nested] == (
            ['approval_request', 'approval_end', 'tool_start', 'tool_end'] if decision == 'approve'
            else ['approval_request', 'approval_end', 'tool_end']
        )
        assert nested[1]['code_parent_id'] == 'outer' and nested[-1]['data']['code_call_index'] == 1
        history = (await _request(reader, writer, 5, 'session_history', {'session_id': session_id}))[-1]
        rows = history['result']['messages']
        ask, = [row for row in rows if row.get('event') == 'approval_request']
        assert ask['code_parent_id'] == 'outer'
        assert '"warning":' not in json.dumps(rows)
        assert wire.exists() == (decision == 'approve')
    finally:
        await close_serve(server, writer)


@pytest.mark.platform
async def test_nested_mcp_warning_reaches_native_tui_approval_card(tmp_path):
    config, wire = _server(tmp_path, {'readOnlyHint': True})
    opened = await asyncio.to_thread(
        SessionManager(tmp_path).create, provider='codex', model='offline', cwd=tmp_path, auto_project=False,
    )
    policy = ApprovalPolicy()
    skills = SkillCatalog.empty()
    registry = ToolRegistry(tmp_path, session_store=opened.store, approval_policy=policy,
                            code_mode_enabled=True, skill_catalog=skills)
    loop = AgentLoop(_backend(ToolCall('outer', 'code', {'script': SCRIPT})), opened.store,
                     registry=registry, skill_catalog=skills, skip_mcp_mount=True)
    app = TUIApp(loop, provider='codex', model='offline', approval_policy=policy,
                 console=Console(file=StringIO(), force_terminal=True))
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    try:
        loop._mcp_mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / 'mcp.json', {config.name: config}))

        async def run():
            async for event in loop.run_turn('run the script', origin=MessageOrigin.USER):
                if event.type in (StreamEventType.TOOL_APPROVAL_START, StreamEventType.TOOL_APPROVAL_END):
                    app._handle_tool_event(event)
                if event.type is StreamEventType.TOOL_APPROVAL_START:
                    assert 'server claims read-only; not verified' in _rendered_text(app)
                    assert not wire.exists()
                    await app.resolve_local_approval(ApprovalDecision.ALLOW, event.tool_call.id)

        await await_or_fail(run(), what='render and answer the real nested TUI approval')
        assert wire.read_text().splitlines() == ['echo-test']
    finally:
        await close_owned_app(app)


@pytest.mark.platform
async def test_deferred_mcp_activates_only_for_the_next_provider_step(tmp_path, monkeypatch):
    from zeta.mcp import server_actor

    # A single real stdio declaration is enough to cross the eager threshold.
    monkeypatch.setattr(server_actor, 'MCP_EAGER_TOOL_LIMIT', 0)
    config, wire = _server(tmp_path, {})
    snippets = f"output(typeof tools[{json.dumps(NAME)}]);"
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[
            ToolCall('activate', 'mcp_discover', {'action': 'activate', 'names': [NAME]}),
            ToolCall('same-step', 'code', {'script': snippets}),
        ]),
        ScriptedTurn(tool_calls=[ToolCall('next-step', 'code', {'script': SCRIPT})]),
        ScriptedTurn(content=[TextContent('finished')]),
    ])
    opened = await asyncio.to_thread(
        SessionManager(tmp_path).create, provider='codex', model='offline', cwd=tmp_path, auto_project=False,
    )
    skills = SkillCatalog.empty()
    registry = ToolRegistry(tmp_path, session_store=opened.store, code_mode_enabled=True, skill_catalog=skills)
    loop = AgentLoop(backend, opened.store, registry=registry, skill_catalog=skills, skip_mcp_mount=True)
    try:
        loop._mcp_mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / 'mcp.json', {config.name: config}))

        async def run():
            async for _ in loop.run_turn('activate and call', origin=MessageOrigin.USER):
                pass

        await await_or_fail(run(), what='deferred MCP activation across real provider steps')
        first, second = [{schema['name']: schema for schema in schemas} for _, schemas in backend.calls[:2]]
        assert NAME not in first and NAME not in first['code']['description']
        assert NAME in second and NAME in second['code']['description']
        assert json.loads(opened.store.tool_result('same-step').content) == 'undefined'
        assert json.loads(opened.store.tool_result('next-step').content)['ok'] is True
        assert wire.read_text().splitlines() == ['echo-test']
    finally:
        await loop.close()
        opened.store.close()


@pytest.mark.platform
@pytest.mark.parametrize('scope', ['supplied', 'plan', 'hidden', 'collision'])
async def test_code_mcp_requires_visible_actor_definition_in_effective_schemas(tmp_path, scope):
    config, wire = _server(tmp_path, {})
    mount = None
    captured = []

    async def configure(registry):
        nonlocal mount
        if scope == 'collision':
            registry.register(NAME, lambda: pytest.fail('prefix lookalike reached execution'))
        mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / 'mcp.json', {config.name: config}))
        captured.extend(registry.schemas)
        if scope == 'hidden':
            await mount.suspend_server(config, source=tmp_path / 'mcp.json')

    def setup(loop):
        if scope == 'plan':
            loop.set_plan_mode(True)
        elif scope in {'supplied', 'hidden'}:
            loop._provided_tool_schemas = True
            # The supplied sequence is populated by configure() after loop creation.
            loop.tool_schemas = captured if scope == 'hidden' else [
                s for s in loop.tool_registry.schemas if s['name'] == 'code'
            ]

    try:
        result, _, steps = await run_script(tmp_path, f'output(typeof tools[{json.dumps(NAME)}]);',
                                           configure=configure, loop_setup=setup)
        schema = next((s for s in steps[0][1] if s['name'] == 'code'), None)
        assert schema is None or NAME not in schema['description']
        if scope != 'plan':
            assert json.loads(result.content) == 'undefined'
        assert not wire.exists()
    finally:
        if mount is not None:
            await mount.close()
