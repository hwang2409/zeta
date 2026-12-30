"""Exercise code and approvals against the real MCP stdio actor."""

import json
import sys

import pytest

from tests.test_code_mode import run_script
from tests.test_mcp import _stdio_source
from zeta.core.approval import ApprovalPolicy
from zeta.mcp.config import MCPConfig, MCPServerConfig
from zeta.mcp.mount import mount_mcp_servers
from zeta.protocol.types import StreamEventType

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
        mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / 'mcp.toml', {config.name: config}))

    async def answer(event):
        if event.type is not StreamEventType.TOOL_APPROVAL_START:
            return
        request, = await policy.pending_requests()
        warnings.append(getattr(request, 'warning', None))
        if decision in {'replace', 'hide'}:
            actor = mount._actors[config.name]
            if decision == 'replace':
                await mount.replace_server(_server(tmp_path, {'readOnlyHint': True})[0], source=tmp_path / 'mcp.toml')
            else:
                mount.registry.hide_mcp_owner(actor)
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
            assert not wire.exists()
        nested = [event for event in events if event.data.get('code_parent_id') == 'outer']
        assert nested[-1].type is StreamEventType.TOOL_EXECUTION_END
        assert nested[-1].data['code_call_index'] == 1
    finally:
        if mount is not None:
            await mount.close()
