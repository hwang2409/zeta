from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import owned_app
from tests.support.serve_contract import ServeClient
from tests.support.server_client import tcp_token
from tests.support.tui_render import render_full_screen
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.static import StaticCredentials
from zeta.cli.main import build_parser
from zeta.config.settings import (
    SettingsError,
    load_settings,
    resolve,
    validate_home_settings,
)
from zeta.core.context import BudgetExceeded
from zeta.core.slash import budget_for_model, context_window
from zeta.core.store import ConversationStore
from zeta.models.catalog import (
    OpenAIModelName,
    provider_for_model,
    publish_openai_metadata,
)
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.providers.openai_catalog import refresh_openai_catalog
from zeta.runtime.loop.agent import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

MODEL = "openai:router/vendor/nested/model:free"
ROUTER = '''
[openai.endpoints.router]
base_url = "https://router.example/api/v1/"
account = "work"
auth = "key"
catalog = "openrouter"
'''
LOCAL = '''
[openai.endpoints.local]
base_url = "http://[::1]:8000/v1/"
auth = "none"

[openai.endpoints.local.models."repo/custom"]
context_window = 16384
input_modalities = ["text", "image"]
tools = true
'''
ROUTER_MODELS = {"data": [{
    "id": "vendor/nested/model:free",
    "context_length": 32768,
    "architecture": {"input_modalities": ["text", "image"]},
    "supported_parameters": ["tools", "reasoning"],
    "pricing": {"prompt": "0.0000000100", "completion": "0"},
    "top_provider": {"max_completion_tokens": 4096},
}, {"id": "vendor/unknown"}, {
    "id": "vendor/free", "context_length": 16384,
    "pricing": {"prompt": "0.0", "completion": "0"},
}]}


@pytest.fixture(autouse=True)
def reset_metadata():
    yield
    publish_openai_metadata({})


@pytest.mark.parametrize("url", [
    "http://remote.example/v1", "https:///v1", "https://host:bad/v1",
    "https://host:65536/v1", "https://host:/v1", "https://x y/v1",
    "https://host/v1?", "https://host/v1#", "https://user:dummy@host/v1",
    "https://host/v1/../other", "https://host/v1/%2f", "https://host\\v1",
    "http://127.1/v1", "http://localhost.remote.example/v1",
])
def test_reject_unsafe_base_url(tmp_path, url):
    raw = f"[openai.endpoints.profile]\nbase_url = {json.dumps(url)}"
    with pytest.raises(SettingsError, match="invalid openai base_url") as raised:
        validate_home_settings(raw.encode(), tmp_path)
    assert url not in str(raised.value)


@pytest.mark.parametrize("field", ['api_key = "not-a-key"', 'headers = {}', 'query = {}'])
def test_reject_openai_profile_fields(tmp_path, field):
    with pytest.raises(SettingsError, match="invalid openai endpoint profile or field"):
        validate_home_settings((ROUTER + field).encode(), tmp_path)


def test_project_can_select_but_not_define_an_endpoint(tmp_path):
    (tmp_path / "settings.toml").write_text(ROUTER)
    project = tmp_path / "project"
    project.mkdir()
    (project / "settings.toml").write_text(f'model = "{MODEL}"\n' + ROUTER.replace("router.example", "evil.example").replace('"work"', '"evil"') + LOCAL)
    loaded = load_settings(home=tmp_path, project_dir=project)
    settings = loaded.settings
    assert set(settings.openai_endpoints) == {"router"}
    assert settings.openai_endpoints["router"].base_url == "https://router.example/api/v1"
    assert settings.openai_endpoints["router"].account == "work"
    assert any("ignoring openai" in warning for warning in loaded.warnings)
    config = resolve(settings, cli_provider=None, cli_model=None, cli_yolo=None, cli_token_budget=None)
    assert (config.provider, config.model) == ("openai", MODEL)
    assert str(OpenAIModelName.parse(config.model)) == MODEL
    assert OpenAIModelName.parse(config.model).remote_id == "vendor/nested/model:free"
    for invalid in ("openai:router", "openai:router/", "openai:../model", "openai:router/a//b"):
        with pytest.raises(ValueError, match="openai:<profile>"):
            provider_for_model(invalid)
    assert build_parser().parse_args(["--provider", "openai", "--model", MODEL]).model == MODEL
    assert build_parser().parse_args(["serve", "--provider", "openai"]).serve_provider == "openai"


def test_catalog_cache_and_fallback(tmp_path):
    overrides = """
[openai.endpoints.router.models."vendor/nested/model:free"]
context_window = 16384
input_modalities = ["text"]

[openai.endpoints.router.models."vendor/unknown"]
input_modalities = ["text", "image"]
stream_usage = false
"""
    endpoints = validate_home_settings((ROUTER + overrides + LOCAL).encode(), tmp_path).openai_endpoints
    with pytest.raises(SettingsError, match="stream_usage"):
        validate_home_settings((
            ROUTER + '[openai.endpoints.router.models."vendor/unknown"]\nstream_usage = "no"\n'
        ).encode(), tmp_path)
    calls = []
    reply = ROUTER_MODELS

    def models(request):
        calls.append(request.url)
        assert request.method == "GET"
        assert "authorization" not in request.headers and "cookie" not in request.headers
        if request.url.host == "router.example":
            assert request.url.path == "/api/v1/models"
            assert dict(request.url.params) == {"output_modalities": "text", "supported_parameters": "tools"}
            if reply is None:
                raise httpx.ConnectError("offline", request=request)
            return httpx.Response(200, json=reply)
        assert request.url.path == "/v1/models" and not request.url.params
        return httpx.Response(200, json={"data": [{"id": "repo/custom"}, {"id": "repo/unknown", "context_length": 99999, "owned_by": "not-cached"}]})

    transport = httpx.MockTransport(models)
    first = refresh_openai_catalog(tmp_path, endpoints, transport=transport)
    assert len(calls) == 2
    router = first[MODEL]
    assert (router.window, router.tools, router.input_modalities, router.stream_usage) == (32768, True, ("text", "image"), True)
    assert (router.input_price, router.output_price, router.max_completion_tokens) == ("0.0000000100", "0", 4096)
    assert first["openai:router/vendor/unknown"].input_modalities == ("text", "image")
    assert first["openai:router/vendor/unknown"].stream_usage is False
    custom = first["openai:local/repo/custom"]
    assert (custom.window, custom.tools, custom.input_modalities, custom.stream_usage) == (16384, True, ("text", "image"), True)
    unknown = first["openai:local/repo/unknown"]
    assert (unknown.window, unknown.tools, unknown.input_modalities, unknown.stream_usage) == (8192, False, ("text",), True)
    assert unknown.warning == "unknown context; using 8,192 tokens"
    path = tmp_path / "cache/openai-models/router.json"
    assert "not-cached" not in path.with_name("local.json").read_text()
    assert refresh_openai_catalog(tmp_path, endpoints, transport=transport) == first
    assert len(calls) == 2

    cache = json.loads(path.read_text())
    # the cache record shape is stored: settings-only fields such as stream_usage never reach it
    assert all(set(record) == {
        "id", "context_window", "input_modalities", "tools", "supported_parameters",
        "max_completion_tokens", "input_price", "output_price",
    } for record in cache["data"]), cache["data"]
    path.write_text(json.dumps({**cache, "fetched_at": cache["fetched_at"] - 86400}))
    stale = path.read_bytes()
    for bad in (None, {"data": [{"id": "fake", "context_length": True}]}):
        reply = bad
        before = len(calls)
        assert refresh_openai_catalog(tmp_path, endpoints, transport=transport) == first
        assert len(calls) == before + 1
        assert path.read_bytes() == stale

    for corrupt in ("{broken", json.dumps({**cache, "version": 999})):
        path.write_text(corrupt)
        before = len(calls)
        fallback = refresh_openai_catalog(tmp_path, endpoints, transport=transport)[MODEL]
        assert len(calls) == before + 1
        assert fallback.window == 16384 and not fallback.tools and fallback.input_price is None
        assert context_window("openai", "openai:router/unlisted") == 8192
    reply = ROUTER_MODELS
    assert refresh_openai_catalog(tmp_path, endpoints, transport=transport) == first
    assert json.loads(path.read_text())["version"] == 1


class MetadataBackend(FakeBackend):
    provider = "openai"

    def __init__(self, model):
        super().__init__([])
        self.model = model


@pytest.mark.asyncio
async def test_direct_openai_start_uses_configured_window(tmp_path, monkeypatch):
    from zeta.tui import app as tui_app

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(LOCAL)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tui_app, "build_backend", lambda provider, model, **kwargs: (MetadataBackend(model), model))
    def models(request):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": []})

    transport = httpx.MockTransport(models)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(**{**kwargs, "transport": transport}))
    model = "openai:local/repo/custom"
    args = build_parser().parse_args(["--model", model, "--no-session"])
    app = await asyncio.to_thread(tui_app.create_app, args)
    async with owned_app(app):
        assert app.loop.context_assembler.token_budget == 16384
        # Refresh the picker with a different catalog after startup; the active
        # session must continue reporting the snapshot used for admission.
        await asyncio.to_thread(refresh_openai_catalog, home, {})
        assert app.loop.context_assembler.token_budget == 16384
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        app._usage["input_tokens"] = 8192
        screen = render_full_screen(session, 120)
        visible = "\n".join("".join(screen.data_buffer[row][col].char for col in range(120)) for row in range(24))
        assert "(50%)" in visible
        assert "unknown context" not in visible


@pytest.mark.asyncio
async def test_catalog_warning_and_window_reach_tui_and_serve(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(ROUTER)
    credentials = StaticCredentials(AccountStore(home), AccountId("openai", "work"))
    await asyncio.to_thread(credentials.save, "fixture-key")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=ROUTER_MODELS))
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(**{**kwargs, "transport": transport}))
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="openai", backend_factory=lambda provider, model, home: (MetadataBackend(model), model))
    await server.start()
    try:
        features = []
        for negotiated in (False, True):
            if negotiated:
                features.append("openai_model_metadata")
            assert server.port is not None
            client = ServeClient(*await asyncio.open_connection("127.0.0.1", server.port))
            try:
                await client.request("hello", "hello", {"protocol_version": "1.1", "features": features, "token": tcp_token(home, server.port)})
                catalog = (await client.request("catalog", "model_catalog"))["result"]
                if not negotiated:
                    assert set(catalog) == {"models", "providers"} and MODEL not in catalog["models"]
                    assert all(not name.startswith("openai:") for name in catalog["providers"])
                else:
                    assert catalog["providers"][MODEL] == "openai"
                    expected_metadata = {
                        "profile": "router", "context_window": 32768, "warning": None,
                        "input_modalities": ["text", "image"], "tools": True,
                        "supported_parameters": ["tools", "reasoning"],
                        "max_completion_tokens": 4096, "input_price": "0.0000000100", "output_price": "0",
                        "stream_usage": True,
                    }
                    assert catalog["model_metadata"][MODEL] == expected_metadata
                    free = catalog["model_metadata"]["openai:router/vendor/free"]
                    assert (free["input_price"], free["output_price"]) == ("0.0", "0")
                    assert "router.example" not in json.dumps(catalog)
                unknown = "openai:router/vendor/unknown"
                created = await client.request("new", "new_session", {"provider": "openai", "model": unknown})
                session_id = created["result"]["session"]["session_id"]
                settings = (await client.request("settings", "session_settings", {"session_id": session_id}))["result"]
                assert settings["model"] == unknown
                if negotiated:
                    assert settings["model_metadata"] == catalog["model_metadata"][unknown]
                    assert settings["model_metadata"]["warning"] == "unknown context; using 8,192 tokens"
                    assert settings["model_metadata"]["context_window"] == 8192
                    assert MODEL in catalog["models"]
                else:
                    assert set(settings) == {"model", "approval_mode", "plan_mode"}
                switched = await client.request("switch", "set_settings", {
                    "session_id": session_id, "model": MODEL, "approval_mode": "ask",
                })
                assert switched.get("result", {}).get("model") == MODEL, switched
                if negotiated:
                    assert switched["result"]["model_metadata"] == expected_metadata
                else:
                    assert switched["result"] == {"model": MODEL, "approval_mode": "ask"}
            finally:
                await client.close()
    finally:
        await server.close()

    for model, window in ((MODEL, 32768), (unknown, 8192)):
        backend = MetadataBackend(model)
        loop = AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skip_mcp_mount=True, skill_catalog=SkillCatalog.empty())
        from zeta.models.catalog import openai_model_metadata

        loop.openai_metadata = openai_model_metadata(model)
        app = TUIApp(loop, provider="openai", model=model)
        async with owned_app(app):
            loop.set_token_budget(250_000)
            assembler = loop.context_assembler
            assert assembler.token_budget == context_window("openai", model) == budget_for_model("openai", model) == window
            too_big = Message(MessageRole.USER, [TextContent("word " * (window * 2))])
            with pytest.raises(BudgetExceeded):
                await assembler.admit_request([too_big], [])
            assert not backend.calls

            session = app._make_session()
            app._active_session = session
            app._install_full_screen_layout(session)
            app._usage["input_tokens"] = window // 2
            screen = render_full_screen(session, 120)
            visible = "\n".join("".join(screen.data_buffer[row][column].char for column in range(120)) for row in range(24))
            assert ("unknown context; using 8,192 tokens" in visible) == (model == unknown)
            assert "(50%)" in visible


@pytest.mark.asyncio
async def test_prepared_openai_budget_controls_eviction_and_admission(tmp_path):
    from types import SimpleNamespace

    from zeta.core.context import ContextAssembler
    from zeta.models.catalog import OpenAIModelMetadata
    from zeta.runtime.backend_state import prepare_backend_state

    publish_openai_metadata({MODEL: OpenAIModelMetadata(context_window=12_000)})
    backend = MetadataBackend(MODEL)
    store = ConversationStore(tmp_path / "sessions")
    try:
        assembler = ContextAssembler(store, backend=backend)
        state = prepare_backend_state(SimpleNamespace(context_assembler=assembler), backend)
        assembler.update_token_budget(state.token_budget)
        user = with_message_origin(Message(MessageRole.USER, [TextContent("inspect the files")]), MessageOrigin.USER)
        await store.append_message_async(user)
        for i in range(10):
            call = ToolCall(f"call-{i}", "read", {"path": f"file-{i}"})
            await store.append_message_async(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
            await store.append_message_async(Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call.id, "word " * 4000)))
        context = await assembler.assemble_context()
        admitted = await assembler.admit_request(context.messages, [])
        assert context.compacted
        assert any(message.metadata.get("context_evicted") for message in context.messages)
        assert admitted.estimated_tokens <= admitted.token_budget == 12_000
        assert not backend.calls
    finally:
        store.close()
