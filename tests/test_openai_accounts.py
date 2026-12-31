"""Static account and OpenRouter authorization through login and request interfaces."""

import asyncio
import base64
import errno
import getpass
import hashlib
import json
import secrets
import stat
import threading
import warnings
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.support.completion import completion_control
from tests.support.owned import await_or_fail, hang_guard
from zeta.accounts import AccountError, AccountId, AccountStore
from zeta.accounts.home import AccountHomes
from zeta.accounts.login import login_named_account
from zeta.accounts.static import StaticCredentials
from zeta.cli.main import main
from zeta.core.login_flow import LoginError, run_login
from zeta.core.process_env import subprocess_env
from zeta.providers.factory import build_backend
from zeta.providers.openai_errors import OpenAICompatError
from zeta.storage_format import advance

ACCOUNT = AccountId("openai", "test")
MODEL = "openai:fixture/model"


def profile(home, url="https://openrouter.ai/api/v1", catalog="openrouter"):
    (home / "settings.toml").write_text(
        f'[openai.endpoints.fixture]\nbase_url = "{url}"\ncatalog = "{catalog}"\naccount = "test"\n'
    )


def test_static_storage_and_logout(tmp_path):
    store = AccountStore(tmp_path)
    credentials = StaticCredentials(store, ACCOUNT)
    first, second = secrets.token_hex(32), secrets.token_hex(32)
    credentials.save(first)
    path = store.credential_path(ACCOUNT)
    assert path.relative_to(tmp_path).as_posix() == "accounts/openai/test/api-key.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert all(stat.S_IMODE(parent.stat().st_mode) == 0o700 for parent in list(path.parents)[:4])
    assert asyncio.run(credentials.access_token()) == first, "wrong initial credential"
    with path.open("rb") as old_file:
        credentials.save(second)
        assert json.load(old_file)["key"] == first, "write replaced an open inode in place"
    assert credentials.read() == second, "replacement was not published"
    other = AccountId("openai", "other")
    StaticCredentials(store, other).save(first)
    store.logout(other, sessions_root=tmp_path / "sessions")
    assert store.default("openai") == ACCOUNT
    store.logout(ACCOUNT, sessions_root=tmp_path / "sessions")
    assert credentials.read() is None and not path.exists() and not store.list()
    assert not store.migrate()


@pytest.mark.parametrize("provider,label", [("../openai", "ok"), ("openai", "../bad"), ("openai", "bad\n"), (None, "ok")])
def test_invalid_account_id_is_not_a_path(provider, label):
    with pytest.raises(ValueError, match="invalid account id"):
        AccountId(provider, label)


def test_static_key_refuses_unsafe_storage_and_old_format(tmp_path):
    old = tmp_path / "old"
    advance(old, expected_epoch=0, target_epoch=24)
    with pytest.raises(AccountError, match="stored format 25"):
        StaticCredentials(AccountStore(old), ACCOUNT).save(secrets.token_hex(32))
    assert not (old / "accounts").exists()

    store = AccountStore(tmp_path / "new")
    credentials = StaticCredentials(store, ACCOUNT)
    key = secrets.token_hex(32)
    credentials.save(key)
    path = store.credential_path(ACCOUNT)
    path.chmod(0o644)
    with pytest.raises(AccountError, match="private"):
        credentials.read()
    path.chmod(0o600)
    moved = path.with_name("moved")
    path.rename(moved)
    path.symlink_to(moved)
    with pytest.raises(AccountError):
        credentials.read()
    with pytest.raises(OSError):
        credentials.save(secrets.token_hex(32))
    path.unlink()
    moved.rename(path)
    directory = path.parent
    directory.rename(directory.with_name("moved"))
    directory.symlink_to(directory.with_name("moved"), target_is_directory=True)
    with pytest.raises((OSError, AccountError)):
        credentials.save(secrets.token_hex(32))
    assert directory.is_symlink()


def test_named_paste_secret_stays_hidden_and_provider_lock_is_shared(tmp_path, monkeypatch, capsys, caplog):
    key = secrets.token_hex(32)
    waiting, release = threading.Event(), threading.Event()
    exits = []

    def prompt(text):
        assert text == "API key (hidden): "
        waiting.set()
        assert release.wait(hang_guard(10)), "timed out waiting for competing login"
        return key

    def paste():
        exits.append(main(["login", "openai", "--account", "test", "--paste"]))

    profile(tmp_path)
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    monkeypatch.delenv("ZETA_ACCOUNT_HOME", raising=False)
    monkeypatch.setattr(getpass, "getpass", prompt)
    worker = threading.Thread(target=paste)
    worker.start()
    try:
        assert waiting.wait(hang_guard(10)), "paste prompt did not start"
        with pytest.raises(AccountError, match="already in progress"):
            login_named_account(tmp_path / ".", "openai", "test", profile="fixture")
    finally:
        release.set()
        worker.join(hang_guard(10))
    assert not worker.is_alive() and exits == [0]
    with pytest.raises(AccountError, match="--replace"):
        login_named_account(tmp_path, "openai", "test", paste=True)

    def echo_fallback(_prompt):
        warnings.warn("would echo", getpass.GetPassWarning, stacklevel=1)
        pytest.fail("an echoing read was attempted")

    monkeypatch.setattr(getpass, "getpass", echo_fallback)
    with pytest.raises(AccountError, match="echo control"):
        login_named_account(tmp_path, "openai", "test", paste=True, replace_existing=True)
    assert StaticCredentials(AccountStore(tmp_path), ACCOUNT).read() == key, "key was not saved"
    capture = capsys.readouterr()
    assert capture.out.strip() == "logged in as openai:test"
    if key in capture.out + capture.err + caplog.text + repr(subprocess_env()):
        pytest.fail("the import exposed the API key", pytrace=False)


def test_paste_cannot_publish_into_replaced_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    displaced = tmp_path / "displaced"

    def replace_home(_prompt):
        home.rename(displaced)
        home.mkdir(mode=0o700)
        return secrets.token_hex(32)

    monkeypatch.setattr(getpass, "getpass", replace_home)
    with pytest.raises(AccountError, match="account home directory was replaced"):
        login_named_account(home, "openai", "test", paste=True)
    assert not (home / "accounts").exists()
    assert not (displaced / "accounts").exists()


@pytest.mark.parametrize("result", ["success", "state", "denied", "timeout", "cancel", "http", "transport", "schema", "publish_cancel"])
def test_named_openrouter_callback_and_exchange(tmp_path, monkeypatch, result, caplog):
    profile(tmp_path)
    key = secrets.token_hex(32)
    posts = []
    client_type = httpx.AsyncClient

    def handler(request):
        posts.append(json.loads(request.content))
        assert request.url == "https://openrouter.ai/api/v1/auth/keys"
        if result == "transport":
            raise httpx.ReadError(key)
        if result == "http":
            return httpx.Response(401, text=key)
        if result == "schema":
            return httpx.Response(200, json={"error": key})
        return httpx.Response(200, json={"key": key})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=httpx.MockTransport(handler), **kw))

    async def login(provider, pkce):
        loop = asyncio.get_running_loop()
        published = asyncio.Event()
        release = threading.Event()
        if result == "publish_cancel":
            save = provider.credential_store.save

            def interrupted_await(*args, **kwargs):
                save(*args, **kwargs)
                loop.call_soon_threadsafe(published.set)
                assert release.wait(hang_guard(10)), "publication test did not release worker"

            monkeypatch.setattr(provider.credential_store, "save", interrupted_await)
        ready = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(run_login(
            provider, pkce, timeout_seconds=0 if result == "timeout" else 10,
            on_authorization_url=ready.set_result,
        ))
        try:
            url = urlsplit(await await_or_fail(ready, what="OpenRouter authorize URL"))
            assert url.netloc == "openrouter.ai" and url.path == "/auth"
            query = parse_qs(url.query)
            assert query["code_challenge_method"] == ["S256"]
            callback = urlsplit(query["callback_url"][0])
            if result == "cancel":
                task.cancel()
            elif result != "timeout":
                target = callback.path + "?" + ("state=wrong" if result == "state" else callback.query)
                target += "&error=access_denied" if result == "denied" else "&code=fake"
                reader, writer = await asyncio.open_connection("127.0.0.1", callback.port)
                try:
                    writer.write(f"GET {target} HTTP/1.1\r\n\r\n".encode())
                    # test-contract: transport browser loopback HTTP callback, not serve JSON-RPC.
                    status = await await_or_fail(reader.readline(), what="callback status")
                    expected_status = b"400" if result in {"state", "denied"} else b"200"
                    assert status.split()[1] == expected_status
                finally:
                    writer.close()
                    await writer.wait_closed()
            if result == "state":
                await asyncio.sleep(0)
                assert not task.done(), "wrong-state callback should not complete login"
                task.cancel()
            if result == "publish_cancel":
                await await_or_fail(published.wait(), what="durable key publication")
                task.cancel()
                release.set()
            await await_or_fail(task, what="OpenRouter login result")
            if posts:
                verifier = posts[0]["code_verifier"]
                expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
                assert query["code_challenge"] == [expected]
                assert posts[0]["code_challenge_method"] == "S256" and posts[0]["code"] == "fake"
        finally:
            release.set()
            task.cancel()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="OpenRouter callback cleanup")

    if result in {"success", "publish_cancel"}:
        login_named_account(tmp_path, "openai", "test", profile="fixture", login=login)
        assert StaticCredentials(AccountStore(tmp_path), ACCOUNT).read() == key, "exchange key was not saved"
    else:
        error_type = asyncio.CancelledError if result in {"cancel", "state"} else LoginError
        with pytest.raises(error_type) as error:
            login_named_account(tmp_path, "openai", "test", profile="fixture", login=login)
        if key in str(error.value) + caplog.text:
            pytest.fail("the OAuth error exposed provider data", pytrace=False)
        assert not AccountStore(tmp_path).list()
        assert len(posts) == (1 if result in {"http", "schema", "transport"} else 0)


def test_openrouter_auth_does_not_follow_catalog_to_another_host(tmp_path):
    profile(tmp_path, url="https://fixture.invalid/v1")
    with pytest.raises(AccountError, match="official OpenRouter"):
        login_named_account(tmp_path, "openai", "test", profile="fixture")


def test_startup_recovers_a_durable_but_unregistered_key(tmp_path, monkeypatch):
    store = AccountStore(tmp_path)
    credentials = StaticCredentials(store, ACCOUNT)
    key = secrets.token_hex(32)
    with monkeypatch.context() as patch:
        def interrupted_registration(*args):
            raise OSError(errno.ENOSPC, "registry was not committed")

        # test-contract: durability fail the registry commit after the key and marker are durable.
        patch.setattr(store, "_write_registry", interrupted_registration)
        with pytest.raises(OSError, match="not committed"):
            credentials.save(key)
    assert credentials.read() is None
    restarted = AccountStore(tmp_path)
    assert not restarted.migrate()
    assert restarted.default("openai") == ACCOUNT
    assert StaticCredentials(restarted, ACCOUNT).read() == key, "startup lost the durable key"


@pytest.mark.asyncio
async def test_factory_uses_live_adapter_and_401_is_terminal_until_reimport(tmp_path, monkeypatch, caplog):
    key, replacement = secrets.token_hex(32), secrets.token_hex(32)
    profile(tmp_path, "https://fixture.invalid/v1", "generic")
    roots = AccountHomes()
    home = await asyncio.to_thread(roots.open, tmp_path)
    credential = StaticCredentials(home.store, ACCOUNT)
    await asyncio.to_thread(credential.save, key)
    calls = []
    real_client = httpx.AsyncClient

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        calls.append(request.headers.get("Authorization"))
        if len(calls) == 1:
            return httpx.Response(401, text=f"{key} upstream-private")
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"index":0,"delta":{"content":"answer"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(respond)}))
    service, _ = await asyncio.to_thread(build_backend, "openai", MODEL, home=tmp_path, account_runtime=home)

    async def completion():
        run = service.complete([], [], control=completion_control())
        try:
            return [event async for event in run]
        finally:
            await run.aclose()

    try:
        assert not calls
        for _ in range(2):
            with pytest.raises(OpenAICompatError) as error:
                await completion()
            assert error.value.code == "auth_error" and not error.value.retryable
            if key in str(error.value) or "upstream-private" in str(error.value):
                pytest.fail("401 exposed the API key or provider body", pytrace=False)
        assert len(calls) == 1 and calls[0] == f"Bearer {key}", "wrong initial request credentials"
        _, displays, _ = await asyncio.to_thread(home.store.catalog_snapshot)
        assert not displays[0].available
        await asyncio.to_thread(credential.save, replacement)
        assert await completion()
        assert len(calls) == 2 and calls[1] == f"Bearer {replacement}", "request did not use recovered credentials"
        _, displays, _ = await asyncio.to_thread(home.store.catalog_snapshot)
        assert displays[0].available
        if key in caplog.text or replacement in caplog.text:
            pytest.fail("an API key was logged", pytrace=False)
    finally:
        await service.aclose()
        await roots.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["terminal", "serve"])
async def test_rejected_key_is_absent_from_real_error_surfaces(tmp_path, monkeypatch, surface):
    from io import StringIO

    from rich.console import Console

    from tests.support.serve_contract import ServeClient
    from tests.support.server_client import tcp_token
    from zeta.core.store import ConversationStore
    from zeta.runtime.loop import AgentLoop
    from zeta.server import ZetaServer
    from zeta.skills import SkillCatalog
    from zeta.tui.app import TUIApp

    key = secrets.token_hex(32)
    await asyncio.to_thread(StaticCredentials(AccountStore(tmp_path), ACCOUNT).save, key)
    profile(tmp_path, "https://fixture.invalid/v1", "generic")

    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "model"}]})
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(401, text=f"{key} upstream-private")

    transport = httpx.MockTransport(respond)
    real_async, real_sync = httpx.AsyncClient, httpx.Client
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_sync(**{**kw, "transport": transport}))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    if surface == "terminal":
        backend, _ = await asyncio.to_thread(build_backend, "openai", MODEL, home=tmp_path)
        output = StringIO()
        app = TUIApp(
            AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
            provider="openai", model=MODEL, console=Console(file=output, force_terminal=False),
        )
        try:
            await app._consume_turn("trigger rejection")
            rendered = output.getvalue()
        finally:
            await app.close()
        assert "auth_error" in rendered
    else:
        server = ZetaServer(home=tmp_path, cwd=tmp_path, port=0, provider="openai")
        await server.start()
        try:
            client = ServeClient(*await asyncio.open_connection("127.0.0.1", server.port))
            try:
                await client.request("hello", "hello", {
                    "protocol_version": "1.2", "features": ["session_history_fidelity"],
                    "token": tcp_token(tmp_path, server.port),
                })
                created = await client.request("new", "new_session", {"model": MODEL, "provider": "openai"})
                assert "result" in created
                session = created["result"]["session"]["session_id"]
                sent = await client.request("send", "send", {"text": "trigger rejection"})
                assert "result" in sent
                error = await client.event("error")
                assert error["error"]["code"] == "auth_error"
                await client.event("agent_end")
                history = await client.request("history", "session_history", {"session_id": session})
                rendered = json.dumps((created, sent, error, history))
            finally:
                await client.close()
        finally:
            await server.close()
    if key in rendered or "upstream-private" in rendered:
        pytest.fail("the error surface exposed the API key or provider body", pytrace=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["terminal", "serve"])
async def test_live_openai_switch_replaces_backend_credentials(tmp_path, monkeypatch, surface):
    from io import StringIO

    from rich.console import Console

    from tests.support.serve_contract import ServeClient
    from tests.support.server_client import tcp_token
    from zeta.accounts.session import SessionAccountContext
    from zeta.core.session import SessionManager
    from zeta.runtime.loop import AgentLoop
    from zeta.server import ZetaServer
    from zeta.skills import SkillCatalog
    from zeta.tui.app import TUIApp

    second = AccountId("openai", "second")
    store = AccountStore(tmp_path)
    keys = [secrets.token_hex(32), secrets.token_hex(32)]
    for account, key in zip((ACCOUNT, second), keys, strict=True):
        await asyncio.to_thread(StaticCredentials(store, account).save, key)
    await asyncio.to_thread(store.set_default, second)
    profile(tmp_path, "https://fixture.invalid/v1", "generic")
    received = []

    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "model"}]})
        assert request.url.path == "/v1/chat/completions"
        received.append(next((i for i, key in enumerate(keys)
                              if request.headers.get("Authorization") == f"Bearer {key}"), -1))
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"index":0,"delta":{"content":"answer"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    transport = httpx.MockTransport(respond)
    real_async, real_sync = httpx.AsyncClient, httpx.Client
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_sync(**{**kw, "transport": transport}))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    manager = SessionManager(tmp_path)
    def load_backend(metadata):
        context = SessionAccountContext.load(tmp_path, manager, metadata)
        backend, _ = build_backend("openai", MODEL, **context.backend_kwargs("openai"))
        return backend, context

    if surface == "terminal":
        opened = await asyncio.to_thread(manager.create, provider="openai", model=MODEL, cwd=tmp_path)
        with opened.store:
            backend, context = await asyncio.to_thread(load_backend, opened.metadata)
            loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty())
            loop.account_context = context
            output = StringIO()
            app = TUIApp(loop, provider="openai", model=MODEL, console=Console(file=output, force_terminal=False))
            try:
                await app._consume_turn("first turn")
                app._show_accounts_picker(await context.list_snapshot())
                app._accounts_picker.index = app._accounts_picker.accounts.index(second)
                await await_or_fail(app.accounts_picker_select(), what="switch OpenAI account")
                assert f"account: {second}" in output.getvalue(), "terminal did not switch the live OpenAI account"
                await app._consume_turn("second turn")
            finally:
                await app.close()
        sid = opened.metadata.session_id
    else:
        server = ZetaServer(home=tmp_path, cwd=tmp_path, port=0, provider="openai")
        await server.start()
        try:
            client = ServeClient(*await asyncio.open_connection("127.0.0.1", server.port))
            try:
                await client.request("hello", "hello", {"protocol_version": "1.2", "token": tcp_token(tmp_path, server.port)})
                created = await client.request("new", "new_session", {"model": MODEL, "provider": "openai"})
                sid = created["result"]["session"]["session_id"]
                assert "result" in await client.request("one", "send", {"text": "first turn"})
                await client.event("agent_end")
                switched = await client.request("switch", "account_switch", {"session_id": sid, "account": str(second)})
                assert "result" in switched, "serve did not switch the live OpenAI account"
                assert "result" in await client.request("two", "send", {"text": "second turn"})
                await client.event("agent_end")
            finally:
                await client.close()
        finally:
            await server.close()
    assert received == [0, 1], "replacement backend did not send the selected credential"
    resumed = await asyncio.to_thread(manager.open, sid)
    with resumed.store:
        backend, _ = await asyncio.to_thread(load_backend, resumed.metadata)
        try:
            run = backend.complete([], [], control=completion_control())
            try:
                assert [event async for event in run]
            finally:
                await run.aclose()
        finally:
            await backend.aclose()
    assert received == [0, 1, 1], "resume used the profile account instead of the stored selection"


@pytest.mark.parametrize("owner", ["root", "child"])
def test_logout_refuses_live_openai_session_pin(tmp_path, owner):
    from zeta.accounts.session import SessionAccountContext
    from zeta.core.session import SessionManager
    from zeta.core.store import ConversationStore

    profile(tmp_path, "https://fixture.invalid/v1", "generic")
    # No explicit account: the global default must still become a durable pin.
    settings = tmp_path / "settings.toml"
    settings.write_text(settings.read_text().replace('account = "test"\n', ""))
    store = AccountStore(tmp_path)
    StaticCredentials(store, ACCOUNT).save(secrets.token_hex(32))
    store.set_default(ACCOUNT)
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="openai", model=MODEL, cwd=tmp_path)
    with opened.store:
        context = SessionAccountContext.load(tmp_path, manager, opened.metadata)
        # Backend composition resolves, and so pins, the session's account.
        context.backend_kwargs("openai", MODEL)
        if owner == "root":
            with pytest.raises(AccountError, match="pinned by a live session"):
                store.logout(ACCOUNT, sessions_root=manager.sessions_dir)
            return
        pins = context.child_snapshot("openai").snapshot()
        child = ConversationStore(opened.store.session_dir / "agents", session_id="1")
    with child:
        child.activate_runtime_lease()
        child.start_agent_lifecycle(
            handle=f"{opened.metadata.session_id}:1", started_at="2026-01-01T00:00:00Z",
            depth=1, agent_type="worker", description="child inherits parent's account",
            selected_accounts={provider: str(account) for provider, account in pins.items()},
            model=MODEL,
        )
        with pytest.raises(AccountError, match="pinned by a live session"):
            store.logout(ACCOUNT, sessions_root=manager.sessions_dir)


@pytest.mark.asyncio
async def test_openai_child_and_model_switch_require_target_profile_account(tmp_path, monkeypatch):
    from zeta.accounts.session import SessionAccountContext
    from zeta.agent.child_context import resolve_child_backend
    from zeta.core.session import SessionManager
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog

    second = AccountId("openai", "second")
    store = AccountStore(tmp_path)
    discarded_default = AccountId("openai", "discarded")
    await asyncio.to_thread(StaticCredentials(store, discarded_default).save, secrets.token_hex(32))
    keys = {"fixture.invalid": secrets.token_hex(32), "other.invalid": secrets.token_hex(32)}
    await asyncio.to_thread(StaticCredentials(store, ACCOUNT).save, keys["fixture.invalid"])
    await asyncio.to_thread(StaticCredentials(store, second).save, keys["other.invalid"])
    await asyncio.to_thread(store.logout, discarded_default, sessions_root=tmp_path / "sessions")
    profile(tmp_path, "https://fixture.invalid/v1", "generic")
    with (tmp_path / "settings.toml").open("a") as config:
        config.write('[openai.endpoints.other]\nbase_url = "https://other.invalid/v1"\naccount = "second"\n'
                     '[openai.endpoints.unbound]\nbase_url = "https://unbound.invalid/v1"\n')
    other = "openai:other/model"
    unbound = "openai:unbound/model"
    requests = []

    def respond(request):
        host = request.url.host
        requests.append((host, host in keys and request.headers.get("Authorization") == f"Bearer {keys[host]}"))
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"index":0,"delta":{"content":"answer"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    real_async = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async(**{**kw, "transport": transport}))
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider="openai", model=MODEL, cwd=tmp_path)

    async def complete(backend):
        run = backend.complete([], [], control=completion_control())
        try:
            assert [event async for event in run]
        finally:
            await run.aclose()

    with opened.store:
        context = await asyncio.to_thread(SessionAccountContext.load, tmp_path, manager, opened.metadata)
        # Backend composition resolves, and so pins, the session's account.
        await asyncio.to_thread(context.backend_kwargs, "openai", MODEL)
        initial, _ = await asyncio.to_thread(build_backend, "openai", MODEL, home=tmp_path)
        loop = AgentLoop(initial, opened.store, skill_catalog=SkillCatalog.empty())
        loop.account_context = context
        try:
            child, error = await asyncio.to_thread(resolve_child_backend, loop, unbound)
            if child is not None:
                await child.aclose()
            assert child is None and error is not None, "child accepted a key profile without a valid selection"

            def prepare(metadata):
                return manager._apply_session_settings(
                    metadata, model=other, provider="openai", approval_mode="ask", budget=8192,
                )

            def replacement(metadata):
                selected = metadata.selected_accounts.get("openai:other")
                assert selected == str(second), "model transition did not prepare the target profile pin"
                return build_backend("openai", metadata.model, home=tmp_path, account=AccountId(*selected.split(":", 1)))[0]

            await context.switch_model(loop, prepare=prepare, build_backend=replacement)
            await complete(loop.backend)
            settings = tmp_path / "settings.toml"
            settings.write_text(settings.read_text().replace('account = "test"', 'account = "second"'))
            child, error = await asyncio.to_thread(resolve_child_backend, loop, MODEL)
            assert error is None
            try:
                await complete(child)
            finally:
                await child.aclose()
            assert requests == [("other.invalid", True), ("fixture.invalid", True)], "model switch or child used the wrong endpoint credential"
        finally:
            await loop.close()
