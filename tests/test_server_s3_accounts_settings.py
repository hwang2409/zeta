"""S3-serve (ZETA-659): account_add_v1, account_default_v1, home_settings_model_v1, home_settings_rules_v1."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
from io import StringIO
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
from rich.console import Console

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeContract
from tests.support.server_client import open_serve_tcp
from tests.test_accounts_exhaustion import _codex_token
from tests.test_server import _connect, _request
from tests.test_server_login import rpc
from tests.test_server_observers import _observer
from zeta.accounts import AccountId, AccountRegistryBrokenError, AccountStore
from zeta.accounts.static import StaticCredentials
from zeta.cli.main import build_parser
from zeta.cli.main import main as cli_main
from zeta.config import home_settings
from zeta.core import login_flow
from zeta.models.catalog import known_model_names
from zeta.oauth import OAuthTokens
from zeta.providers import anthropic
from zeta.providers import login as provider_login
from zeta.server import ZetaServer
from zeta.server.handlers.resources import account_list as account_list_resource
from zeta.storage_format import advance
from zeta.tui.app import create_app

USER_CODE = "S3CD-9A2B"
NEW_ACCESS = _codex_token("s3-fresh-secret-token")
NEW_REFRESH = "s3-refresh-secret-token"
SECRET_EMAIL = "private.person@example.invalid"
SECRET_ORG = "Private Org Secret"

ADD_FEATURES = ["account_list_idle_v1", "account_add_v1"]
REMOTE_ADD_FEATURES = [
    "multi_controller",
    "account_list_idle_v1",
    "login_callback_submit_v1",
    "account_login_remote_v1",
    "account_add_v1",
]
DEFAULT_FEATURES = ["multi_controller", "account_list_idle_v1", "account_default_v1"]
MODEL_FEATURES = ["multi_controller", "home_settings_v1", "home_settings_model_v1"]
RULES_FEATURES = ["multi_controller", "home_settings_v1", "home_settings_rules_v1"]
ALL_SETTINGS_FEATURES = ["multi_controller", "home_settings_v1", "home_settings_model_v1", "home_settings_rules_v1"]


def _rev(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _redirect(authorize_url: str, **fields: str) -> str:
    query = parse_qs(urlsplit(authorize_url).query)
    fields.setdefault("state", query["state"][0])
    return f"{query['redirect_uri'][0]}?{urlencode(fields)}"


@pytest.fixture
def fake_oauth(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    exchanges: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/deviceauth/usercode"):
            return httpx.Response(200, json={"device_auth_id": "device-id", "user_code": USER_CODE, "interval": "1"})
        if path.endswith("/deviceauth/token"):
            return httpx.Response(200, json={
                "authorization_code": "device-grant", "code_challenge": "c", "code_verifier": "device-verifier",
            })
        exchanges.append(path)
        return httpx.Response(200, json={
            "access_token": NEW_ACCESS,
            "refresh_token": NEW_REFRESH,
            "expires_in": 3600,
            "account": {"email_address": SECRET_EMAIL},
            "organization": {"name": SECRET_ORG},
        })

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        login_flow.httpx,
        "AsyncClient",
        lambda *_args, **_kwargs: real_client(transport=httpx.MockTransport(answer)),
    )
    monkeypatch.setattr(provider_login, "ANTHROPIC_REDIRECT_URI", "http://localhost:0/callback")
    monkeypatch.setattr(provider_login, "DEFAULT_CODEX_REDIRECT_URI", "http://localhost:0/auth/callback")
    # test-contract: seam keep the real macOS keychain out of the login under test
    monkeypatch.setattr(anthropic, "_keychain_claude_tokens", lambda: None)
    return exchanges


def _setup_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=None)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    return home


def _seed_accounts(home: Path) -> AccountStore:
    store = AccountStore(home)
    for provider, name in (("anthropic", "work"), ("codex", "work"), ("codex", "second")):
        named_account_credentials(home, provider, name).save(
            OAuthTokens(_codex_token(f"{provider}-{name}"), "refresh", 4_000_000_000, SECRET_EMAIL, SECRET_ORG)
        )
    store.rename(AccountId("codex", "second"), "alias-two")
    StaticCredentials(store, AccountId("openai", "open")).save("sk-openai-secret")
    return store


async def _serve_tcp(home: Path, features: list[str], *, provider: str = "codex"):
    server = ZetaServer(
        home=home, port=0, provider=provider,
        backend_factory=lambda *_: (FakeBackend([]), "offline"),
    )
    reader, writer = await _connect(server)
    hello = await rpc(reader, writer, "hello", protocol_version="1.2", features=features)
    return server, reader, writer, hello["result"]


async def _ws_client(contract: ServeContract, role: str = "controller", features: list[str] = ALL_SETTINGS_FEATURES):
    client = await contract.connect(role)  # type: ignore[arg-type]
    hello = await client.request("hello", "hello", {
        "protocol_version": "1.2",
        "features": features,
        **({"role": "observer"} if role == "observer" else {}),
    })
    return client, hello["result"]


# ---------------------------------------------------------------------------
# 1. account_add_v1: login_start {provider, account, new: true} (local + remote)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("provider", "remote"), [
    ("claude", False),
    ("codex", False),
    ("claude", True),
    ("codex", True),
])
async def test_account_add_v1_registers_new_account_without_leaking_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    fake_oauth: list[str], provider: str, remote: bool,
) -> None:
    caplog.set_level("DEBUG")
    home = await asyncio.to_thread(_setup_home, tmp_path, monkeypatch)
    await asyncio.to_thread(_seed_accounts, home)
    features = REMOTE_ADD_FEATURES if remote else ADD_FEATURES
    server, reader, writer, hello = await _serve_tcp(home, features, provider=provider)
    frames: list[dict] = []
    try:
        assert "account_add_v1" in hello["capabilities"]["features"]
        params: dict[str, object] = {"provider": provider, "account": "fresh_1-a", "new": True}
        if remote:
            params["remote"] = True
        started_reply = await rpc(reader, writer, "login_start", **params)
        frames.append(started_reply)
        assert "result" in started_reply, started_reply
        started = started_reply["result"]
        if remote:
            login_id = started["login_id"]
            if provider == "codex":
                assert started["user_code"] == USER_CODE
            else:
                cb = _redirect(started["authorize_url"], code="synthetic-add-code")
                done_cb = await rpc(reader, writer, "login_complete", login_id=login_id, callback_url=cb)
                frames.append(done_cb)
                assert done_cb["result"] == {"state": "pending"}
            attempt = server.login_broker.attempt(login_id)
            assert attempt is not None and attempt.task is not None
            await await_or_fail(asyncio.gather(attempt.task, return_exceptions=True), what="remote add login")
            status_reply = await rpc(reader, writer, "login_status", login_id=login_id)
        else:
            assert started["state"] == "pending"
            cb = _redirect(started["authorization_url"], code="synthetic-add-code")
            # finish via local callback listener
            parsed = urlsplit(cb)
            c_reader, c_writer = await asyncio.open_connection("127.0.0.1", parsed.port)
            c_writer.write(f"GET {parsed.path}?{parsed.query} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
            await c_writer.drain()
            await c_reader.read()
            c_writer.close()
            await c_writer.wait_closed()
            client_obj = next(iter(server.connections.clients()))
            await await_or_fail(client_obj.logins.attempts[provider].task, what="local add login")
            status_reply = await rpc(reader, writer, "login_status", provider=provider)
        frames.append(status_reply)
        assert status_reply["result"]["state"] == "succeeded"
        listed = await rpc(reader, writer, "account_list")
        frames.append(listed)
        canonical = "anthropic" if provider == "claude" else provider
        assert any(row["account"] == f"{canonical}:fresh_1-a" and row["available"] for row in listed["result"]["data"]["accounts"])
    finally:
        await close_serve(server, writer)
    assert len(fake_oauth) == 1
    dumped = json.dumps(frames) + "\n" + caplog.text
    for forbidden in (NEW_ACCESS, NEW_REFRESH, SECRET_EMAIL, SECRET_ORG, "synthetic-add-code", "sk-openai-secret"):
        assert forbidden not in dumped


@pytest.mark.parametrize(("case", "features", "params", "setup", "expected_code", "expected_data"), [
    ("unnegotiated-new", ["account_list_idle_v1"], {"provider": "codex", "account": "fresh", "new": True}, None, -32602, {"code": "invalid_params"}),
    ("new-false", ADD_FEATURES, {"provider": "codex", "account": "fresh", "new": False}, None, -32602, {"code": "invalid_params"}),
    ("missing-account", ADD_FEATURES, {"provider": "codex", "new": True}, None, -32602, {"code": "invalid_params"}),
    ("missing-provider", ADD_FEATURES, {"account": "fresh", "new": True}, None, -32602, {"code": "invalid_params"}),
    ("bad-label-upper", ADD_FEATURES, {"provider": "codex", "account": "Fresh", "new": True}, None, -32602, {"code": "invalid_params"}),
    ("bad-label-colon", ADD_FEATURES, {"provider": "codex", "account": "codex:fresh", "new": True}, None, -32602, {"code": "invalid_params"}),
    ("bad-label-long", ADD_FEATURES, {"provider": "codex", "account": "a" * 33, "new": True}, None, -32602, {"code": "invalid_params"}),
    ("bad-label-empty", ADD_FEATURES, {"provider": "codex", "account": "", "new": True}, None, -32602, {"code": "invalid_params"}),
    ("bad-provider", ADD_FEATURES, {"provider": "anthropic", "account": "fresh", "new": True}, None, -32602, {"code": "invalid_params"}),
    ("extra-param", ADD_FEATURES, {"provider": "codex", "account": "fresh", "new": True, "extra": 1}, None, -32602, {"code": "invalid_params"}),
    ("exists-by-name", ADD_FEATURES, {"provider": "codex", "account": "work", "new": True}, None, -32602, {"code": "invalid_params", "reason": "account_exists"}),
    ("exists-by-label", ADD_FEATURES, {"provider": "codex", "account": "alias-two", "new": True}, None, -32602, {"code": "invalid_params", "reason": "account_exists"}),
    ("exists-remote", REMOTE_ADD_FEATURES, {"provider": "claude", "account": "work", "new": True, "remote": True}, None, -32602, {"code": "invalid_params", "reason": "account_exists"}),
    ("race-exists-after-precheck", ADD_FEATURES, {"provider": "codex", "account": "race_new", "new": True}, "race_exists", -32602, {"code": "invalid_params", "reason": "account_exists"}),
    ("remote-unnegotiated", ADD_FEATURES, {"provider": "codex", "account": "fresh", "new": True, "remote": True}, None, -32602, {"code": "invalid_params"}),
    ("broken-registry", ADD_FEATURES, {"provider": "codex", "account": "fresh", "new": True}, "broken", -32005, {"code": "state_unavailable"}),
    ("lock-busy", ADD_FEATURES, {"provider": "codex", "account": "fresh", "new": True}, "locked", -32005, {"code": "login_in_progress"}),
])
async def test_account_add_v1_error_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_oauth: list[str],
    case: str, features: list[str], params: dict[str, object], setup: str | None,
    expected_code: int, expected_data: dict[str, object],
) -> None:
    home = await asyncio.to_thread(_setup_home, tmp_path, monkeypatch)
    store = await asyncio.to_thread(_seed_accounts, home)
    lock_cm = None
    if setup == "broken":
        (home / "accounts.json").write_text("{not-json", encoding="utf-8")
    elif setup == "locked":
        lock_cm = store.provider_login_lock("codex")
        await asyncio.to_thread(lock_cm.__enter__)
    server, reader, writer, _ = await _serve_tcp(home, features)
    if setup == "race_exists":
        real_registered = server.login_broker.registered_account

        def create_after_precheck(provider: str, reference: str):
            existing = real_registered(provider, reference)
            if existing is None:
                named_account_credentials(home, provider, reference).save(
                    OAuthTokens(_codex_token("raced"), "refresh", 4_000_000_000)
                )
            return existing

        # test-contract: seam create the label between the serve pre-check and the lock-held check
        monkeypatch.setattr(server.login_broker, "registered_account", create_after_precheck)
    try:
        reply = await rpc(reader, writer, "login_start", **params)
        assert "error" in reply, (case, reply)
        assert reply["error"]["code"] == expected_code, (case, reply)
        assert reply["error"]["data"] == expected_data, (case, reply)
    finally:
        await close_serve(server, writer)
        if lock_cm is not None:
            await asyncio.to_thread(lock_cm.__exit__, None, None, None)


async def test_account_add_v1_broken_registry_after_authorize_url_returns_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_oauth: list[str],
) -> None:
    home = await asyncio.to_thread(_setup_home, tmp_path, monkeypatch)
    await asyncio.to_thread(_seed_accounts, home)
    server, reader, writer, _ = await _serve_tcp(home, REMOTE_ADD_FEATURES, provider="claude")
    try:
        started = (await rpc(
            reader, writer, "login_start", provider="claude", account="fresh_broken", new=True, remote=True,
        ))["result"]
        login_id = started["login_id"]
        # Corrupt the registry after the authorize URL was delivered.
        (home / "accounts.json").write_text("{broken", encoding="utf-8")
        cb = _redirect(started["authorize_url"], code="synthetic-broken-code")
        done_cb = await rpc(reader, writer, "login_complete", login_id=login_id, callback_url=cb)
        assert done_cb["result"] == {"state": "pending"}
        attempt = server.login_broker.attempt(login_id)
        assert attempt is not None and attempt.task is not None
        await await_or_fail(asyncio.gather(attempt.task, return_exceptions=True), what="broken publish login")
        assert isinstance(attempt.error, AccountRegistryBrokenError)
        status_reply = await rpc(reader, writer, "login_status", login_id=login_id)
        assert "result" in status_reply, status_reply
        assert status_reply["result"]["state"] == "failed"
        assert status_reply["result"]["error"]["code"] == "login_save_failed"
    finally:
        await close_serve(server, writer)


# ---------------------------------------------------------------------------
# 2. account_default_v1: account_set_default {account} + TUI /accounts default
# ---------------------------------------------------------------------------


async def test_account_set_default_success_and_error_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    home = await asyncio.to_thread(_setup_home, tmp_path, monkeypatch)
    await asyncio.to_thread(_seed_accounts, home)
    # test-contract: seam shorten the registry lock wait so timeout is tested without a 1s stall
    monkeypatch.setattr(account_list_resource, "_ACCOUNT_DEFAULT_LOCK_SECONDS", 0.05)

    server, reader, writer, hello = await _serve_tcp(home, DEFAULT_FEATURES)
    writers = [writer]
    try:
        assert "account_default_v1" in hello["capabilities"]["features"]
        assert "account_set_default" in hello["capabilities"]["requests"]

        # Unnegotiated connection cannot call it
        plain_r, plain_w = await await_or_fail(open_serve_tcp(server), what="plain controller")
        writers.append(plain_w)
        plain_hello = (
            await rpc(plain_r, plain_w, "hello", protocol_version="1.2", features=["multi_controller", "account_list_idle_v1"])
        )["result"]
        assert "account_set_default" not in plain_hello["capabilities"]["requests"]
        unneg = await rpc(plain_r, plain_w, "account_set_default", account="codex:second")
        assert unneg["error"]["code"] == -32601

        # Observer is refused
        obs_r, obs_w = await _observer(server, features=["serve_observers", *DEFAULT_FEATURES])
        writers.append(obs_w)
        obs_err = (await _request(obs_r, obs_w, "d", "account_set_default", {"account": "codex:second"}))[-1]["error"]
        assert obs_err["code"] == -32008 and obs_err["data"]["code"] == "observer_read_only"

        # Invalid params table
        for bad in (
            {},
            {"account": "codex:second", "extra": True},
            {"account": 123},
            {"account": "no-colon"},
            {"account": "claude:work"},
            {"account": "codex:does-not-exist"},
            {"account": "codex:../bad"},
        ):
            err = (await _request(reader, writer, "bad", "account_set_default", bad))[-1]["error"]
            assert err["code"] == -32602 and err["data"] == {"code": "invalid_params"}, (bad, err)

        # Success for codex (by label resolves to canonical id) and openai (does not write codex provider)
        set_codex = (await rpc(reader, writer, "account_set_default", account="codex:alias-two"))["result"]
        listed = (await rpc(reader, writer, "account_list"))["result"]
        assert set_codex == {"account": "codex:second", "revision": listed["revision"]}
        defaults = {row["account"]: row["default"] for row in listed["data"]["accounts"]}
        assert defaults["codex:second"] is True and defaults["codex:work"] is False
        assert (home / "settings.toml").read_text(encoding="utf-8").startswith('provider = "codex"')

        # OpenAI default keeps settings.toml provider intact
        settings_before = (home / "settings.toml").read_bytes()
        set_openai = (await rpc(reader, writer, "account_set_default", account="openai:open"))["result"]
        listed2 = (await rpc(reader, writer, "account_list"))["result"]
        assert set_openai == {"account": "openai:open", "revision": listed2["revision"]}
        assert (home / "settings.toml").read_bytes() == settings_before

        # CLI `zeta accounts` sees the exact same default
        assert await asyncio.to_thread(cli_main, ["accounts", "--json"]) == 0
        cli_rows = json.loads(capsys.readouterr().out)
        assert any(r["id"] == "codex:second" and r["default"] for r in cli_rows)

        # Lock timeout -> -32008 account_lock_timeout
        lock_fd = os.open(home / ".accounts.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            timed_out = await rpc(reader, writer, "account_set_default", account="codex:work")
            assert timed_out["error"]["code"] == -32008
            assert timed_out["error"]["data"]["code"] == "account_lock_timeout"
        finally:
            os.close(lock_fd)

        # Broken registry -> -32005 state_unavailable
        (home / "accounts.json").write_text("{broken", encoding="utf-8")
        broken = await rpc(reader, writer, "account_set_default", account="codex:work")
        assert broken["error"]["code"] == -32005
        assert broken["error"]["data"]["code"] == "state_unavailable"
    finally:
        await close_serve(server, *writers)


async def test_tui_and_serve_slash_accounts_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = await asyncio.to_thread(_setup_home, tmp_path, monkeypatch)
    await asyncio.to_thread(_seed_accounts, home)
    monkeypatch.setattr("zeta.tui.app.build_backend", lambda *_a, **_kw: (FakeBackend([]), "offline"))
    args = build_parser().parse_args(["--provider", "codex", "--no-auto-memory"])
    app = await asyncio.to_thread(create_app, args)
    app.console = Console(file=StringIO(), width=120, force_terminal=False)
    try:
        usage = await app._slash_commands.dispatch(app, "/accounts default")
        assert "usage:" in usage
        missing = await app._slash_commands.dispatch(app, "/accounts default codex:nope")
        assert "default unchanged:" in missing
        ok = await app._slash_commands.dispatch(app, "/accounts default codex:second")
        assert "default account for codex set to codex:second" in ok
        assert AccountStore(home).default("codex") == AccountId("codex", "second")
        # Home default changes are not gated on active-session switching availability.
        turn_gate: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        app._active_task = asyncio.create_task(await_or_fail(turn_gate, what="active turn gate"))
        try:
            assert app._accounts_switching_unavailable() == "switching waits until the turn ends"
            during_turn = await app._slash_commands.dispatch(app, "/accounts default codex:work")
            assert "default account for codex set to codex:work" in during_turn
            assert AccountStore(home).default("codex") == AccountId("codex", "work")
        finally:
            turn_gate.set_result(None)
            await await_or_fail(app._active_task, what="active turn task")
            app._active_task = None
    finally:
        await app.close()


# ---------------------------------------------------------------------------
# 3 & 4. home_settings_model_v1 & home_settings_rules_v1 + byte preservation
# ---------------------------------------------------------------------------


_RICH_TOML = (
    b'# leading comment\n'
    b'model = "claude-sonnet-4-6"  # keep model comment\n'
    b'unknown = [1, 2, 3]\n'
    b'inline = { a = 1, b = "two" }\n'
    b'text = """line one\nline two"""\n\n'
    b'[model_classes]\n'
    b'fast = ["claude-haiku-4-5", "gpt-5.6-luna"]\n\n'
    b'[future]\n'
    b'z = true # tail'
)


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_byte_preservation_for_model_and_rules_keys(tmp_path: Path, eol: bytes) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    raw = _RICH_TOML.replace(b"\n", eol)
    path = home / "settings.toml"
    path.write_bytes(raw)

    # 1. model.default change keeps inline comment and every unrelated byte
    got = home_settings.get(home, include_model=True, include_rules=True)
    upd = home_settings.update(
        home, got["revision"], [{"key": "model.default", "value": "gpt-5.6-luna"}],
        include_model=True, include_rules=True,
    )
    after_model = path.read_bytes()
    assert after_model == raw.replace(b'"claude-sonnet-4-6"', b'"gpt-5.6-luna"')

    # 2. model.class set then clear restores exact bytes
    upd2 = home_settings.update(
        home, upd["revision"], [{"key": "model.class", "value": "fast"}],
        include_model=True, include_rules=True,
    )
    after_class = path.read_bytes()
    assert b'model_class = "fast"' + eol in after_class
    assert after_class.endswith(b"[future]" + eol + b"z = true # tail")
    upd3 = home_settings.update(
        home, upd2["revision"], [{"key": "model.class", "value": None}],
        include_model=True, include_rules=True,
    )
    assert path.read_bytes() == after_model

    # 3. approval.rules.allow append preserves every prior byte verbatim (including CRLF + no trailing newline)
    upd4 = home_settings.update(
        home, upd3["revision"], [{"key": "approval.rules.allow", "value": ["bash(git status*)", "read"]}],
        include_model=True, include_rules=True,
    )
    after_allow = path.read_bytes()
    assert after_allow.startswith(after_model + eol)
    assert b'[approval]' + eol + b'allow = ["bash(git status*)", "read"]' in after_allow

    # 4. approval.rules.deny adds sibling key inside [approval] without disturbing earlier bytes or line endings
    upd5 = home_settings.update(
        home, upd4["revision"], [{"key": "approval.rules.deny", "value": ["bash(rm *)"]}],
        include_model=True, include_rules=True,
    )
    after_deny = path.read_bytes()
    assert after_deny.startswith(after_model + eol)
    assert b'allow = ["bash(git status*)", "read"]' in after_deny
    assert b'deny = ["bash(rm *)"]' in after_deny

    # 5. replacing approval.rules.allow keeps deny and all unrelated bytes
    upd6 = home_settings.update(
        home, upd5["revision"], [{"key": "approval.rules.allow", "value": ["read"]}],
        include_model=True, include_rules=True,
    )
    after_replace = path.read_bytes()
    assert after_replace.startswith(after_model + eol)
    assert b'allow = ["read"]' in after_replace
    assert b'deny = ["bash(rm *)"]' in after_replace
    assert upd6["settings"]["approval"]["rules"] == {"allow": ["read"], "ask": [], "deny": ["bash(rm *)"]}


@pytest.mark.asyncio
async def test_home_settings_model_v1_through_real_serve_wire(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    settings = home / "settings.toml"
    initial = b'[model_classes]\nfast = ["claude-haiku-4-5", "gpt-5.6-luna"]\n'
    settings.write_bytes(initial)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        v1, _ = await _ws_client(contract, features=["multi_controller", "home_settings_v1"])
        client, hello = await _ws_client(contract, features=MODEL_FEATURES)
        obs, _ = await _ws_client(contract, role="observer", features=["serve_observers", *MODEL_FEATURES])

        assert "home_settings_model_v1" in hello["capabilities"]["features"]

        # Without feature: no settings.model and update refused
        v1_get = (await v1.request("v1g", "home_settings_get"))["result"]
        assert "model" not in v1_get["settings"]
        v1_upd = await v1.request("v1u", "home_settings_update", {
            "expected_revision": v1_get["revision"],
            "changes": [{"key": "model.default", "value": "gpt-5.6-luna"}],
        })
        assert v1_upd["error"]["code"] == -32602 and v1_upd["error"]["data"] == {"code": "invalid_params"}

        # Observer can read settings.model but cannot update
        obs_get = (await obs.request("og", "home_settings_get"))["result"]
        assert obs_get["settings"]["model"] == {"default": None, "class": None, "classes": ["fast", "default"]}
        obs_upd = await obs.request("ou", "home_settings_update", {
            "expected_revision": obs_get["revision"],
            "changes": [{"key": "model.default", "value": "gpt-5.6-luna"}],
        })
        assert obs_upd["error"]["code"] == -32008 and obs_upd["error"]["data"]["code"] == "observer_read_only"

        # Validation error table
        rev = obs_get["revision"]
        for bad_change in (
            {"key": "model.default", "value": "not-in-catalog"},
            {"key": "model.default", "value": "gpt-6.2-sol bad"},
            {"key": "model.default", "value": "gpt-" + "x" * 256},
            {"key": "model.default", "value": "openai:missing/model"},
            {"key": "model.default", "value": ""},
            {"key": "model.default", "value": 42},
            {"key": "model.class", "value": "unknown-class"},
            {"key": "model.class", "value": "bad/class"},
            {"key": "model.class", "value": 42},
        ):
            bad = await client.request("bad", "home_settings_update", {
                "expected_revision": rev, "changes": [bad_change],
            })
            assert bad["error"]["code"] == -32602 and bad["error"]["data"] == {"code": "invalid_params"}, bad_change

        # Success: set model.default (static and live-only routable codex names), verify session stays unchanged
        assert "gpt-6.2-sol" not in known_model_names()
        first_session = (await client.request("s1", "new_session", {"provider": "codex"}))["result"]["session"]
        for idx, model_name in enumerate(("claude-sonnet-4-6", "gpt-6.2-sol"), start=1):
            upd = (await client.request(f"u1-{idx}", "home_settings_update", {
                "expected_revision": rev,
                "changes": [{"key": "model.default", "value": model_name}],
            }))["result"]
            assert upd["settings"]["model"] == {
                "default": model_name, "class": None, "classes": ["fast", "default"],
            }
            assert upd["restart"] == {"serve": False, "sessions": [], "complete": True}
            rev = upd["revision"]
        still_first = (await client.request("st", "status"))["result"]["session"]
        assert still_first["session_id"] == first_session["session_id"]
        assert still_first["model"] == first_session["model"]

        # Semantic no-op keeps revision
        noop = (await client.request("u2", "home_settings_update", {
            "expected_revision": upd["revision"],
            "changes": [{"key": "model.default", "value": "gpt-6.2-sol"}],
        }))["result"]
        assert noop["revision"] == upd["revision"]

        # Set model.class to configured class "fast" and clear model.default to null
        upd_cls = (await client.request("u3", "home_settings_update", {
            "expected_revision": noop["revision"],
            "changes": [{"key": "model.class", "value": "fast"}],
        }))["result"]
        assert upd_cls["settings"]["model"]["class"] == "fast"
        cleared = (await client.request("u4", "home_settings_update", {
            "expected_revision": upd_cls["revision"],
            "changes": [{"key": "model.default", "value": None}],
        }))["result"]
        assert cleared["settings"]["model"]["default"] is None

        # Stale revision
        stale = await client.request("stale", "home_settings_update", {
            "expected_revision": obs_get["revision"],
            "changes": [{"key": "model.class", "value": "default"}],
        })
        assert stale["error"]["code"] == -32009 and stale["error"]["data"]["code"] == "stale_revision"

        # Custom layout refused
        custom_raw = b'model = """claude-sonnet-4-6"""\n'
        settings.write_bytes(custom_raw)
        custom_err = await client.request("cust", "home_settings_update", {
            "expected_revision": _rev(custom_raw),
            "changes": [{"key": "model.default", "value": "gpt-5.6-luna"}],
        })
        assert custom_err["error"]["code"] == -32602 and custom_err["error"]["data"]["code"] == "custom_home_setting"
    finally:
        await contract.close()


@pytest.mark.asyncio
async def test_home_settings_rules_v1_through_real_serve_wire(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    settings = home / "settings.toml"
    initial = b'# keep\n[approval]\nallow = ["read"]\n'
    settings.write_bytes(initial)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        v1, _ = await _ws_client(contract, features=["multi_controller", "home_settings_v1"])
        client, hello = await _ws_client(contract, features=RULES_FEATURES)
        obs, _ = await _ws_client(contract, role="observer", features=["serve_observers", *RULES_FEATURES])

        assert "home_settings_rules_v1" in hello["capabilities"]["features"]

        # Without feature: rules absent and update refused
        v1_get = (await v1.request("v1g", "home_settings_get"))["result"]
        assert "rules" not in v1_get["settings"]["approval"]
        v1_upd = await v1.request("v1u", "home_settings_update", {
            "expected_revision": v1_get["revision"],
            "changes": [{"key": "approval.rules.allow", "value": ["read"]}],
        })
        assert v1_upd["error"]["code"] == -32602 and v1_upd["error"]["data"] == {"code": "invalid_params"}

        # Observer read ok, update refused
        obs_get = (await obs.request("og", "home_settings_get"))["result"]
        assert obs_get["settings"]["approval"]["rules"] == {"allow": ["read"], "ask": [], "deny": []}
        obs_upd = await obs.request("ou", "home_settings_update", {
            "expected_revision": obs_get["revision"],
            "changes": [{"key": "approval.rules.allow", "value": ["read", "write"]}],
        })
        assert obs_upd["error"]["code"] == -32008 and obs_upd["error"]["data"]["code"] == "observer_read_only"

        rev = obs_get["revision"]
        # Bad rule index table
        for rules, expected_index in (
            (["bad("], 0),
            (["read", "bash(git status*)", "bad()"], 2),
            (["read", "bash(" + "x" * 510 + ")"], 1),
            (["read", "bad rule"], 1),
        ):
            bad = await client.request("bad-rule", "home_settings_update", {
                "expected_revision": rev,
                "changes": [{"key": "approval.rules.allow", "value": rules}],
            })
            assert bad["error"]["code"] == -32602
            assert bad["error"]["data"] == {
                "code": "invalid_params", "reason": "invalid_rule", "index": expected_index,
            }, (rules, bad)

        # Structural invalid params (>200 rules, wrong list key, non-list, non-string element)
        for bad_change in (
            {"key": "approval.rules.allow", "value": ["read"] * 201},
            {"key": "approval.rules.other", "value": ["read"]},
            {"key": "approval.rules.allow", "value": "read"},
            {"key": "approval.rules.allow", "value": [123]},
        ):
            bad = await client.request("bad", "home_settings_update", {
                "expected_revision": rev, "changes": [bad_change],
            })
            assert bad["error"]["code"] == -32602 and bad["error"]["data"] == {"code": "invalid_params"}, bad_change

        # Success for allow, ask, deny
        u1 = (await client.request("u1", "home_settings_update", {
            "expected_revision": rev,
            "changes": [{"key": "approval.rules.allow", "value": ["read", "bash(git status*)"]}],
        }))["result"]
        assert u1["settings"]["approval"]["rules"] == {
            "allow": ["read", "bash(git status*)"], "ask": [], "deny": [],
        }
        assert u1["restart"] == {"serve": False, "sessions": [], "complete": True}

        u2 = (await client.request("u2", "home_settings_update", {
            "expected_revision": u1["revision"],
            "changes": [{"key": "approval.rules.ask", "value": ["bash(git push*)"]}],
        }))["result"]
        u3 = (await client.request("u3", "home_settings_update", {
            "expected_revision": u2["revision"],
            "changes": [{"key": "approval.rules.deny", "value": ["bash(rm *)"]}],
        }))["result"]
        assert u3["settings"]["approval"]["rules"] == {
            "allow": ["read", "bash(git status*)"],
            "ask": ["bash(git push*)"],
            "deny": ["bash(rm *)"],
        }

        # Clear list to []
        u4 = (await client.request("u4", "home_settings_update", {
            "expected_revision": u3["revision"],
            "changes": [{"key": "approval.rules.ask", "value": []}],
        }))["result"]
        assert u4["settings"]["approval"]["rules"]["ask"] == []

        # Custom non-table approval refused
        bad_layout = b'approval = "custom"\n'
        settings.write_bytes(bad_layout)
        cust = await client.request("cust", "home_settings_update", {
            "expected_revision": _rev(bad_layout),
            "changes": [{"key": "approval.rules.allow", "value": ["read"]}],
        })
        assert cust["error"]["code"] == -32602 and cust["error"]["data"]["code"] == "custom_home_setting"
    finally:
        await contract.close()


async def test_tui_model_default_and_permissions_rules_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    settings_path = home / "settings.toml"
    settings_path.write_text(
        '[model_classes]\nfast = ["claude-haiku-4-5", "gpt-5.6-luna"]\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setattr("zeta.tui.app.build_backend", lambda *_a, **_kw: (FakeBackend([]), "offline"))
    args = build_parser().parse_args(["--provider", "codex", "--no-auto-memory"])
    app = await asyncio.to_thread(create_app, args)
    app.console = Console(file=StringIO(), width=120, force_terminal=False)
    try:
        # /model default <name> (static and live-only codex) and --class <c>
        assert "changed to claude-sonnet-4-6" in await app._slash_commands.dispatch(
            app, "/model default claude-sonnet-4-6"
        )
        assert "changed to gpt-6.2-sol" in await app._slash_commands.dispatch(
            app, "/model default gpt-6.2-sol"
        )
        assert "changed to fast" in await app._slash_commands.dispatch(
            app, "/model default --class fast"
        )
        assert "unknown model" in await app._slash_commands.dispatch(
            app, "/model default bogus-model"
        )
        assert "unknown model class" in await app._slash_commands.dispatch(
            app, "/model default --class nope"
        )
        view_model = await app._slash_commands.dispatch(app, "/model default")
        assert "Home default model: gpt-6.2-sol" in view_model
        assert "Home default model class: fast" in view_model

        # /permissions allow|ask|deny add|remove <rule> + /permissions shows home rules
        add_allow = await app._slash_commands.dispatch(app, "/permissions allow add bash(git status*)")
        assert "Home approval allow rule added: bash(git status*)." in add_allow
        add_deny = await app._slash_commands.dispatch(app, "/permissions deny add bash(rm *)")
        assert "Home approval deny rule added: bash(rm *)." in add_deny
        add_ask = await app._slash_commands.dispatch(app, "/permissions ask add bash(git push*)")
        assert "Home approval ask rule added: bash(git push*)." in add_ask
        bad_rule = await app._slash_commands.dispatch(app, "/permissions allow add bad(")
        assert "invalid approval rule" in bad_rule

        # A rule written externally (e.g. via serve / web) shows up in /permissions immediately
        got = await asyncio.to_thread(home_settings.get, home, include_rules=True)
        await asyncio.to_thread(
            home_settings.update,
            home,
            got["revision"],
            [{"key": "approval.rules.allow", "value": [*got["settings"]["approval"]["rules"]["allow"], "read"]}],
        )
        perm_view = await app._slash_commands.dispatch(app, "/permissions")
        assert "Home approval rules for new sessions:" in perm_view
        assert "Allow: bash(git status*), read" in perm_view
        assert "Ask: bash(git push*)" in perm_view
        assert "Deny: bash(rm *)" in perm_view

        rem = await app._slash_commands.dispatch(app, "/permissions allow remove bash(git status*)")
        assert "Home approval allow rule removed: bash(git status*)." in rem
        missing = await app._slash_commands.dispatch(app, "/permissions allow remove bash(git status*)")
        assert "no home allow rule matches" in missing
    finally:
        await app.close()
