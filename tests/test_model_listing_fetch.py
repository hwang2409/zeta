"""Live model listings: each account's own OAuth owner fetches, parses, and stores them."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import await_or_fail, hang_guard
from tests.support.provider_peers import codex_jwt
from zeta.accounts import AccountCredentials, AccountId, AccountStore, model_fetch
from zeta.accounts.model_fetch import refresh_listing
from zeta.accounts.model_listings import (
    CachedListing,
    ListedModel,
    read_cached_listing,
    write_cached_listing,
)
from zeta.codex import CodexCredentialDriver
from zeta.models import catalog
from zeta.models.catalog import CatalogRoute, model_refusal, publish_listing
from zeta.oauth import OAuthTokens
from zeta.providers.anthropic import AnthropicCredentialDriver

CODEX = AccountId("codex", "work1")
CLAUDE = AccountId("anthropic", "work")
WAIT = hang_guard(20)
Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def _listings(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate the process-wide listings from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})


def logged_in(home: Path, account: AccountId, access: str = "") -> tuple[AccountStore, CatalogRoute]:
    token = access or (codex_jwt("acct-1") if account.provider == "codex" else "access-fixture-0")
    named_account_credentials(home, account.provider, account.name).save(
        OAuthTokens(token, "refresh-fixture-0", 4_000_000_000)
    )
    store = AccountStore(home)
    route = store.catalog_route(account)
    assert route is not None
    return store, route


def owner(store: AccountStore, account: AccountId) -> AccountCredentials:
    driver = CodexCredentialDriver() if account.provider == "codex" else AnthropicCredentialDriver()
    return AccountCredentials(store, account, driver)


async def fetch(store: AccountStore, route: CatalogRoute, handler: Handler, *, min_age: float = 300.0):
    account = CODEX if route.provider == "codex" else CLAUDE
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
        return await await_or_fail(
            refresh_listing(store, owner(store, account), client, route, min_age=min_age),
            timeout=hang_guard(), what="model listing fetch",
        )


def codex_body(*slugs: str, hidden: tuple[str, ...] = ()) -> dict[str, object]:
    return {"models": [
        {"slug": slug, "visibility": "hide" if slug in hidden else "list", "priority": rank}
        for rank, slug in enumerate(slugs)
    ]}


@pytest.mark.asyncio
async def test_codex_listing_complete_includes_hidden_slugs(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path, CODEX)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=codex_body("gpt-a", "gpt-reserve", hidden=("gpt-reserve",)))

    cached = await fetch(store, route, handler)
    assert cached is not None and cached.complete
    assert {(m.id, m.listed) for m in cached.models} == {("gpt-a", True), ("gpt-reserve", False)}
    publish_listing(cached.listing())
    assert model_refusal(route, "gpt-reserve") is None, "a hidden slug is accepted"
    assert model_refusal(route, "gpt-missing") is not None
    sent = requests[-1]
    assert sent.url.params["client_version"] == model_fetch.CODEX_CATALOG_CLIENT_VERSION
    assert sent.headers["accept"] == "application/json" and "content-type" not in sent.headers

    def missing_slug(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"models": [*codex_body("gpt-a")["models"], {"visibility": "list"}]})

    partial = await fetch(store, route, missing_slug, min_age=0.0)
    assert partial is not None and not partial.complete and partial.etag is None
    assert read_cached_listing(store, route) == partial


@pytest.mark.asyncio
async def test_codex_empty_listing_is_advisory_and_refuses_nothing(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path, CODEX)

    def empty(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"models": []}, headers={"etag": 'W/"empty"'})

    cached = await fetch(store, route, empty)
    assert cached is not None and not cached.complete, "an empty body must not be a complete listing"
    assert cached.etag is None
    publish_listing(cached.listing())
    assert model_refusal(route, "gpt-5.6-luna") is None, "an empty listing refuses nothing"


@pytest.mark.asyncio
async def test_codex_304_renews_only_matching_complete_entry(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path, CODEX)
    old = time.time() - 600
    stored = CachedListing(
        route, model_fetch._source("codex"), True, old, old + 2700, (ListedModel("gpt-a", 0),), 'W/"one"',
    )
    assert await asyncio.to_thread(write_cached_listing, store, stored)
    matches: list[str | None] = []

    def not_modified(request: httpx.Request) -> httpx.Response:
        matches.append(request.headers.get("if-none-match"))
        return httpx.Response(304)

    renewed = await fetch(store, route, not_modified)
    assert matches == ['W/"one"']
    assert renewed is not None and renewed.complete and renewed.models == stored.models
    assert renewed.checked_at > old + 590 and renewed.expires_at == renewed.checked_at + model_fetch.DECISIVE_SECONDS

    # Another source (an older client_version) sends no ETag, so a 304 cannot renew it.
    other = CachedListing(route, "b" * 64, True, old, old + 2700, (ListedModel("gpt-a", 0),), 'W/"one"')
    assert await asyncio.to_thread(write_cached_listing, store, other)
    kept = await fetch(store, route, not_modified)
    assert matches[-1] is None
    assert kept is not None and kept.checked_at == old, "the stored listing is kept, not renewed"
    assert kept.attempt is not None and kept.attempt.error == "invalid_response"


@pytest.mark.asyncio
async def test_claude_pages_until_has_more_false(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path, CLAUDE)
    pages = {None: (["claude-a"], True), "claude-a": (["claude-b"], True), "claude-b": (["claude-c"], False)}
    afters: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        after = request.url.params.get("after_id")
        afters.append(after)
        assert "oauth-2025-04-20" in request.headers["anthropic-beta"]
        assert request.headers["anthropic-version"] == "2023-06-01"
        ids, more = pages[after]
        return httpx.Response(200, json={"data": [{"id": i} for i in ids], "has_more": more, "last_id": ids[-1]})

    cached = await fetch(store, route, handler)
    assert afters == [None, "claude-a", "claude-b"]
    assert cached is not None and [m.id for m in cached.models] == ["claude-a", "claude-b", "claude-c"]
    assert not cached.complete, "claude listings are advisory in item 1"


@pytest.mark.asyncio
async def test_claude_partial_pages_is_advisory(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path, CLAUDE)
    calls = 0

    def second_page_fails(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.params.get("after_id"):
            return httpx.Response(500)
        return httpx.Response(200, json={"data": [{"id": "claude-a"}], "has_more": True, "last_id": "claude-a"})

    partial = await fetch(store, route, second_page_fails)
    assert calls == 2 and partial is not None and not partial.complete
    assert [m.id for m in partial.models] == ["claude-a"]
    publish_listing(partial.listing())
    assert model_refusal(route, "claude-missing") is None

    calls = 0

    def endless(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        page = f"claude-p{calls}"
        return httpx.Response(200, json={"data": [{"id": page}], "has_more": True, "last_id": page})

    capped = await fetch(store, route, endless, min_age=0.0)
    assert calls == model_fetch.MAX_CLAUDE_PAGES
    assert capped is not None and not capped.complete and len(capped.models) == model_fetch.MAX_CLAUDE_PAGES


@pytest.mark.asyncio
async def test_claude_dated_ids_add_aliases(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path, CLAUDE)
    ids = ["claude-opus-4-20250514", "claude-3-5-sonnet-20241022", "claude-sonnet-4-5-20250929", "claude-fable"]

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"data": [{"id": i} for i in ids], "has_more": False})

    cached = await fetch(store, route, handler)
    assert cached is not None
    assert {m.id for m in cached.models} == {
        *ids, "claude-opus-4", "claude-opus-4-0", "claude-3-5-sonnet", "claude-3-5-sonnet-latest", "claude-sonnet-4-5",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["oversize-body", "too-many-ids"])
async def test_oversize_body_or_too_many_ids_is_advisory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    store, route = logged_in(tmp_path, CODEX)
    slugs = [f"gpt-{i}" for i in range(1001 if case == "too-many-ids" else 3)]
    if case == "oversize-body":
        monkeypatch.setattr(model_fetch, "MAX_BODY_BYTES", 64)

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=codex_body(*slugs), headers={"etag": 'W/"big"'})

    cached = await fetch(store, route, handler)
    assert cached is not None and not cached.complete and cached.etag is None
    assert len(cached.models) == (1000 if case == "too-many-ids" else 0)
    publish_listing(cached.listing())
    assert model_refusal(route, "gpt-missing") is None


_REFRESH_CHILD = """
import asyncio, json, sys
from pathlib import Path
import httpx
import zeta
from zeta.accounts import AccountCredentials, AccountId, AccountStore
from zeta.accounts import model_fetch
from zeta.providers.anthropic import AnthropicCredentialDriver

home, url = Path(sys.argv[1]), sys.argv[2]
assert Path(zeta.__file__).resolve().is_relative_to(Path.cwd() / "src"), "wrong zeta import"
model_fetch.CLAUDE_MODELS_URL = url + "/v1/models"
store = AccountStore(home)
account = AccountId("anthropic", "work")
credentials = AccountCredentials(store, account, AnthropicCredentialDriver(token_url=url + "/token"))

route = store.catalog_route(account)

async def main():
    async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
        cached = await model_fetch.refresh_listing(store, credentials, client, route)
    print(json.dumps(None if cached is None else sorted(m.id for m in cached.models)))

asyncio.run(main())
"""


@pytest.mark.platform
def test_401_refreshes_once_through_owner(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    lock = threading.Lock()
    first_get = threading.Event()
    release = threading.Event()
    counts = {"token": 0, "rejected": 0, "listed": 0}

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _reply(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                counts["token"] += 1
            self._reply(200, json.dumps({
                "access_token": "access-fixture-1", "refresh_token": "refresh-fixture-1", "expires_in": 3600,
            }).encode())

        def do_GET(self) -> None:
            if self.headers.get("Authorization") == "Bearer access-fixture-0":
                with lock:
                    counts["rejected"] += 1
                first_get.set()
                # hold the lock owner until the other process has given up on models.lock
                release.wait(WAIT)
                self._reply(401, b'{"type":"error","error":{"type":"authentication_error"}}')
                return
            with lock:
                counts["listed"] += 1
            self._reply(200, b'{"data":[{"id":"claude-a"}],"has_more":false}')

    _, route = logged_in(home, CLAUDE)
    with LoopbackHTTPServer(("127.0.0.1", 0), Server) as server, ExitStack() as stack:
        url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join, hang_guard())
        stack.callback(server.shutdown)
        stack.callback(release.set)
        children = []
        for _ in range(2):
            child = subprocess.Popen(
                (sys.executable, "-c", _REFRESH_CHILD, str(home), url),
                cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env={"HOME": str(home), "ZETA_HOME": str(home), "CLAUDE_CONFIG_DIR": str(tmp_path / "c")},
            )
            stack.callback(lambda c=child: c.poll() is None and c.kill())
            children.append(child)
        first_exit = threading.Event()
        for child in children:
            threading.Thread(target=lambda c=child: (c.wait(timeout=WAIT), first_exit.set()), daemon=True).start()
        assert first_get.wait(WAIT), "no process sent the listing request"
        assert first_exit.wait(WAIT), "the second process did not give up on models.lock"
        release.set()
        outputs = [child.communicate(timeout=WAIT) for child in children]
    results = sorted((json.loads(out) for out, _ in outputs), key=lambda r: r is not None)
    assert [child.returncode for child in children] == [0, 0], [err for _, err in outputs]
    assert results == [None, ["claude-a"]], "one process fetched; the other skipped the held try-lock"
    assert counts == {"token": 1, "rejected": 1, "listed": 1}
    stored = read_cached_listing(AccountStore(home), route)
    assert stored is not None and [m.id for m in stored.models] == ["claude-a"]


@pytest.mark.asyncio
async def test_login_replaced_mid_fetch_discards_result(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path, CODEX)
    relogin = named_account_credentials(tmp_path, "codex", "work1")

    async def handler(request: httpx.Request) -> httpx.Response:
        del request
        await asyncio.to_thread(relogin.save, OAuthTokens(codex_jwt("acct-1"), "refresh-fixture-1", 4_000_000_000))
        return httpx.Response(200, json=codex_body("gpt-a"))

    assert await fetch(store, route, handler) is None
    assert store.catalog_route(CODEX) != route
    assert read_cached_listing(store, route) is None
    assert not (tmp_path / "accounts" / "codex" / "work1" / "models.json").exists()
    assert not catalog._LISTINGS, "nothing is published for the replaced login"


@pytest.mark.asyncio
async def test_no_token_in_cache_or_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    token = codex_jwt("acct-secret-marker")
    store, route = logged_in(tmp_path, CODEX, token)
    caplog.set_level(logging.DEBUG)

    def ok(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {token}"
        return httpx.Response(200, json=codex_body("gpt-a"), headers={"etag": 'W/"t"'})

    def rejected(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth/token"):
            return httpx.Response(400, json={"error": "invalid_grant", "echo": token})
        return httpx.Response(401, json={"echo": token}, headers={"www-authenticate": token})

    assert await fetch(store, route, ok) is not None
    failed = await fetch(store, route, rejected, min_age=0.0)
    assert failed is not None and failed.attempt is not None and failed.attempt.error == "auth_failed"
    stored = (tmp_path / "accounts" / "codex" / "work1" / "models.json").read_bytes()
    assert token.encode() not in stored and b"acct-secret-marker" not in stored
    logged = "\n".join(f"{record.getMessage()} {record.args!r} {record.exc_text}" for record in caplog.records)
    assert "model listing fetch failed: auth_failed" in logged
    assert token not in logged and "acct-secret-marker" not in logged


@pytest.mark.asyncio
async def test_refresher_runs_off_loop_and_stops_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeta.accounts.home import AccountHomes
    from zeta.accounts.refresher import STOP_WAIT_SECONDS

    logged_in(tmp_path, CODEX)
    started = threading.Event()
    loop_threads: list[bool] = []
    main_loop = asyncio.get_running_loop()

    async def stalled(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        del self
        assert request.url.path == "/backend-api/codex/models"
        loop_threads.append(asyncio.get_running_loop() is main_loop)
        started.set()
        # only the root's stop ends this request
        await await_or_fail(asyncio.Event().wait(), timeout=60, what="root stop to cancel the request")
        raise AssertionError("unreachable")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", stalled)
    homes = AccountHomes()
    home = await asyncio.to_thread(homes.open, tmp_path)
    try:
        home.start_refresh()
        assert await await_or_fail(asyncio.to_thread(started.wait, WAIT), what="listing request at start")
        assert loop_threads == [False], "the fetch runs on the refresher's own loop"
        assert await await_or_fail(asyncio.to_thread(lambda: True), what="root loop work during a stalled fetch")
        assert not loop_threads[1:], "the stalled fetch is still the only request"
    finally:
        began = time.monotonic()
        await await_or_fail(homes.close(), what="account homes close")
    # test-contract: latency stop() and join() are bounded by STOP_WAIT_SECONDS
    assert time.monotonic() - began < STOP_WAIT_SECONDS + 1.0
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "model listing refresher"]
    assert not (tmp_path / "accounts" / "codex" / "work1" / "models.json").exists(), "a canceled fetch writes nothing"
