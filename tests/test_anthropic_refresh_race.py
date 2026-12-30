"""Cross-process coverage for Anthropic Messages OAuth recovery."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import httpx
import pytest

from tests.support.completion import completion_control
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import hang_guard
from zeta.accounts import AccountCredentials, AccountId, AccountStore
from zeta.oauth import OAuthTokens
from zeta.protocol.types import StreamEventType
from zeta.providers.anthropic import (
    AnthropicAuthError,
    AnthropicBackend,
    AnthropicCredentialDriver,
)

WAIT = hang_guard(20)
SSE = b'''data: {"type":"message_start","message":{"id":"msg-test","model":"claude-test","role":"assistant","usage":{"input_tokens":1}}}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

data: {"type":"message_stop"}

'''


def _credentials(home: Path, url: str) -> AccountCredentials:
    return AccountCredentials(
        AccountStore(home), AccountId("anthropic", "default"),
        AnthropicCredentialDriver(token_url=f"{url}/token"),
    )


async def _complete(home: Path, url: str, worker: str, registered_only: bool) -> bool:
    # Guard the editable import in each spawned interpreter, too.
    import zeta

    if not Path(zeta.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        return False
    async with httpx.AsyncClient(trust_env=False, timeout=WAIT + 5) as client:
        backend = AnthropicBackend(
            client=client, token_store=_credentials(home, url),
            base_url=f"{url}/{worker}", registered_account_only=registered_only,
        )
        try:
            events = [
                event async for event in backend.complete([], [], control=completion_control())
            ]
            return any(event.type is StreamEventType.MESSAGE_END for event in events)
        finally:
            await backend.aclose()


def _reap(child: subprocess.Popen) -> None:
    if child.poll() is None:
        child.kill()
    child.wait(timeout=hang_guard())


@pytest.mark.platform
@pytest.mark.parametrize("registered_only", [False, True], ids=["normal", "registered-only"])
def test_concurrent_processes_reuse_refresh_after_late_401(
    tmp_path: Path, registered_only: bool,
) -> None:
    home = tmp_path / "home"
    claude = tmp_path / "claude"
    home.mkdir(mode=0o700)
    claude.mkdir(mode=0o700)
    initial_requests = threading.Barrier(2, timeout=WAIT)
    release_late_401 = threading.Event()
    counts_lock = threading.Lock()
    attempts: dict[str, list[int]] = {"/first": [], "/late": []}
    rotations = 0
    generation = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _reply(self, status: int, body: bytes, mime: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            nonlocal rotations, generation
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/token":
                with counts_lock:
                    rotations += 1
                    if json.loads(body)["refresh_token"] != f"refresh-fixture-{generation}":
                        self._reply(400, b'{"error":"invalid_grant"}')
                        return
                    generation += 1
                    reply = json.dumps({
                        "access_token": f"access-fixture-{generation}",
                        "refresh_token": f"refresh-fixture-{generation}",
                        "expires_in": 3600,
                    }).encode()
                self._reply(200, reply)
                return
            with counts_lock:
                bearer = self.headers.get("Authorization")
                if bearer == "Bearer access-fixture-0":
                    sent_generation = 0
                elif bearer == f"Bearer access-fixture-{generation}" and generation > 0:
                    sent_generation = generation
                else:
                    self._reply(403, b"{}")
                    return
                attempts[self.path].append(sent_generation)
            if sent_generation == 0:
                initial_requests.wait(timeout=WAIT)
                if self.path == "/late" and not release_late_401.wait(WAIT):
                    self._reply(500, b"{}")
                    return
                self._reply(401, b'{"type":"error","error":{"type":"authentication_error"}}')
            else:
                self._reply(200, SSE, "text/event-stream")

    with LoopbackHTTPServer(("127.0.0.1", 0), Handler) as server, ExitStack() as workers:
        url = f"http://127.0.0.1:{server.server_port}"
        _credentials(home, url).save(OAuthTokens("access-fixture-0", "refresh-fixture-0", 4_000_000_000))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            children = []
            for worker in ("first", "late"):
                child = subprocess.Popen(
                    [sys.executable, "-m", "tests.test_anthropic_refresh_race",
                     str(home), url, worker, str(int(registered_only))],
                    cwd=Path(__file__).resolve().parents[1],
                    env={"HOME": str(home), "ZETA_HOME": str(home), "CLAUDE_CONFIG_DIR": str(claude)},
                )
                workers.callback(_reap, child)
                children.append(child)
            assert children[0].wait(timeout=WAIT) == 0, "first process did not complete its replay"
            release_late_401.set()
            assert children[1].wait(timeout=WAIT) == 0, "late process did not complete its replay"
            assert rotations == 1, "late 401 must reuse the published access instead of rotating again"
            assert attempts == {"/first": [0, 1], "/late": [0, 1]}
        finally:
            release_late_401.set()
            initial_requests.abort()
            server.shutdown()
            thread.join(timeout=hang_guard())


@pytest.mark.asyncio
async def test_late_401_rotates_expired_replacement_and_stops_after_replay(tmp_path: Path) -> None:
    url = "http://127.0.0.1"
    credentials = _credentials(tmp_path / "home", url)
    await asyncio.to_thread(credentials.save, OAuthTokens("first-fixture", "first-refresh", 4_000_000_000))
    calls: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/token":
            assert json.loads(request.content)["refresh_token"] == "expired-refresh"
            return httpx.Response(200, json={"access_token": "replay-fixture", "expires_in": 3600})
        if calls == ["/messages"]:
            assert request.headers["Authorization"] == "Bearer first-fixture"
            await asyncio.to_thread(credentials.save, OAuthTokens("expired-fixture", "expired-refresh", 1))
        else:
            assert request.headers["Authorization"] == "Bearer replay-fixture"
        return httpx.Response(401, json={"error": {"message": "synthetic rejection"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False) as client:
        backend = AnthropicBackend(client=client, token_store=credentials, base_url=f"{url}/messages")
        try:
            with pytest.raises(AnthropicAuthError, match="authentication failed after token refresh"):
                await anext(backend.complete([], [], control=completion_control()))
        finally:
            await backend.aclose()
    assert calls == ["/messages", "/token", "/messages"]


@pytest.mark.asyncio
async def test_401_before_messages_bearer_preserves_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "http://127.0.0.1"
    credentials = _credentials(tmp_path / "home", url)
    original = AnthropicAuthError("synthetic access failure", status_code=401)

    async def unavailable(_client: httpx.AsyncClient) -> str:
        raise original

    def unexpected_request(_request: httpx.Request) -> httpx.Response:
        pytest.fail("a 401 before sending a bearer must not make a request")

    monkeypatch.setattr(credentials, "access_token", unavailable)
    async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected_request), trust_env=False) as client:
        backend = AnthropicBackend(client=client, token_store=credentials, base_url=f"{url}/messages")
        try:
            with pytest.raises(AnthropicAuthError) as error:
                await anext(backend.complete([], [], control=completion_control()))
        finally:
            await backend.aclose()
    assert error.value is original


if __name__ == "__main__":
    _, home_arg, url_arg, worker_arg, registered_arg = sys.argv
    try:
        succeeded = asyncio.run(_complete(Path(home_arg), url_arg, worker_arg, registered_arg == "1"))
    except Exception as exc:  # noqa: BLE001 - report only the outcome, never credentials
        print(type(exc).__name__, file=sys.stderr)
        succeeded = False
    sys.exit(0 if succeeded else 1)
