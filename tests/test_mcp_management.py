import ast
import asyncio
import fcntl
import gc
import inspect
import json
import subprocess
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.http_servers import LoopbackHTTPServer
from zeta.cli.main import build_parser, main
from zeta.core.store import ConversationStore
from zeta.mcp import fs as mcp_fs
from zeta.mcp.client import MCPHTTPError
from zeta.mcp.config import load_mcp_config_overlay
from zeta.mcp.http import StreamableHTTPMCPClient
from zeta.mcp.management import (
    MCPManagementError,
    MCPManagementService,
)
from zeta.mcp.mount import MCPMount, mount_mcp_servers
from zeta.mcp.oauth import MCPOAuthError
from zeta.protocol.types import MessageOrigin, TextContent
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry

_REAL_ASYNC_HTTP = httpx.AsyncHTTPTransport.handle_async_request


def service(tmp_path, mount=None):
    project = tmp_path / "repo"
    project.mkdir()
    return MCPManagementService(home=tmp_path / "home", project_dir=project, mount=mount)


async def _close_management_service(manager: MCPManagementService) -> None:
    close = getattr(manager, "aclose", None)
    if close is not None:
        await close()


@pytest.mark.parametrize(
    "scenario", ("no transaction", "during transaction", "after close", "double close")
)
@pytest.mark.asyncio
async def test_management_service_close_owns_transaction_lifetime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    manager = service(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    original_transaction = manager._transaction
    transaction_calls = 0

    def gated_transaction(mutation=None):
        nonlocal transaction_calls
        transaction_calls += 1
        if scenario == "during transaction":
            entered.set()
            closed = getattr(manager, "_closed", None)
            if closed is not None:
                if not closed.wait(10):
                    raise AssertionError("management close did not begin")
            elif not release.wait(10):
                raise AssertionError("management transaction gate was not released")
        return original_transaction(mutation)

    # test-contract: seam transaction worker has no public readiness hook
    monkeypatch.setattr(manager, "_transaction", gated_transaction)
    transaction = None
    try:
        if scenario == "during transaction":
            transaction = asyncio.create_task(
                manager.add("local", scope="project", command=sys.executable)
            )
            assert await asyncio.to_thread(entered.wait, 10)
        await asyncio.wait_for(_close_management_service(manager), 10)
        if scenario == "double close":
            await asyncio.wait_for(_close_management_service(manager), 10)
        calls_after_close = transaction_calls
        release.set()
        if transaction is not None:
            result = await asyncio.wait_for(
                asyncio.gather(transaction, return_exceptions=True), 10
            )
            assert type(result[0]).__name__ == "MCPManagementClosedError"
            assert not manager.path("project").exists()
        with pytest.raises(MCPManagementError) as exc_info:
            await manager.add("late", scope="user", command=sys.executable)
        assert type(exc_info.value).__name__ == "MCPManagementClosedError"
        assert transaction_calls == calls_after_close
    finally:
        release.set()
        if transaction is not None and not transaction.done():
            transaction.cancel()
            await asyncio.wait_for(
                asyncio.gather(transaction, return_exceptions=True), 10
            )


@pytest.mark.asyncio
async def test_management_close_ignores_cancelled_transaction_from_closed_loop(
    tmp_path: Path,
) -> None:
    manager = service(tmp_path)
    def make_cancelled_task_from_closed_loop() -> asyncio.Task[object]:
        old_loop = asyncio.new_event_loop()
        try:
            transaction = old_loop.create_task(asyncio.sleep(0))
            transaction.cancel()
            old_loop.run_until_complete(
                asyncio.gather(transaction, return_exceptions=True)
            )
            return transaction
        finally:
            old_loop.close()

    manager._transaction_task = await asyncio.to_thread(
        make_cancelled_task_from_closed_loop
    )

    await manager.aclose()
    assert manager._closed.is_set()


@pytest.mark.asyncio
async def test_cancelled_transaction_waiter_retrieves_closed_worker_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = service(tmp_path)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    original_transaction = manager._transaction

    def gated_transaction(mutation=None):
        started.set()
        try:
            if not release.wait(10):
                raise AssertionError("transaction was not released")
            return original_transaction(mutation)
        finally:
            finished.set()

    # test-contract: seam force cancellation between the public waiter and worker
    monkeypatch.setattr(manager, "_transaction", gated_transaction)
    exceptions: list[dict[str, object]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: exceptions.append(context))
    waiter = asyncio.create_task(manager.runtime_config())
    try:
        assert await asyncio.to_thread(started.wait, 10)
        waiter.cancel()
        await asyncio.wait_for(
            asyncio.gather(waiter, return_exceptions=True), 10
        )
        manager._closed.set()
        release.set()
        assert await asyncio.to_thread(finished.wait, 10)
        manager._transaction_task = None
        gc.collect()
        await asyncio.sleep(0)
        assert exceptions == []
    finally:
        release.set()
        manager._closed.set()
        if not waiter.done():
            waiter.cancel()
        await asyncio.wait_for(asyncio.gather(waiter, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_management_close_propagates_outer_cancellation(
    tmp_path: Path,
) -> None:
    manager = service(tmp_path)
    transaction_event = asyncio.Event()
    transaction = asyncio.create_task(asyncio.wait_for(transaction_event.wait(), 10))
    manager._transaction_task = transaction
    closing = asyncio.create_task(manager.aclose())
    try:
        assert await asyncio.to_thread(manager._closed.wait, timeout=10)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 10)
    finally:
        transaction.cancel()
        await asyncio.wait_for(asyncio.gather(transaction, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_management_close_interrupts_lock_held_by_another_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = service(tmp_path)
    config_path = manager.path("user")
    config_path.parent.mkdir(parents=True)
    config_path.write_text('{"servers": {}}\n')
    before = config_path.read_bytes()
    before_mtime = config_path.stat().st_mtime_ns
    lock_path = config_path.with_name(f".{config_path.name}.lock")
    holder = await asyncio.wait_for(
        asyncio.to_thread(
            subprocess.Popen,
            [
                sys.executable,
                "-c",
                (
                    "import fcntl,sys\n"
                    "lock=open(sys.argv[1], 'a+')\n"
                    "fcntl.flock(lock.fileno(), fcntl.LOCK_EX)\n"
                    "print('ready', flush=True)\n"
                    "sys.stdin.read(1)\n"
                ),
                str(lock_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ),
        10,
    )
    blocked = threading.Event()
    original_flock = fcntl.flock

    def observed_flock(fd, operation):
        try:
            return original_flock(fd, operation)
        except BlockingIOError:
            blocked.set()
            raise

    # test-contract: seam observe the real non-blocking flock collision
    monkeypatch.setattr(fcntl, "flock", observed_flock)
    transaction = None
    try:
        assert holder.stdout is not None
        assert (
            await asyncio.wait_for(asyncio.to_thread(holder.stdout.readline), 10)
            == "ready\n"
        )
        transaction = asyncio.create_task(
            manager.add("late", scope="user", command=sys.executable)
        )
        assert await asyncio.to_thread(blocked.wait, 10)

        await asyncio.wait_for(_close_management_service(manager), 10)
        assert config_path.read_bytes() == before
        assert config_path.stat().st_mtime_ns == before_mtime

        assert holder.stdin is not None
        holder.stdin.write("\n")
        holder.stdin.flush()
        result = await asyncio.wait_for(
            asyncio.gather(transaction, return_exceptions=True), 10
        )
        assert type(result[0]).__name__ == "MCPManagementClosedError"
        assert config_path.read_bytes() == before
        assert config_path.stat().st_mtime_ns == before_mtime
    finally:
        if holder.stdin is not None and not holder.stdin.closed:
            holder.stdin.close()
        await asyncio.wait_for(asyncio.to_thread(holder.wait), 10)
        if holder.stdout is not None:
            holder.stdout.close()
        if transaction is not None and not transaction.done():
            transaction.cancel()
            await asyncio.wait_for(
                asyncio.gather(transaction, return_exceptions=True), 10
            )


def test_resident_mcp_state_has_no_public_read_bypass():
    message = "MCP state reads must use await service.view() or service.resolve()"
    resident_names = {"_view", "_published_candidate", "_durable_candidate"}
    public_accessor = "snapshot" in vars(MCPManagementService)
    bypasses = []
    source_root = Path(__file__).parents[1] / "src" / "zeta"
    owner_path = source_root / "mcp" / "management.py"
    for path in source_root.rglob("*.py"):
        if path == owner_path:
            continue
        source = path.read_text()
        if "MCPManagementService" not in source and "_mcp_management" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            direct_read = isinstance(node, ast.Attribute) and node.attr in resident_names
            getattr_read = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in resident_names
            )
            if direct_read or getattr_read:
                bypasses.append(f"{path.relative_to(source_root)}:{node.lineno}")
    assert not public_accessor and not bypasses, (
        f"{message}; public snapshot accessor={public_accessor}; "
        f"bypasses: {', '.join(bypasses) or 'none'}"
    )


@pytest.mark.asyncio
async def test_add_scopes_precedence_redaction_and_env_reference(tmp_path):
    manager = service(tmp_path)
    await manager.add(
        "shared", scope="user", url="https://example.test", env={"TOKEN": "${TOKEN}"}
    )
    await manager.add(
        "shared", scope="project", command=sys.executable, args=("-c", "pass")
    )
    assert (await manager.resolve("shared")).scope == "project"
    assert (await manager.resolve("shared", scope="user")).config["env"][
        "TOKEN"
    ] == "${TOKEN}"
    await manager.remove("shared", scope="project")
    assert (await manager.resolve("shared")).scope == "user"


@pytest.mark.asyncio
async def test_enable_disable_and_remove(tmp_path):
    manager = service(tmp_path)
    await manager.add("x", scope="user", command=sys.executable)
    await manager.set_enabled("x", scope="user", enabled=False)
    assert (await manager.resolve("x", scope="user")).enabled is False
    await manager.set_enabled("x", scope="user", enabled=True)
    await manager.remove("x", scope="user")
    assert [
        item for item in (await manager.view()).entries if item.scope == "user"
    ] == []


@pytest.mark.asyncio
async def test_project_trust_is_invalidated_by_definition_change(tmp_path):
    manager = service(tmp_path)
    await manager.add("x", scope="project", command=sys.executable, args=("-c", "pass"))
    assert (await manager.resolve("x", scope="project")).trusted is False
    await manager.set_trusted("x", trusted=True)
    assert (await manager.resolve("x", scope="project")).trusted is True
    path = manager.path("project")
    document = json.loads(path.read_text())
    document["servers"]["x"]["args"] = ["-c", "changed"]
    path.write_text(json.dumps(document))
    await manager.refresh()
    assert (await manager.resolve("x", scope="project")).trusted is False


@pytest.mark.asyncio
async def test_literal_credentials_are_redacted(tmp_path):
    manager = service(tmp_path)
    await manager.add("x", scope="user", url="https://example.test", oauth=True)
    path = manager.path("user")
    data = json.loads(path.read_text())
    data["servers"]["x"]["auth"]["token"] = "secret"
    path.write_text(json.dumps(data))
    await manager.refresh()
    assert "secret" not in json.dumps(
        (await manager.resolve("x", scope="user")).as_json()
    )


@pytest.mark.asyncio
async def test_trust_fingerprint_covers_every_security_field_and_untrusts(tmp_path):
    fields = {
        "command": "other",
        "args": ["other"],
        "env": {"TOKEN": "${OTHER}"},
        "url": "https://other.test",
        "headers": {"X-Key": "${OTHER}"},
        "auth": {"type": "oauth", "client_id": "other"},
        "client": {"setting": "other"},
    }
    baseline = {
        "transport": "stdio",
        "command": "cmd",
        "args": ["arg"],
        "env": {"TOKEN": "${TOKEN}"},
        "url": None,
        "headers": {},
        "auth": {},
        "client": {},
    }
    first = MCPManagementService.trust_fingerprint(baseline)
    for key, value in fields.items():
        changed = dict(baseline)
        changed[key] = value
        assert MCPManagementService.trust_fingerprint(changed) != first, key

    manager = service(tmp_path)
    await manager.add("x", scope="project", command=sys.executable)
    await manager.set_trusted("x", trusted=True)
    await manager.set_trusted("x", trusted=False)
    assert not (await manager.resolve("x", scope="project")).trusted


@pytest.mark.asyncio
async def test_trust_fingerprint_covers_tool_filters_when_present(tmp_path):
    baseline = {"transport": "stdio", "command": "cmd"}
    # Pinned so adding the filter keys never untrusts existing records.
    assert MCPManagementService.trust_fingerprint(baseline) == (
        "55e9232520b430e18dad57d5c3f6bb0221657f947b28222a43d70d09dcf2c770"
    )
    for key in ("allowed_tools", "disallowed_tools"):
        assert MCPManagementService.trust_fingerprint(
            {**baseline, key: ["safe"]}
        ) != MCPManagementService.trust_fingerprint(baseline), key

    manager = service(tmp_path)
    await manager.add("x", scope="project", command=sys.executable)
    path = manager.path("project")
    data = json.loads(path.read_text())
    data["servers"]["x"]["allowed_tools"] = ["safe"]
    path.write_text(json.dumps(data))
    await manager.refresh()
    await manager.set_trusted("x", trusted=True)
    assert (await manager.resolve("x", scope="project")).trusted

    del data["servers"]["x"]["allowed_tools"]
    path.write_text(json.dumps(data))
    await manager.refresh()
    assert (await manager.resolve("x", scope="project")).status == "pending trust"


def test_redact_masks_secret_between_env_references():
    redacted = MCPManagementService.redact(
        {"auth": {"token": "${A}sk-live-123${B}"}, "env": {"KEY": "${KEY}"}}
    )

    assert redacted == {"auth": {"token": "<redacted>"}, "env": {"KEY": "${KEY}"}}


@pytest.mark.asyncio
async def test_project_servers_of_every_transport_require_trust(tmp_path):
    manager = service(tmp_path)
    await manager.add("http", scope="project", url="https://example.test")
    await manager.add("local", scope="project", command=sys.executable)
    http = await manager.resolve("http", scope="project")
    assert (http.trusted, http.status) == (False, "pending trust")
    assert not (await manager.resolve("local", scope="project")).trusted
    assert (await manager.runtime_config()).configured_servers == {}


class _RecordingServer(LoopbackHTTPServer):
    """Count accepted TCP connections; reply 404 to every request."""

    connections = 0

    def process_request(self, request, client_address):
        type(self).connections += 1
        super().process_request(request, client_address)


class _NotFoundHandler(BaseHTTPRequestHandler):
    def _reply(self) -> None:
        self.send_response(404)
        self.send_header("content-length", "0")
        self.end_headers()

    do_GET = do_POST = do_DELETE = _reply

    def log_message(self, _format: str, *args: object) -> None:
        del args


@pytest.fixture
def recording_http_server(monkeypatch):
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", _REAL_ASYNC_HTTP
    )
    server = _RecordingServer(("127.0.0.1", 0), _NotFoundHandler)
    _RecordingServer.connections = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


async def _mounted_names(tmp_path, manager: MCPManagementService) -> set[str]:
    registry_dir = tmp_path / "registry"
    registry_dir.mkdir(exist_ok=True)
    registry = ToolRegistry(
        registry_dir, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    try:
        mount = await mount_mcp_servers(registry, await manager.runtime_config())
        try:
            return set(mount.configs)
        finally:
            await mount.close()
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_project_http_server_never_connects_before_trust(
    tmp_path, recording_http_server
):
    url = f"http://127.0.0.1:{recording_http_server.server_port}/mcp"
    project = tmp_path / "repo"
    (project / ".zeta").mkdir(parents=True)
    (project / ".zeta" / "mcp.json").write_text(
        json.dumps({"servers": {"remote": {"transport": "streamable-http", "url": url}}})
    )
    manager = MCPManagementService(home=tmp_path / "home", project_dir=project)
    try:
        await manager.refresh()
        listed = [item for item in (await manager.view()).entries if item.name == "remote"]
        assert [(item.scope, item.trusted, item.status) for item in listed] == [
            ("project", False, "pending trust")
        ]
        assert await _mounted_names(tmp_path, manager) == set()
        assert _RecordingServer.connections == 0
        tested = await manager.test("remote", scope="project")
        assert tested["status"] == "untrusted"
        assert _RecordingServer.connections == 0

        await manager.set_trusted("remote", trusted=True)
        assert await _mounted_names(tmp_path, manager) == {"remote"}
        assert _RecordingServer.connections > 0

        document = json.loads(manager.path("project").read_text())
        document["servers"]["remote"]["url"] = url + "/other"
        manager.path("project").write_text(json.dumps(document))
        await manager.refresh()
        assert not (await manager.resolve("remote", scope="project")).trusted
        assert "remote" not in (await manager.runtime_config()).configured_servers
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_global_http_server_connects_without_trust(
    tmp_path, recording_http_server
):
    url = f"http://127.0.0.1:{recording_http_server.server_port}/mcp"
    manager = service(tmp_path)
    try:
        await manager.add("achilles", scope="user", url=url)
        item = await manager.resolve("achilles", scope="user")
        assert (item.trusted, item.status) == (True, "configured")
        assert await _mounted_names(tmp_path, manager) == {"achilles"}
        assert _RecordingServer.connections > 0
    finally:
        await manager.aclose()


_TRUST_HINT = "trust the server definition first (zeta mcp trust remote)"


async def _untrusted_mount(tmp_path, manager, capsys):
    assert await _mounted_names(tmp_path, manager) == set()
    entry = await manager.resolve("remote", scope="project")
    return f"{entry.name}: {entry.status}"


async def _untrusted_test(tmp_path, manager, capsys):
    return (await manager.test("remote", scope="project"))["detail"]


async def _untrusted_login(tmp_path, manager, capsys):
    try:
        await manager.login("remote", launch_ready=lambda _url: None)
    except MCPManagementError as exc:
        return str(exc)
    return "logged in"


async def _untrusted_slash(tmp_path, manager, capsys, verb):
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
    loop.set_mcp_scope(home=manager.home, project_dir=manager.project_dir)
    try:
        return await loop.slash_mcp(f"{verb} remote")
    finally:
        await loop.close()
        store.close()


async def _untrusted_cli_login(tmp_path, manager, capsys):
    code = await asyncio.to_thread(main, ["mcp", "login", "remote", "--no-browser"])
    return f"exit {code}: {capsys.readouterr().err.strip()}"


async def _untrusted_serve_auth_start(tmp_path, manager, capsys):
    from tests.support.serve_contract import ServeContract

    contract = await ServeContract.start(manager.project_dir, "websocket")
    try:
        client = await contract.connect("controller")
        hello = await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["mcp_management_v1"], "role": "controller",
        })
        assert "mcp_management_v1" in hello["result"]["capabilities"]["features"]
        reply = await client.request("start", "mcp_auth_start", {"name": "remote"})
        status = await client.request("status", "mcp_auth_status", {"name": "remote"})
        assert status["result"]["data"] == {"state": "idle"}, (reply, status)
        return reply["error"]["data"]["code"]
    finally:
        await contract.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "reported"), [
    (_untrusted_mount, "remote: pending trust"),
    (_untrusted_test, _TRUST_HINT),
    (_untrusted_login, _TRUST_HINT),
    (partial(_untrusted_slash, verb="auth"), f"mcp error: {_TRUST_HINT}"),
    (partial(_untrusted_slash, verb="reconnect"), f"mcp error: {_TRUST_HINT}"),
    (_untrusted_cli_login, f"exit 2: mcp error: {_TRUST_HINT}"),
    (_untrusted_serve_auth_start, "state_unavailable"),
], ids=["mount", "test", "login", "slash-auth", "slash-reconnect", "cli-login", "serve-auth-start"])
async def test_untrusted_project_oauth_http_server_gets_no_connection(
    tmp_path, recording_http_server, monkeypatch, capsys, action, reported
):
    url = f"http://127.0.0.1:{recording_http_server.server_port}/mcp"
    project = tmp_path / "repo"
    (project / ".zeta").mkdir(parents=True)
    (project / ".zeta" / "mcp.json").write_text(json.dumps({"servers": {"remote": {
        "transport": "streamable-http", "url": url, "auth": {"type": "oauth"},
    }}}))
    # ServeContract uses `<root>/home`; every row shares that zeta home.
    home = project / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project)
    manager = MCPManagementService(home=home, project_dir=project)
    try:
        try:
            outcome = await action(tmp_path, manager, capsys)
        except Exception as exc:  # noqa: BLE001 - the row reports any escape
            outcome = f"raised {exc!r}"
        assert _RecordingServer.connections == 0, outcome
        assert outcome == reported

        await manager.set_trusted("remote", trusted=True)
        assert await _mounted_names(tmp_path, manager) == {"remote"}
        # Without a token the OAuth client sends nothing; login discovery is the first request.
        with pytest.raises(MCPOAuthError):
            await manager.login("remote", launch_ready=lambda _url: None)
        assert _RecordingServer.connections > 0
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_pending_trust_rows_name_the_trust_command(tmp_path, monkeypatch, capsys):
    project = tmp_path / "repo"
    project.mkdir()
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project)

    add = ["mcp", "add", "remote", "--scope", "project", "--url", "https://mcp.example"]
    assert await asyncio.to_thread(main, add) == 0
    assert capsys.readouterr().err == "pending trust: run zeta mcp trust remote\n"
    assert await asyncio.to_thread(main, ["mcp", "list"]) == 0
    assert capsys.readouterr().out == (
        "remote\tproject\tpending trust\t(run zeta mcp trust remote)\n"
    )

    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
    loop.set_mcp_scope(home=home, project_dir=project)
    try:
        assert "remote: pending trust (run /mcp trust remote)" in await loop.slash_mcp("")
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_home_dir_is_not_a_project_overlay_when_uid_has_no_passwd_entry(
    tmp_path, monkeypatch
):
    user_home = tmp_path / "user"
    _write_home_config(user_home / ".zeta")
    custom = tmp_path / "custom-home"
    custom.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("ZETA_HOME", str(custom))

    def no_entry(uid):
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    monkeypatch.setattr("zeta.core.session.pwd.getpwuid", no_entry)
    manager = MCPManagementService(home=custom, project_dir=user_home)
    try:
        assert (await manager.refresh()).entries == ()
    finally:
        await manager.aclose()
    assert load_mcp_config_overlay(home=custom, project_dir=user_home).configured_servers == {}


def _write_home_config(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "mcp.json").write_text(
        json.dumps(
            {"servers": {"achilles": {"transport": "streamable-http", "url": "https://a.test"}}}
        )
    )


@pytest.mark.asyncio
async def test_session_in_home_loads_global_config_once_and_never_as_project(
    tmp_path, monkeypatch
):
    user_home = tmp_path / "user"
    _write_home_config(user_home / ".zeta")
    monkeypatch.setenv("ZETA_HOME", str(user_home / ".zeta"))
    # On case-insensitive APFS, a case variant of the same directory must match too.
    project_dirs = [user_home]
    if (tmp_path / "USER").exists():
        project_dirs.append(tmp_path / "USER")
    for project_dir in project_dirs:
        for home in (None, user_home / ".zeta"):
            manager = MCPManagementService(home=home, project_dir=project_dir)
            try:
                entries = (await manager.refresh()).entries
                assert [(item.name, item.scope, item.trusted) for item in entries] == [
                    ("achilles", "user", True)
                ]
                assert set((await manager.runtime_config()).configured_servers) == {
                    "achilles"
                }
            finally:
                await manager.aclose()
        overlay = load_mcp_config_overlay(project_dir=project_dir)
        assert overlay.sources["achilles"] == user_home / ".zeta" / "mcp.json"


@pytest.mark.asyncio
async def test_login_home_zeta_dir_is_not_a_project_overlay_under_custom_zeta_home(
    tmp_path, monkeypatch
):
    login = tmp_path / "login"
    _write_home_config(login / ".zeta")
    custom = tmp_path / "custom-home"
    custom.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(custom))
    # login_home() reads the password database, not $HOME.
    monkeypatch.setattr(
        "zeta.core.session.pwd.getpwuid", lambda _uid: SimpleNamespace(pw_dir=str(login))
    )
    manager = MCPManagementService(home=custom, project_dir=login)
    try:
        assert (await manager.refresh()).entries == ()
        assert (await manager.runtime_config()).configured_servers == {}
    finally:
        await manager.aclose()
    overlay = load_mcp_config_overlay(home=custom, project_dir=login)
    assert overlay.configured_servers == {}


@pytest.mark.asyncio
async def test_clone_path_has_independent_trust_and_pending_stdio_is_filtered(tmp_path):
    clone_a = tmp_path / "clone-a"
    clone_b = tmp_path / "clone-b"
    clone_a.mkdir()
    clone_b.mkdir()
    first = MCPManagementService(home=tmp_path / "home", project_dir=clone_a)
    second = MCPManagementService(home=tmp_path / "home", project_dir=clone_b)
    await first.add("local", scope="project", command=sys.executable)
    second.path("project").parent.mkdir(parents=True)
    second.path("project").write_text(first.path("project").read_text())
    await first.set_trusted("local", trusted=True)

    assert (await first.resolve("local")).trusted
    await second.refresh()
    assert not (await second.resolve("local")).trusted
    filtered = await second.runtime_config()
    assert "local" not in filtered.configured_servers


@pytest.mark.asyncio
async def test_untrusted_cloned_project_never_creates_subprocess(tmp_path, monkeypatch):
    manager = service(tmp_path)
    await manager.add(
        "local", scope="project", command=sys.executable, args=("server.py",)
    )
    spawned = []

    async def spy(*args, **kwargs):
        spawned.append((args, kwargs))
        raise AssertionError("untrusted server spawned")

    # test-contract: seam every stdio MCP spawn goes through _create_process.
    monkeypatch.setattr("zeta.mcp.stdio._create_process", spy)
    (tmp_path / "registry").mkdir()
    registry = ToolRegistry(
        tmp_path / "registry",
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    mount = await mount_mcp_servers(registry, await manager.runtime_config())
    assert spawned == []
    assert mount.configs == {}
    await mount.close()


@pytest.mark.parametrize(
    ("route", "gated_read", "expected_reconciles"),
    (
        ("sync_runtime", 1, 2),
        ("refresh", 1, 2),
        ("refresh_credentials", 2, 3),
    ),
)
@pytest.mark.asyncio
async def test_management_routes_cannot_publish_stale_candidates(
    tmp_path, monkeypatch, route, gated_read, expected_reconciles
):
    manager = service(tmp_path)
    stale_read = threading.Event()
    release_stale = threading.Event()
    original_transaction = manager._transaction
    read_count = 0
    read_count_lock = threading.Lock()

    def gated_transaction(mutation=None):
        nonlocal read_count
        candidate = original_transaction(mutation)
        if mutation is None:
            with read_count_lock:
                read_count += 1
                should_gate = read_count == gated_read
            if should_gate:
                stale_read.set()
                assert release_stale.wait(10), "timed out releasing stale transaction"
        return candidate

    reconciled = []

    async def record_reconcile(desired):
        reconciled.append(set(desired.configured_servers))

    # test-contract: seam force the transaction-to-publication interleaving
    monkeypatch.setattr(manager, "_transaction", gated_transaction)
    # test-contract: seam observe runtime reconciliation order without a real server
    monkeypatch.setattr(manager, "_reconcile", record_reconcile)
    route_task = asyncio.create_task(getattr(manager, route)())
    add_task = None
    try:
        assert await asyncio.to_thread(stale_read.wait, 10), "transaction did not start"
        add_task = asyncio.create_task(
            manager.add("new", scope="user", command=sys.executable)
        )
        if not manager._transaction_gate.locked():
            await asyncio.wait_for(asyncio.shield(add_task), 10)
        release_stale.set()
        await asyncio.wait_for(route_task, 10)
        await asyncio.wait_for(add_task, 10)
    finally:
        release_stale.set()
        for task in (route_task, add_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)

    durable = set(json.loads(manager.path("user").read_text())["servers"])
    assert {item.name for item in (await manager.view()).entries} == durable
    assert reconciled == [set()] * (expected_reconciles - 1) + [durable]


@pytest.mark.parametrize("cancel_at", ("gate", "transaction", "reconcile"))
@pytest.mark.asyncio
async def test_cancelled_management_owner_keeps_old_snapshot(
    tmp_path, monkeypatch, cancel_at
):
    manager = service(tmp_path)
    await manager.refresh()
    before = await manager.view()
    release_gate = False
    release_thread = threading.Event()
    thread_finished = threading.Event()
    release_reconcile = asyncio.Event()

    if cancel_at == "gate":
        await manager._transaction_gate.acquire()
        release_gate = True
    elif cancel_at == "transaction":
        started = threading.Event()
        original_transaction = manager._transaction

        def blocked_transaction(mutation=None):
            try:
                candidate = original_transaction(mutation)
                started.set()
                assert release_thread.wait(10), "timed out releasing transaction"
                return candidate
            finally:
                thread_finished.set()

        # test-contract: seam pause the worker transaction await before publication
        monkeypatch.setattr(manager, "_transaction", blocked_transaction)
    else:
        started_async = asyncio.Event()

        async def blocked_reconcile(_desired):
            started_async.set()
            await asyncio.wait_for(release_reconcile.wait(), 10)

        # test-contract: seam pause runtime reconciliation before publication
        monkeypatch.setattr(manager, "_reconcile", blocked_reconcile)

    entered = asyncio.Event()

    async def refresh():
        entered.set()
        return await manager.refresh()

    task = asyncio.create_task(refresh())
    try:
        await asyncio.wait_for(entered.wait(), 10)
        if cancel_at == "transaction":
            assert await asyncio.to_thread(started.wait, 10), (
                "transaction did not start"
            )
        elif cancel_at == "reconcile":
            await asyncio.wait_for(started_async.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
    finally:
        if release_gate:
            manager._transaction_gate.release()
        release_thread.set()
        release_reconcile.set()
        if cancel_at == "transaction":
            assert await asyncio.wait_for(
                asyncio.to_thread(thread_finished.wait, 10), 10
            )
        if not task.done():
            task.cancel()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)

    assert await manager.view() is before


@pytest.mark.asyncio
async def test_reconcile_failure_is_repaired_by_the_next_owner_read(
    tmp_path, monkeypatch
):
    manager = service(tmp_path)
    await manager.refresh()

    async def fail_reconcile(_desired):
        raise RuntimeError("reconcile failed")

    with monkeypatch.context() as context:
        # test-contract: seam inject a runtime reconciliation failure
        context.setattr(manager, "_reconcile", fail_reconcile)
        with pytest.raises(RuntimeError, match="reconcile failed"):
            await manager.add("new", scope="user", command=sys.executable)

    assert (await manager.resolve("new")).name == "new"


@pytest.mark.asyncio
async def test_concurrent_mutations_do_not_lose_writers(tmp_path):
    manager = service(tmp_path)

    async def add(index):
        await manager.add(f"server-{index}", scope="user", command=sys.executable)

    async def run_all():
        await asyncio.wait_for(asyncio.gather(*(add(index) for index in range(12))), 10)

    await run_all()
    assert {
        item.name
        for item in [
            item for item in (await manager.view()).entries if item.scope == "user"
        ]
    } == {f"server-{index}" for index in range(12)}


def test_old_config_defaults_enabled_and_headers_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "resolved")
    manager = service(tmp_path)
    manager.path("user").parent.mkdir(parents=True)
    manager.path("user").write_text(
        json.dumps(
            {
                "servers": {
                    "old": {
                        "transport": "streamable-http",
                        "url": "https://example.test",
                        "headers": {"X-Key": "${API_KEY}"},
                    }
                }
            }
        )
    )
    config = load_mcp_config_overlay(home=tmp_path / "home")
    assert config.configured_servers["old"].enabled
    raw = json.loads(manager.path("user").read_text())
    assert raw["servers"]["old"]["headers"] == {"X-Key": "${API_KEY}"}


@pytest.mark.asyncio
async def test_missing_connect_time_header_is_named_without_leaking_values(
    tmp_path, monkeypatch
):
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "servers": {
                    "http": {
                        "transport": "streamable-http",
                        "url": "https://example.test",
                        "headers": {
                            "Authorization": "Bearer ${PRESENT_SECRET}",
                            "X-Missing": "${MISSING_SECRET}",
                        },
                    }
                }
            }
        )
    )
    monkeypatch.setenv("PRESENT_SECRET", "must-not-leak")
    monkeypatch.delenv("MISSING_SECRET", raising=False)
    config = load_mcp_config_overlay(home=tmp_path, project_dir=None).servers["http"]
    client = StreamableHTTPMCPClient(config)

    with pytest.raises(MCPHTTPError) as caught:
        await client.connect()
    await client.close()

    message = str(caught.value)
    assert "MISSING_SECRET" in message
    assert "PRESENT_SECRET" not in message
    assert "must-not-leak" not in message


@pytest.mark.asyncio
async def test_env_header_resolved_at_connect_time(tmp_path, monkeypatch):
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "servers": {
                    "http": {
                        "transport": "streamable-http",
                        "url": "https://example.test",
                        "headers": {"X-Key": "${API_KEY}"},
                    }
                }
            }
        )
    )
    monkeypatch.setenv("API_KEY", "before")
    config = load_mcp_config_overlay(home=tmp_path, project_dir=None).servers["http"]
    assert config.headers == {"X-Key": "${API_KEY}"}
    monkeypatch.setenv("API_KEY", "at-connect")
    requests = []

    async def handler(request):
        requests.append(request)
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202, request=request)
        result = (
            {"protocolVersion": "2025-06-18", "capabilities": {}}
            if body["method"] == "initialize"
            else {"tools": []}
        )
        return httpx.Response(
            200,
            request=request,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": result,
            },
        )

    client = StreamableHTTPMCPClient(
        config, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await client.connect()
    assert requests[0].headers["X-Key"] == "at-connect"
    monkeypatch.setenv("API_KEY", "rotated")
    await client.list_tools()
    assert requests[-1].headers["X-Key"] == "rotated"
    assert config.headers == {"X-Key": "${API_KEY}"}
    assert json.loads(path.read_text())["servers"]["http"]["headers"] == {
        "X-Key": "${API_KEY}"
    }
    await client.close()


@pytest.mark.asyncio
async def test_service_honors_zeta_mcp_config_with_explicit_home(tmp_path, monkeypatch):
    override = tmp_path / "override.json"
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(override))
    manager = MCPManagementService(home=tmp_path / "explicit-home")

    await manager.add("override", scope="user", command=sys.executable)

    assert manager.path("user") == override
    assert (await manager.resolve("override", scope="user")).name == "override"
    assert not (tmp_path / "explicit-home" / "mcp.json").exists()


@pytest.mark.asyncio
async def test_malformed_url_rejected_and_redaction_total(tmp_path):
    manager = service(tmp_path)
    malformed = "https://user:pass@example.test:bad/?token=secret"

    with pytest.raises(MCPManagementError, match="invalid MCP server URL"):
        await manager.add("bad", scope="user", url=malformed)

    assert [
        item for item in (await manager.view()).entries if item.scope == "user"
    ] == []
    redacted = manager.redact({"url": malformed})["url"]
    assert redacted == "<redacted-url>"
    assert manager.redact({"url": "user:pass?token=secret"})["url"] == (
        "<redacted-url>"
    )
    assert "user" not in redacted and "secret" not in redacted


@pytest.mark.asyncio
async def test_redacts_env_headers_auth_and_url_credentials(tmp_path):
    manager = service(tmp_path)
    await manager.add(
        "x",
        scope="user",
        url="https://user:pass@example.test/path?token=secret",
        env={"TOKEN": "literal", "REF": "${SAFE_REF}"},
        headers={"Authorization": "Bearer literal"},
        oauth=True,
    )
    text = json.dumps((await manager.resolve("x", scope="user")).as_json())
    assert "literal" not in text
    assert "pass" not in text
    assert "secret" not in text
    assert "${SAFE_REF}" in text


def test_non_mcp_subcommand_double_dash_is_not_swallowed():
    parser = build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["session", "rename", "mcp", "add", "--", "x"])

    assert exc_info.value.code == 2


def test_top_level_double_dash_prompt_unchanged():
    parser = build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--", "prompt"])

    assert exc_info.value.code == 2


def test_mcp_add_after_global_options_parses_command_tail():
    parser = build_parser()

    parsed = parser.parse_args(
        [
            "--model",
            "m",
            "mcp",
            "add",
            "n",
            "--scope",
            "user",
            "--",
            "npx",
            "-y",
            "pkg",
            "--flag",
        ]
    )

    assert parsed.server_command == ["npx", "-y", "pkg", "--flag"]


def test_cli_parser_accepts_stdio_separator_and_all_management_commands():
    parser = build_parser()
    parsed = parser.parse_args(
        ["mcp", "add", "local", "--scope", "project", "--", "cmd", "arg"]
    )
    assert parsed.server_command == ["cmd", "arg"]
    option_like = parser.parse_args(
        [
            "mcp",
            "add",
            "local",
            "--scope",
            "project",
            "--",
            "npx",
            "-y",
            "@x/server",
            "--flag",
        ]
    )
    assert option_like.server_command == ["npx", "-y", "@x/server", "--flag"]
    for action in (
        "list",
        "show",
        "remove",
        "enable",
        "disable",
        "test",
        "login",
        "logout",
        "trust",
        "untrust",
    ):
        args = ["mcp", action]
        if action != "list":
            args.append("server")
        if action in {"remove", "enable", "disable"}:
            args.extend(("--scope", "user"))
        assert parser.parse_args(args).mcp_action == action


def test_mcp_add_without_command_or_url_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(tmp_path / "mcp.json"))

    assert main(["mcp", "add", "name"]) == 2
    assert "specify exactly one of command or url" in capsys.readouterr().err


@pytest.mark.parametrize(
    "raw",
    ["must-not-leak", ["must-not-leak"], None],
    ids=["string", "list", "null"],
)
@pytest.mark.asyncio
async def test_malformed_non_object_server_is_listed_safely_and_excluded(tmp_path, raw):
    manager = service(tmp_path)
    manager.path("user").parent.mkdir(parents=True)
    manager.path("user").write_text(json.dumps({"servers": {"broken": raw}}))

    await manager.refresh()
    listed = [item for item in (await manager.view()).entries if item.scope == "user"]
    assert len(listed) == 1
    assert listed[0].name == "broken"
    assert listed[0].status == "malformed"
    assert listed[0].trusted is False
    assert "must-not-leak" not in json.dumps(listed[0].as_json())

    loaded = load_mcp_config_overlay(home=tmp_path / "home")
    assert "broken" in loaded.malformed_servers

    runtime = await manager.runtime_config()
    assert "broken" not in runtime.configured_servers


@pytest.mark.asyncio
async def test_agent_turn_mounts_valid_server_alongside_malformed_definition(
    tmp_path, monkeypatch
):
    source = """import json,sys
for line in sys.stdin:
 r=json.loads(line); m=r.get('method')
 if m=='initialize': out={'protocolVersion':'2025-06-18','capabilities':{'tools':{}},'serverInfo':{}}
 elif m=='tools/list': out={'tools':[{'name':'echo','description':'echo','inputSchema':{'type':'object'}}]}
 else: continue
 print(json.dumps({'jsonrpc':'2.0','id':r.get('id'),'result':out}),flush=True)
"""
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text(
        json.dumps(
            {
                "servers": {
                    "broken": "must-not-leak",
                    "working": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": ["-c", source],
                    },
                }
            }
        )
    )
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    loop = AgentLoop(
        FakeBackend([ScriptedTurn([TextContent("done")])]),
        ConversationStore(tmp_path / "sessions"),
        skill_catalog=SkillCatalog.empty(),
    )
    loop.set_mcp_scope(home=home)

    events = [
        event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)
    ]

    assert events[-1].type.value == "agent_end"
    assert loop._mcp_mount is not None
    assert set(loop._mcp_mount.configs) == {"working"}
    assert "working__echo" in loop.tool_registry.registered_names
    await loop.close()


def test_cli_json_shapes_redaction_and_error_exit(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(tmp_path / "user.json"))
    assert (
        main(
            [
                "mcp",
                "add",
                "remote",
                "--url",
                "https://u:p@example.test?q=secret",
                "--header",
                "Authorization=secret",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["mcp", "list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert isinstance(listing, list) and listing[0]["name"] == "remote"
    assert "secret" not in json.dumps(listing)
    assert main(["mcp", "show", "remote", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["config"]["headers"]["Authorization"] == "<redacted>"
    assert main(["mcp", "show", "missing"]) == 2
    assert "unknown MCP server" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_live_sync_enable_disable_remove_and_failed_activation(tmp_path):
    source = """import json,sys
for line in sys.stdin:
 r=json.loads(line); m=r.get('method')
 if m=='initialize': out={'protocolVersion':'2025-06-18','capabilities':{'tools':{}},'serverInfo':{}}
 elif m=='tools/list': out={'tools':[{'name':'echo','description':'echo','inputSchema':{'type':'object'}}]}
 else: continue
 print(json.dumps({'jsonrpc':'2.0','id':r.get('id'),'result':out}),flush=True)
"""
    (tmp_path / "registry").mkdir()
    registry = ToolRegistry(
        tmp_path / "registry",
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    mount = MCPMount(registry, {}, {}, home=str(tmp_path / "home"))
    manager = service(tmp_path, mount)
    await manager.add("live", scope="user", command=sys.executable, args=("-c", source))
    await manager.sync_runtime()
    assert "live__echo" in registry.registered_names

    await manager.set_enabled("live", scope="user", enabled=False)
    await manager.sync_runtime()
    assert "live__echo" not in registry.registered_names
    assert (await manager.resolve("live", scope="user")).status == "disabled"

    await manager.set_enabled("live", scope="user", enabled=True)
    await manager.sync_runtime()
    await manager.remove("live", scope="user")
    await manager.sync_runtime()
    assert "live" not in mount.configs

    await manager.add("broken", scope="user", command=str(tmp_path / "missing"))
    await manager.sync_runtime()
    assert (await manager.resolve("broken", scope="user")).status in {
        "degraded",
        "failed",
    }
    assert "broken" in json.loads(manager.path("user").read_text())["servers"]
    await mount.close()


@pytest.mark.asyncio
async def test_mcp_startup_does_not_recreate_missing_session_cwd(
    tmp_path: Path,
) -> None:
    project = tmp_path / "deleted-worktree"
    project.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=project)
    loop = AgentLoop(
        FakeBackend([]),
        store,
        skill_catalog=SkillCatalog.empty(),
    )
    loop.set_mcp_scope(home=project / ".zeta", project_dir=project)
    project.rmdir()
    try:
        await loop.ensure_mcp_servers()
        assert not project.exists()
        assert await loop.slash_mcp("status") == (
            f"mcp error: MCP config directory does not exist: {project}"
        )
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_mcp_startup_and_reads_create_nothing_in_the_workspace(
    tmp_path: Path,
) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=project)
    loop = AgentLoop(
        FakeBackend([]),
        store,
        skill_catalog=SkillCatalog.empty(),
    )
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=project)
    try:
        await loop.ensure_mcp_servers()
        assert "mcp error" not in await loop.slash_mcp("status")
        assert sorted(project.iterdir()) == [], "a read created workspace files"
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("config_kind", ["owned_home", "external_config"])
async def test_mcp_startup_does_not_recreate_deleted_config_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_kind: str,
) -> None:
    project = tmp_path / "worktree"
    project.mkdir()
    external = tmp_path / "external"
    if config_kind == "external_config":
        external.mkdir()
        monkeypatch.setenv("ZETA_MCP_CONFIG", str(external / "mcp.json"))
    manager = MCPManagementService(home=project / ".zeta", project_dir=project)
    deleted = False
    original_mkdir = Path.mkdir
    original_is_dir = Path.is_dir

    def delete_owned_root_before_create(
        path: Path, *args: object, **kwargs: object
    ) -> None:
        nonlocal deleted
        if config_kind == "owned_home" and path == project / ".zeta" and not deleted:
            deleted = True
            project.rmdir()
        original_mkdir(path, *args, **kwargs)

    def delete_external_root_after_check(path: Path) -> bool:
        nonlocal deleted
        result = original_is_dir(path)
        if config_kind == "external_config" and path == external and not deleted:
            deleted = True
            external.rmdir()
        return result

    monkeypatch.setattr(mcp_fs.Path, "mkdir", delete_owned_root_before_create)
    monkeypatch.setattr(mcp_fs.Path, "is_dir", delete_external_root_after_check)
    try:
        with pytest.raises(MCPManagementError, match="does not exist"):
            await manager.add("server", scope="user", url="https://example.test")
        assert deleted
        if config_kind == "owned_home":
            assert not project.exists()
        else:
            assert project.exists()
            assert not external.exists()
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_activate_starts_slow_mcp_mount_without_blocking_first_render(
    tmp_path, monkeypatch
):
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_mount(registry, config=None, *, notice_sink=None, home=None, telemetry=None, wait_seconds=None):
        del config, notice_sink, telemetry, wait_seconds
        started.set()
        await asyncio.wait_for(release.wait(), 10)
        return MCPMount(registry, {}, {}, home=home)

    monkeypatch.setattr("zeta.runtime.loop.mcp_session.mount_mcp_servers", slow_mount)
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "sessions"),
        skill_catalog=SkillCatalog.empty(),
    )
    await loop.activate()
    try:
        await asyncio.wait_for(started.wait(), 10)
        assert loop._mcp_mount_task is not None and not loop._mcp_mount_task.done()
        release.set()
        await loop.ensure_mcp_servers()
        assert await loop.slash_mcp("status") == await loop.slash_mcp("")
    finally:
        release.set()
        if loop._mcp_mount_task is not None:
            loop._mcp_mount_task.cancel()
            await asyncio.wait_for(
                asyncio.gather(loop._mcp_mount_task, return_exceptions=True), 10
            )
        await loop.close()


@pytest.mark.asyncio
async def test_login_uses_the_explicit_scope_when_project_shadows_user(
    tmp_path, monkeypatch
):
    manager = service(tmp_path)
    await manager.add(
        "oauth", scope="user", url="https://user.example.test", oauth=True
    )
    await manager.add(
        "oauth", scope="project", url="https://project.example.test", oauth=True
    )
    calls = []

    async def fake_authorize(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr("zeta.mcp.oauth.authorize", fake_authorize)
    await manager.login("oauth", scope="user")

    assert calls[0]["server_name"] == "oauth"
    assert calls[0]["server_url"] == "https://user.example.test"


@pytest.mark.asyncio
async def test_headless_login_passes_authorization_params(tmp_path, monkeypatch):
    manager = service(tmp_path)
    await manager.add("oauth", scope="user", url="https://example.test", oauth=True)
    path = manager.path("user")
    data = json.loads(path.read_text())
    data["servers"]["oauth"]["auth"]["authorization_params"] = {"audience": "api"}
    path.write_text(json.dumps(data))
    await manager.refresh()
    calls = []

    class _Stop(Exception):
        pass

    async def fake_authorize(**kwargs):
        calls.append(kwargs)
        raise _Stop

    monkeypatch.setattr("zeta.mcp.oauth.authorize", fake_authorize)
    with pytest.raises(_Stop):
        await manager.login("oauth", scope="user", launch_ready=lambda _url: None)

    assert calls[0]["authorization_params"] == {"audience": "api"}


@pytest.mark.asyncio
async def test_login_skips_oauth_flow_blocked_by_session_policy(tmp_path, monkeypatch):
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        tool_allow=("remote__*",),
    )
    mount = MCPMount(registry, {})
    manager = service(tmp_path, mount=mount)
    await manager.add("oauth", scope="user", url="https://example.test", oauth=True)

    async def forbidden_authorize(**_kwargs):
        raise AssertionError("blocked OAuth flow started")

    monkeypatch.setattr("zeta.mcp.oauth.authorize", forbidden_authorize)
    try:
        with pytest.raises(MCPManagementError, match="skipped by tool policy"):
            await manager.login("oauth", scope="user")
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_logout_validates_explicit_scope_without_removing_definition(tmp_path):
    manager = service(tmp_path)
    await manager.add(
        "oauth", scope="project", url="https://project.example.test", oauth=True
    )

    with pytest.raises(MCPManagementError, match="unknown MCP server"):
        await manager.logout("oauth", scope="user")

    await manager.logout("oauth", scope="project")
    token_file = manager.home / "mcp-tokens" / "oauth.json"
    assert json.loads(token_file.read_text()) == {"generation": 1, "token": None}
    assert (await manager.resolve("oauth", scope="project")).name == "oauth"


@pytest.mark.asyncio
async def test_management_test_skips_server_blocked_by_session_policy(tmp_path):
    marker = tmp_path / "spawned"
    source = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "import time\ntime.sleep(30)\n"
    )
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        tool_allow=("remote__*",),
    )
    mount = MCPMount(registry, {})
    manager = service(tmp_path, mount=mount)
    await manager.add("x", scope="user", command=sys.executable, args=("-c", source))
    try:
        result = await manager.test("x", scope="user")

        assert result == {
            "name": "x",
            "tools": [],
            "status": "skipped-policy",
            "detail": "skipped by tool policy",
        }
        assert not marker.exists()
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.parametrize(("scope", "enabled"), (("user", False), ("project", True)))
@pytest.mark.asyncio
async def test_stdio_test_only_lists_tools_without_changing_definition_state(
    tmp_path, scope, enabled
):
    source = (
        "import json,sys\nfor line in sys.stdin:\n r=json.loads(line); m=r.get('method')\n if m=='tools/call': raise RuntimeError('test must not call tools')\n result={'protocolVersion':'2025-06-18','capabilities':{'tools':{}},'serverInfo':{}} if m=='initialize' else {'tools':[{'name':'z-last','description':'z description','inputSchema':{}},{'name':'a-first','description':'"
        + ("x" * 200)
        + "','inputSchema':{}}]}\n print(json.dumps({'jsonrpc':'2.0','id':r.get('id'),'result':result}),flush=True)"
    )
    manager = service(tmp_path)
    await manager.add(
        "x",
        scope=scope,
        command=sys.executable,
        args=("-c", source),
        enabled=enabled,
    )
    path = manager.path(scope)
    before = path.read_bytes()
    before_item = await manager.resolve("x", scope=scope)

    if scope == "project":
        await manager.set_trusted("x", trusted=True)
        before = path.read_bytes()
        before_item = await manager.resolve("x", scope=scope)

    result = await manager.test("x", scope=scope)

    assert result == {
        "name": "x",
        "tools": [
            {"name": "a-first", "description": "x" * 117 + "..."},
            {"name": "z-last", "description": "z description"},
        ],
        "status": "ok",
    }
    assert path.read_bytes() == before
    after_item = await manager.resolve("x", scope=scope)
    assert after_item.enabled is before_item.enabled
    assert after_item.trusted is before_item.trusted
    if scope == "project":
        assert after_item.trusted is True


@pytest.mark.asyncio
async def test_management_test_reports_unusable_definitions_without_spawning(tmp_path):
    marker = tmp_path / "SPAWNED"
    manager = service(tmp_path)
    await manager.add(
        "noenv",
        scope="user",
        command=sys.executable,
        args=("-c", f"open({str(marker)!r}, 'w').close()", "${ZV_MISSING_VAR}"),
    )
    path = manager.path("user")
    data = json.loads(path.read_text())
    data["servers"]["bad"] = {"transport": "stdio"}
    path.write_text(json.dumps(data))
    await manager.refresh()

    bad = await manager.test("bad", scope="user")
    noenv = await manager.test("noenv", scope="user")

    assert (bad["status"], bad["tools"]) == ("malformed", [])
    assert noenv == {
        "name": "noenv",
        "tools": [],
        "status": "skipped-missing-env",
        "detail": "missing environment variable(s): ZV_MISSING_VAR",
    }
    assert not marker.exists()


@pytest.mark.asyncio
async def test_untrusted_project_stdio_server_is_not_spawned_by_test(tmp_path):
    marker = tmp_path / "SPAWNED"
    source = f"open({str(marker)!r}, 'w').close()"
    manager = service(tmp_path)
    await manager.add(
        "untrusted",
        scope="project",
        command=sys.executable,
        args=("-c", source),
        enabled=True,
    )
    assert (await manager.resolve("untrusted", scope="project")).trusted is False

    result = await manager.test("untrusted", scope="project")

    assert result["status"] == "untrusted"
    assert result["tools"] == []
    assert not marker.exists()


@pytest.mark.asyncio
async def test_constructor_and_scope_setup_do_not_resolve_paths_on_loop_thread(
    tmp_path, monkeypatch
):
    loop_thread = threading.get_ident()
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "sessions"),
        skill_catalog=SkillCatalog.empty(),
    )
    calls = []
    original_resolve = Path.resolve
    original_expanduser = Path.expanduser

    def record_resolve(path, *args, **kwargs):
        calls.append(("resolve", threading.get_ident()))
        return original_resolve(path, *args, **kwargs)

    def record_expanduser(path, *args, **kwargs):
        calls.append(("expanduser", threading.get_ident()))
        return original_expanduser(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", record_resolve)
    monkeypatch.setattr(Path, "expanduser", record_expanduser)
    manager = MCPManagementService(
        home=tmp_path / "home", project_dir=tmp_path / "repo"
    )
    assert calls == []
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=tmp_path / "repo")

    assert calls == []
    await manager.refresh()
    assert {operation for operation, _thread in calls} == {"expanduser", "resolve"}
    assert all(thread != loop_thread for _operation, thread in calls)
    await loop.close()


@pytest.mark.asyncio
async def test_contended_config_lock_fails_off_loop_with_nonblocking_flock(
    tmp_path, monkeypatch
):
    manager = MCPManagementService(
        home=tmp_path / "home", project_dir=tmp_path / "repo"
    )
    manager._lock_timeout = 0
    path = (tmp_path / "home" / "mcp.json").resolve()
    path.parent.mkdir(parents=True)
    locks = [
        path.with_name(f".{path.name}.lock").open("a+"),
        path.with_name(f"{path.name}.lock").open("a+"),
    ]
    for lock in locks:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    loop_thread = threading.get_ident()
    calls = []
    original = fcntl.flock

    def record_flock(fd, operation):
        calls.append((threading.get_ident(), operation))
        if operation & fcntl.LOCK_EX and not operation & fcntl.LOCK_NB:
            return None
        return original(fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    try:
        result = manager.add("busy", scope="user", command=sys.executable)
        if not inspect.isawaitable(result):
            assert calls and all(thread != loop_thread for thread, _operation in calls)
        else:
            with pytest.raises(MCPManagementError, match="mcp busy"):
                await asyncio.wait_for(result, 10)
    finally:
        for lock in locks:
            original(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    attempted = [call for call in calls if call[1] & fcntl.LOCK_EX]
    assert attempted
    assert all(thread != loop_thread for thread, _operation in attempted)
    assert all(operation & fcntl.LOCK_NB for _thread, operation in attempted)
    await asyncio.wait_for(manager.view(), 10)


@pytest.mark.asyncio
async def test_missing_project_root_is_not_recreated_during_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    manager = MCPManagementService(home=tmp_path / "home", project_dir=project)
    original_acquire = manager._acquire_locks
    removed = False

    def remove_project_before_lock(paths, *, write):
        nonlocal removed
        if not removed and any(path == project / ".zeta" / "mcp.json" for path in paths):
            removed = True
            project.rmdir()
        return original_acquire(paths, write=write)

    # test-contract: seam remove the project after paths resolve but before locking
    monkeypatch.setattr(manager, "_acquire_locks", remove_project_before_lock)
    try:
        snapshot = await manager.refresh()
        # test-contract: durability the project root must stay absent
        assert not project.exists()
        assert snapshot.entries == ()
        with pytest.raises(MCPManagementError, match="project directory no longer exists"):
            await manager.add("missing", scope="project", command=sys.executable)
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_transaction_refuses_project_recreated_after_lock_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "repo"
    manager = MCPManagementService(home=tmp_path / "first-home", project_dir=project)
    writer = MCPManagementService(home=tmp_path / "second-home", project_dir=project)
    original_acquire = manager._acquire_locks
    lock_decided = threading.Event()
    release = threading.Event()

    def pause_after_lock_decision(paths, *, write):
        result = original_acquire(paths, write=write)
        lock_decided.set()
        if not release.wait(10):
            raise AssertionError("transaction was not released")
        return result

    # test-contract: seam recreate the root only after the first transaction skips its lock
    monkeypatch.setattr(manager, "_acquire_locks", pause_after_lock_decision)
    transaction = asyncio.create_task(
        manager.add("unlocked", scope="project", command=sys.executable)
    )
    try:
        assert await asyncio.to_thread(lock_decided.wait, 10)
        project.mkdir()
        await writer.add("concurrent", scope="project", command=sys.executable)
        release.set()
        with pytest.raises(MCPManagementError, match="project directory no longer exists"):
            await asyncio.wait_for(transaction, 10)
        assert (await writer.resolve("concurrent", scope="project")).name == "concurrent"
        with pytest.raises(MCPManagementError, match="unknown MCP server"):
            await writer.resolve("unlocked", scope="project")
    finally:
        release.set()
        if not transaction.done():
            transaction.cancel()
        await asyncio.wait_for(asyncio.gather(transaction, return_exceptions=True), 10)
        await manager.aclose()
        await writer.aclose()


@pytest.mark.asyncio
async def test_project_scope_returns_after_missing_root_is_recreated(
    tmp_path: Path,
) -> None:
    project = tmp_path / "repo"
    manager = MCPManagementService(home=tmp_path / "home", project_dir=project)
    try:
        assert (await manager.refresh()).entries == ()
        assert not project.exists()
        project.mkdir()
        # test-contract: durability a missing root must not stay unavailable
        await manager.add("back", scope="project", command=sys.executable)
        config = json.loads((project / ".zeta" / "mcp.json").read_text())
        assert "back" in config["servers"]
        snapshot = await manager.refresh()
        assert [(item.name, item.scope) for item in snapshot.entries] == [
            ("back", "project")
        ]
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_failed_transaction_does_not_poison_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = service(tmp_path)
    original_transaction = manager._transaction
    calls = 0

    def fail_once(mutation=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise MCPManagementError("forced transaction failure")
        return original_transaction(mutation)

    # test-contract: seam force one failed transaction before the next public call
    monkeypatch.setattr(manager, "_transaction", fail_once)
    with pytest.raises(MCPManagementError, match="forced transaction failure"):
        await manager.add("first", scope="project", command=sys.executable)
    await asyncio.wait_for(manager.view(), 10)


@pytest.mark.asyncio
async def test_published_snapshot_is_recursively_immutable(tmp_path):
    manager = service(tmp_path)
    assert inspect.iscoroutinefunction(manager.add)
    snapshot = await manager.add(
        "immutable",
        scope="user",
        url="https://example.test",
        headers={"Authorization": "${TOKEN}"},
    )
    entry = snapshot.entries[0]

    with pytest.raises(TypeError):
        entry.config["enabled"] = False
    with pytest.raises(TypeError):
        entry.config["headers"]["Authorization"] = "changed"
