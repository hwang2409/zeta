"""``home_settings_v1`` through a real ``zeta serve`` websocket: negotiation, roles, and the update result."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeContract

FEATURES = ["home_settings_v1"]
BUILTIN = "http://127.0.0.1:4323/v1/traces"
ON = [{"key": "telemetry.enabled", "value": True}]
INVALID = {"code": -32602, "message": "invalid params", "data": {"code": "invalid_params"}}


# the names ``zeta.telemetry.runtime.preflight`` imports, so a stub tree on PYTHONPATH decides
# whether the serve subprocess can start telemetry, with or without zeta[otel] installed
_SDK_STUBS = {
    "requests/__init__.py": "",
    "opentelemetry/__init__.py": "",
    "opentelemetry/exporter/__init__.py": "",
    "opentelemetry/exporter/otlp/__init__.py": "",
    "opentelemetry/exporter/otlp/proto/__init__.py": "",
    "opentelemetry/exporter/otlp/proto/http/__init__.py": "",
    "opentelemetry/exporter/otlp/proto/http/trace_exporter.py": "OTLPSpanExporter = None\n",
    "opentelemetry/sdk/__init__.py": "",
    "opentelemetry/sdk/resources.py": "Resource = None\n",
    "opentelemetry/sdk/trace/__init__.py": "SpanLimits = TracerProvider = None\n",
    "opentelemetry/sdk/trace/export.py": "BatchSpanProcessor = None\n",
    "opentelemetry/sdk/trace/sampling.py": "ALWAYS_ON = ParentBased = None\n",
    "opentelemetry/trace/__init__.py": "",
    "opentelemetry/trace/propagation/__init__.py": "",
    "opentelemetry/trace/propagation/tracecontext.py": "TraceContextTextMapPropagator = None\n",
}
_SDK_MISSING = {"opentelemetry/__init__.py": "raise ModuleNotFoundError(\"No module named 'opentelemetry'\")\n"}


def _otel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]) -> None:
    """Shadow the OpenTelemetry SDK for the serve subprocess and clear the OTEL environment."""
    root = tmp_path / "otel-stub"
    for name, body in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(body)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])))
    for name in list(os.environ):
        if name.startswith(("OTEL_EXPORTER_OTLP", "OTEL_PYTHON_EXPORTER_OTLP")) or name == "OTEL_SDK_DISABLED":
            monkeypatch.delenv(name)


def _wire(value: object) -> str:
    """Pin the wire fields and their order."""
    return json.dumps(value)


def _revision(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


async def _client(contract: ServeContract, role: str = "controller", features: list[str] = FEATURES):
    client = await contract.connect(role)  # type: ignore[arg-type]
    hello = await client.request("hello", "hello", {
        "protocol_version": "1.2", "features": features, **({"role": "observer"} if role == "observer" else {}),
    })
    return client, hello["result"]


@pytest.mark.asyncio
async def test_observers_read_but_never_update_home_settings(tmp_path: Path) -> None:
    settings = tmp_path / "home" / "settings.toml"
    settings.parent.mkdir(mode=0o700, parents=True)
    settings.write_bytes(b'model = "gpt-5.6-luna"\n')
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        plain, plain_hello = await _client(contract, features=[])
        observer, observer_hello = await _client(contract, "observer", ["serve_observers", *FEATURES])

        unnegotiated = await plain.request("get", "home_settings_get")
        got = await observer.request("get", "home_settings_get")
        refused = await observer.request(
            "update", "home_settings_update", {"expected_revision": got["result"]["revision"], "changes": ON}
        )
    finally:
        await contract.close()

    assert "home_settings_get" not in plain_hello["capabilities"]["requests"]
    assert unnegotiated["error"]["code"] == -32601
    assert "home_settings_get" in observer_hello["capabilities"]["requests"]
    assert "home_settings_update" not in observer_hello["capabilities"]["requests"]
    assert _wire(got["result"]) == _wire({
        "revision": _revision(b'model = "gpt-5.6-luna"\n'),
        "settings": {
            "telemetry": {"enabled": False, "source": "off", "editable": True},
            "approval": {"default": "ask", "effective_default": "ask"}, "vim": {"default": True},
        },
        "settings_malformed": False,
    })
    assert _wire(refused["error"]) == _wire({
        "code": -32008,
        "message": "method is unavailable to read-only observers",
        "data": {"code": "observer_read_only", "method": "home_settings_update"},
    })
    assert settings.read_bytes() == b'model = "gpt-5.6-luna"\n'


@pytest.mark.asyncio
async def test_controller_update_checks_revision_and_lists_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _otel(tmp_path, monkeypatch, _SDK_STUBS)
    settings = tmp_path / "home" / "settings.toml"
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        controller, hello = await _client(contract)
        created = await controller.request("new", "new_session", {"provider": "codex"})
        assert "result" in created, created
        session_id = created["result"]["session"]["session_id"]
        got = await controller.request("get", "home_settings_get")
        invalid = [
            await controller.request("get-params", "home_settings_get", {"key": "otel.endpoint"}),
            await controller.request("extra", "home_settings_update", {
                "expected_revision": got["result"]["revision"], "changes": ON, "endpoint": BUILTIN,
            }),
            await controller.request("unknown", "home_settings_update", {
                "expected_revision": got["result"]["revision"],
                "changes": [{"key": "yolo", "value": True}],
            }),
        ]
        stale = await controller.request(
            "stale", "home_settings_update", {"expected_revision": _revision(b"other"), "changes": ON}
        )
        unchanged = settings.exists()
        updated = await controller.request(
            "update", "home_settings_update", {"expected_revision": got["result"]["revision"], "changes": ON}
        )
    finally:
        await contract.close()

    assert {"home_settings_get", "home_settings_update"} <= set(hello["capabilities"]["requests"])
    assert _wire([reply["error"] for reply in invalid]) == _wire([INVALID, INVALID, INVALID])
    assert _wire(stale["error"]) == _wire({
        "code": -32009,
        "message": "settings.toml changed since the given revision",
        "data": {"code": "stale_revision", "current_revision": got["result"]["revision"]},
    })
    assert unchanged is False
    written = settings.read_bytes()
    assert written == f'otel.endpoint = "{BUILTIN}"\n'.encode()
    assert _wire(updated["result"]) == _wire({
        "revision": _revision(written),
        "settings": {
            "telemetry": {"enabled": True, "source": "builtin", "editable": True},
            "approval": {"default": "ask", "effective_default": "ask"}, "vim": {"default": True},
        },
        "restart": {"serve": True, "sessions": [session_id], "complete": True},
    })


UNAVAILABLE = {
    "code": -32602,
    "message": "telemetry cannot start in this zeta install or environment",
    "data": {"code": "telemetry_unavailable", "detail": "OpenTelemetry support is not installed; install zeta[otel]"},
}
EXPORTER_ENV = {
    **UNAVAILABLE,
    "data": {
        "code": "telemetry_unavailable",
        "detail": "OTEL exporter environment is not allowed; configure zeta telemetry explicitly",
    },
}
OFF = [{"key": "telemetry.enabled", "value": False}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sdk", "environment", "body", "changes", "refusal"),
    [
        pytest.param(_SDK_MISSING, {}, b"", ON, UNAVAILABLE, id="sdk-missing-on-refused"),
        pytest.param(
            _SDK_STUBS, {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9/"}, b"", ON, EXPORTER_ENV,
            id="exporter-env-on-refused",
        ),
        pytest.param(_SDK_STUBS, {}, b"", ON, None, id="clean-on-accepted"),
        pytest.param(_SDK_MISSING, {}, f'otel.endpoint = "{BUILTIN}"\n'.encode(), OFF, None, id="sdk-missing-off-accepted"),
    ],
)
async def test_turning_telemetry_on_runs_the_start_preflight_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sdk, environment, body, changes, refusal
) -> None:
    """An on that would stop zeta's next start is refused with nothing written; off always applies."""
    _otel(tmp_path, monkeypatch, sdk)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)  # serve starts with telemetry off, so only the update checks it
    settings = tmp_path / "home" / "settings.toml"
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        settings.write_bytes(body)  # after start: serve would refuse to start with this telemetry on
        controller, _ = await _client(contract)
        reply = await controller.request(
            "update", "home_settings_update", {"expected_revision": _revision(body), "changes": changes}
        )
    finally:
        await contract.close()

    if refusal is not None:
        assert _wire(reply.get("error")) == _wire(refusal)
        assert settings.read_bytes() == body
    else:
        assert "error" not in reply, reply
        enabled = changes[0]["value"]
        assert reply["result"]["settings"]["telemetry"]["enabled"] is enabled
        assert settings.read_bytes() == (f'otel.endpoint = "{BUILTIN}"\n'.encode() if enabled else b"")


@pytest.mark.asyncio
async def test_a_filesystem_failure_names_no_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _otel(tmp_path, monkeypatch, _SDK_STUBS)
    home = tmp_path / "home"
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        controller, _ = await _client(contract)
        got = await controller.request("get", "home_settings_get")
        home.rename(tmp_path / "moved")
        home.symlink_to(tmp_path / "moved", target_is_directory=True)
        try:
            replies = [
                await controller.request("get", "home_settings_get"),
                await controller.request(
                    "update", "home_settings_update", {"expected_revision": got["result"]["revision"], "changes": ON}
                ),
            ]
        finally:
            home.unlink()
            (tmp_path / "moved").rename(home)
    finally:
        await contract.close()

    for reply in replies:
        assert tmp_path.name not in json.dumps(reply)
        assert _wire(reply["error"]) == _wire({"code": -32000, "message": "unexpected server or storage failure"})


CUSTOM = b'otel.endpoint = "http://127.0.0.1:9999/v1/traces"\n'
NO_RESTART = {"serve": True, "sessions": [], "complete": True}
OFF_SETTINGS = {
    "telemetry": {"enabled": False, "source": "off", "editable": True},
    "approval": {"default": "ask", "effective_default": "ask"}, "vim": {"default": True},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "layout", "method", "changes", "reply"),
    [
        pytest.param(f'otel.endpoint = "{BUILTIN}"\n'.encode(), "file", "home_settings_update", OFF, {"result": {
            "revision": _revision(b""), "settings": OFF_SETTINGS, "restart": NO_RESTART,
        }}, id="update-off"),
        pytest.param(b'model = "a"\n', "file", "home_settings_update", OFF, {"result": {
            "revision": _revision(b'model = "a"\n'), "settings": OFF_SETTINGS, "restart": NO_RESTART,
        }}, id="unchanged-update-still-reports-serve"),
        pytest.param(b"", "locked", "home_settings_update", OFF, {"error": {
            "code": -32009, "message": "another zeta process is writing settings.toml",
            "data": {"code": "settings_busy", "retryable": True},
        }}, id="busy"),
        pytest.param(b'model = "a"\n', "locked", "home_settings_get", None, {"result": {
            "revision": _revision(b'model = "a"\n'), "settings": OFF_SETTINGS, "settings_malformed": False,
        }}, id="get-never-waits-for-the-write-lock"),
        pytest.param(CUSTOM, "file", "home_settings_update", OFF, {"error": {
            "code": -32602, "message": "the setting has a custom value that serve does not change",
            "data": {"code": "custom_home_setting"},
        }}, id="custom-endpoint"),
        pytest.param(f'otel = {{ endpoint = "{BUILTIN}" }}\n'.encode(), "file", "home_settings_update", OFF, {"error": {
            "code": -32602, "message": "the setting has a custom value that serve does not change",
            "data": {"code": "custom_home_setting"},
        }}, id="custom-layout"),
        pytest.param(b"model = [\n", "file", "home_settings_update", OFF, {"error": {
            "code": -32000, "message": "settings.toml does not parse or validate", "data": {"code": "settings_malformed"},
        }}, id="malformed-update"),
        pytest.param(b"model = [\n", "file", "home_settings_get", None, {"result": {
            "revision": _revision(b"model = [\n"), "settings": {
                "telemetry": {"source": "unknown", "editable": False},
                "approval": {"default": "unknown", "effective_default": "unknown"}, "vim": {"default": "unknown"},
            },
            "settings_malformed": True,
        }}, id="malformed-get"),
        pytest.param(b"", "symlink", "home_settings_update", OFF, {"error": {
            "code": -32000, "message": "settings.toml is a link or not a regular, unshared file",
            "data": {"code": "settings_unsafe"},
        }}, id="unsafe"),
    ],
)
async def test_v1_reply_shapes(tmp_path: Path, body, layout, method, changes, reply) -> None:
    """Preserve the v1 error and telemetry contracts around the added approval projection."""
    home = tmp_path / "home"
    contract = await ServeContract.start(tmp_path, "websocket")
    lock = None
    try:
        settings = home / "settings.toml"
        if layout == "symlink":
            (tmp_path / "target.toml").write_bytes(body)
            settings.symlink_to(tmp_path / "target.toml")
        else:
            settings.write_bytes(body)  # after start: serve does not start on a malformed file
        if layout == "locked":
            lock = os.open(home / "settings.toml.lock", os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)  # another zeta process writing settings.toml
        controller, _ = await _client(contract)
        params = {} if changes is None else {"expected_revision": _revision(body), "changes": changes}
        got = await await_or_fail(controller.request("call", method, params), what=f"{method} reply")
    finally:
        if lock is not None:
            os.close(lock)
        await contract.close()

    assert _wire({key: got[key] for key in ("result", "error") if key in got}) == _wire(reply)


def approval_change(mode):
    return [{"key": "approval.default", "value": mode}]


@pytest.mark.parametrize(("flags", "enforce", "before", "after"), [
    ((), False, "ask", "allow"),
    (("--yolo",), False, "allow", "allow"),
    (("--no-yolo",), False, "ask", "ask"),
    ((), True, "ask", "ask"),
])
async def test_approval_default_over_real_serve_wire(tmp_path, flags, enforce, before, after):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    settings = home / "settings.toml"
    raw = b"enforce_approvals = true\n" if enforce else b"# durable default is absent\r\n"
    settings.write_bytes(raw)
    contract = await ServeContract.start(tmp_path, "websocket", *flags)
    try:
        client, hello = await _client(contract)
        assert hello["default_approval_mode"] == before
        a = (await client.request("a", "new_session"))["result"]["session"]
        assert a["approval_mode"] == before
        got = (await client.request("get", "home_settings_get"))["result"]
        assert got["settings"]["approval"] == {"default": "ask", "effective_default": before}
        reply = await client.request("update", "home_settings_update", {
            "expected_revision": got["revision"], "changes": approval_change("allow"),
        })
        assert "result" in reply, reply
        updated = reply["result"]
        assert updated["settings"]["approval"] == {"default": "allow", "effective_default": after}
        assert updated["restart"] == {"serve": False, "sessions": [], "complete": True}
        status = (await client.request("status", "status"))["result"]["session"]
        assert (status["session_id"], status["approval_mode"]) == (a["session_id"], before)
        _, hello = await _client(contract, "observer", ["serve_observers", *FEATURES])
        assert hello["default_approval_mode"] == after
        b = (await client.request("b", "new_session"))["result"]["session"]
        assert b["session_id"] != a["session_id"] and b["approval_mode"] == after
        if flags or enforce:
            return

        settings.write_bytes(b"yolo = false\n")
        _, hello = await _client(contract, "observer", ["serve_observers", *FEATURES])
        assert hello["default_approval_mode"] == "allow"
        got = (await client.request("refresh", "home_settings_get"))["result"]
        assert got["settings"]["approval"] == {"default": "ask", "effective_default": "ask"}
        settings.write_bytes(b"yolo = true\n")
        c = (await client.request("c", "new_session"))["result"]["session"]
        assert c["approval_mode"] == "allow"
        settings.write_bytes(b"yolo = [\n")
        got = (await client.request("malformed-get", "home_settings_get"))["result"]
        assert got["settings_malformed"]
        assert got["settings"]["approval"] == {"default": "unknown", "effective_default": "unknown"}
        refused = await client.request("malformed-new", "new_session")
        assert refused["error"]["data"]["code"] == "settings_malformed"
        _, hello = await _client(contract, "observer", ["serve_observers", *FEATURES])
        assert hello["default_approval_mode"] == "allow"
    finally:
        await contract.close()


async def test_vim_default_reaches_new_sessions_and_resume_keeps_each_sessions_own(tmp_path):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    settings = home / "settings.toml"
    settings.write_bytes(b"# vim default is absent\r\n[approval]\n")
    operation = "idempotent_new_session_v1"
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        client, hello = await _client(contract, features=[*FEATURES, operation])
        assert operation in hello["capabilities"]["features"]
        a = (await client.request("a", "new_session"))["result"]["session"]
        assert a["vim_mode"] is True
        got = (await client.request("get", "home_settings_get"))["result"]
        assert got["settings"]["vim"] == {"default": True}
        reply = await client.request("update", "home_settings_update", {
            "expected_revision": got["revision"], "changes": [{"key": "vim.default", "value": False}],
        })
        assert reply["result"]["settings"]["vim"] == {"default": False}
        assert reply["result"]["restart"] == {"serve": False, "sessions": [], "complete": True}
        assert settings.read_bytes() == b"# vim default is absent\r\nvim_mode = false\r\n[approval]\n"
        b = (await client.request("b", "new_session"))["result"]["session"]
        assert b["vim_mode"] is False
        created = (await client.request("op", "new_session", {"operation_id": "vim-op"}))["result"]
        assert created["duplicate"] is False and created["session"]["vim_mode"] is False
        # the per-session override wins over the home default on resume
        resumed = (await client.request("resume-a", "resume", {"session_id": a["session_id"]}))["result"]
        assert resumed["session"]["vim_mode"] is True
        slash = (await client.request("slash", "slash_run", {
            "session_id": a["session_id"], "text": "/vim default on",
        }))["result"]
        assert slash == {"kind": "output", "text": "vim default for new sessions: on · this session keeps its own /vim"}
        assert settings.read_bytes() == b"# vim default is absent\r\nvim_mode = true\r\n[approval]\n"
        resumed = (await client.request("resume-b", "resume", {"session_id": b["session_id"]}))["result"]
        assert resumed["session"]["vim_mode"] is False
        bad = await client.request("bad", "home_settings_update", {
            "expected_revision": _revision(settings.read_bytes()), "changes": [{"key": "vim.default", "value": "off"}],
        })
        assert _wire(bad["error"]) == _wire(INVALID)
    finally:
        await contract.close()


async def test_canceled_home_update_serializes_readers_and_following_cas(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from tests.support.fake_backend import FakeBackend
    from tests.support.serve_close import close_serve
    from tests.support.server_client import open_serve_tcp
    from tests.test_server import _connect, _request
    from zeta.server import ZetaServer
    from zeta.server.handlers.resources.home_settings import home_settings_update
    from zeta.server.protocol import ProtocolError

    server = ZetaServer(home=tmp_path, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"))
    reader, writer = await _connect(server)
    writers = [writer]
    published = asyncio.Event()
    release = asyncio.Event()
    cancellation_joined = asyncio.Event()
    deliver = asyncio.Event()
    tasks = []
    try:
        async def observe_hello():
            r, w = await await_or_fail(open_serve_tcp(server), what="observer connection")
            writers.append(w)
            return (await _request(r, w, "hello", "hello", {
                "protocol_version": "1.2", "features": ["serve_observers", *FEATURES], "role": "observer",
            }))[-1]["result"]["default_approval_mode"]

        await _request(reader, writer, "hello", "hello", {"protocol_version": "1.2", "features": FEATURES})
        original = server.connections.run_blocking
        submissions = []

        async def pause_after_publish(call):
            submissions.append(call)
            result = await original(call)
            if isinstance(result, dict) and result.get("applied_key") == "approval.default" and not published.is_set():
                published.set()
                await await_or_fail(release.wait(), what="allow published update to commit")
            return result

        monkeypatch.setattr(server.connections, "run_blocking", pause_after_publish)
        client = SimpleNamespace(server=server, connections=server.connections)

        def update(revision, mode):
            return home_settings_update(client, mode, {
                "expected_revision": revision, "changes": approval_change(mode),
            }, None)

        async def delayed_update():
            try:
                return await update(_revision(b""), "allow")
            except asyncio.CancelledError:
                cancellation_joined.set()
                await await_or_fail(deliver.wait(), what="deliver A cancellation after B")
                raise

        first = asyncio.create_task(delayed_update())
        tasks.append(first)
        await await_or_fail(published.wait(), what="update A published on disk")
        assert (tmp_path / "settings.toml").read_bytes() == b"yolo = true"
        assert await observe_hello() == "ask"
        first.cancel()
        read = asyncio.create_task(server.refresh_home_settings())
        new = asyncio.create_task(_request(reader, writer, "new", "new_session", {}))
        stale = asyncio.create_task(update(_revision(b""), "ask"))
        tasks.extend((read, new, stale))
        # An independent hello makes progress while the file owner is still admitted.
        assert await observe_hello() == "ask"
        assert len(submissions) == 1
        assert not any(task.done() for task in tasks)
        release.set()
        await await_or_fail(cancellation_joined.wait(), what="A joined and committed before cancellation propagated")
        assert await observe_hello() == "allow"
        got = await await_or_fail(read, what="refresh sees A")
        assert got["settings"]["approval"] == {"default": "allow", "effective_default": "allow"}
        assert (await await_or_fail(new, what="admission sees A"))[-1]["result"]["session"]["approval_mode"] == "allow"
        with pytest.raises(ProtocolError) as conflict:
            await await_or_fail(stale, what="same-base update finishes stale")
        assert conflict.value.data["current_revision"] == got["revision"]
        updated = await await_or_fail(update(got["revision"], "ask"), what="B uses the fresh revision")
        assert updated["settings"]["approval"] == {"default": "ask", "effective_default": "ask"}
        assert await observe_hello() == "ask"
        deliver.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(first, what="late A cancellation")
        assert await observe_hello() == "ask"
        assert (await server.refresh_home_settings())["revision"] == updated["revision"]
    finally:
        release.set()
        deliver.set()
        await await_or_fail(asyncio.gather(*tasks, return_exceptions=True), what="home approval race cleanup")
        await close_serve(server, *writers)
