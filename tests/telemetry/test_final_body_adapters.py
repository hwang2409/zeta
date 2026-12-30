"""Slice 2e final-body adapter, typed owner union, provenance, and exclusion tests."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import AsyncExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tests.support.capture import SettlingHandle, SettlingRecorder
from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend
from tests.support.owned import hang_guard
from tests.support.provider_peers import (
    FakeCodexCredential,
    FakeOAuthAnthropicCredential,
    FakeStreamWriter,
    anthropic_sse_response,
    codex_jwt,
    codex_sse_response,
    ollama_ndjson_response,
)
from tests.support.sockets import short_socket_path
from zeta.accounts.store import AccountStore
from zeta.accounts.usage import AccountUsage
from zeta.agent.tool_results import validated_tool_result
from zeta.codex import CodexCredentialDriver, CodexLoginRequiredError
from zeta.compaction import CompactionPolicy
from zeta.core.abort import AbortSignal
from zeta.core.context_parts.admission import SessionRequestAdmission
from zeta.core.store import ConversationStore
from zeta.core.tool_dispatch import execute_owned_tool
from zeta.memory.provider import complete_reconciliation
from zeta.oauth import OAuthTokens
from zeta.protocol.types import Message, MessageRole, TextContent, ToolCall
from zeta.providers.anthropic import (
    AnthropicApiKeyCredential,
    AnthropicBackend,
    AnthropicCredentialDriver,
)
from zeta.providers.codex import CodexBackend
from zeta.providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    ResetPolicy,
)
from zeta.providers.ollama import OllamaBackend, model_context_window
from zeta.providers.recovery_probe import Readiness, probe_owner, probe_readiness
from zeta.providers.recovery_schedule import (
    ProviderRecoveryCoordinator,
    RecoverySchedule,
)
from zeta.providers.transport import CodexResponsesTransport
from zeta.runtime.loop.agent import AgentLoop
from zeta.session_incarnation import SessionOwner, create_incarnation, current_owner
from zeta.skills import SkillCatalog
from zeta.subscription_proxy.codex_wire import CodexWire
from zeta.subscription_proxy.runtime import ProxyRuntime
from zeta.telemetry import SpanHandle
from zeta.telemetry.capture_client import BytesBodyRef, CaptureFacts, CaptureHandle
from zeta.telemetry.final_body import logical_call_scope, process_generation
from zeta.telemetry.lexical import REDACTED_SECRET
from zeta.telemetry.owner import (
    CaptureOwner,
    ProbeOwner,
    ProjectOwner,
    ProxyOwner,
    owner_from_storage_key,
    owner_from_wire,
    owner_liveness,
    owner_scope,
    owner_storage_key,
    owner_to_wire,
)
from zeta.telemetry.receiver import content, reader, store
from zeta.telemetry.receiver.capture import CaptureServer
from zeta.telemetry.receiver.paths import MAX_BYTES, RAW_DAYS, database_path
from zeta.telemetry.recorder import ObservationRecorder
from zeta.tools import websearch
from zeta.tools._web_clients import SessionWebClients
from zeta.tools.generate_image import codex as codex_image
from zeta.tools.registry import ToolRegistry
from zeta.tools.websearch import codex as codex_websearch

pytestmark = pytest.mark.platform

_SAFE_FACT_KEYS = frozenset({
    "attempt_ordinal",
    "endpoint_class",
    "group_id",
    "kind",
    "logical_owner_class",
    "media_type",
    "method",
    "serializer_version",
    "wire_bytes",
})


@dataclass
class _CapturedCall:
    owner: CaptureOwner
    attempt_id: str
    facts: CaptureFacts
    body_obj: bytes
    body_bytes: bytes
    handle: SettlingHandle


class _CaptureSpy:
    """Wrap ObservationRecorder.begin_final_body to record exact lease identity and handles."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, socket_path: Path | None = None) -> None:
        self.calls: list[_CapturedCall] = []
        self._lock = threading.Lock()
        original = ObservationRecorder.begin_final_body

        def wrapped(
            recorder: ObservationRecorder,
            owner: CaptureOwner,
            attempt: str,
            body_ref: BytesBodyRef,
            facts: CaptureFacts,
            *,
            socket_path: Path | None = socket_path,
            **kwargs: Any,
        ) -> CaptureHandle:
            view = body_ref._view
            assert view is not None and isinstance(view.obj, bytes)
            body_obj = view.obj
            raw_copy = bytes(body_obj)
            effective_socket = socket_path if socket_path is not None else kwargs.pop("socket_path", None)
            handle = original(recorder, owner, attempt, body_ref, facts, socket_path=effective_socket, **kwargs)
            with self._lock:
                self.calls.append(_CapturedCall(
                    owner, attempt, facts, body_obj, raw_copy, SettlingHandle(recorder.home, owner, handle),
                ))
            return handle

        # Use default socket_path only when caller did not supply one.
        def dispatch(
            recorder: ObservationRecorder,
            owner: CaptureOwner,
            attempt: str,
            body_ref: BytesBodyRef,
            facts: CaptureFacts,
            **kwargs: Any,
        ) -> CaptureHandle:
            if kwargs.get("socket_path") is None and socket_path is not None:
                kwargs["socket_path"] = socket_path
            return wrapped(recorder, owner, attempt, body_ref, facts, **kwargs)

        monkeypatch.setattr(ObservationRecorder, "begin_final_body", dispatch)

    def wait_all(self, timeout: float = 20.0) -> list[str]:
        return [call.handle.wait(timeout=hang_guard(timeout)).status for call in self.calls]


@dataclass
class _Env:
    home: Path
    socket_path: Path
    writer: store.Writer
    server: CaptureServer
    session_owner: SessionOwner
    session_recorder: ObservationRecorder


@contextmanager
def _capture_env(
    root: Path,
    *,
    with_session: bool = True,
    max_bytes: int = MAX_BYTES,
    fault_hook=None,
    clock_ns=None,
) -> Iterator[_Env]:
    home = root / "home"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Initialize storage-format manifest before creating session directories so AccountStore works.
    AccountStore(home)
    telemetry_dir = home / "telemetry"
    telemetry_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(telemetry_dir, 0o700)
    (telemetry_dir / "home-id").write_text("a" * 32 + "\n")
    sock_path = short_socket_path(home, "c2e")

    if with_session:
        session_dir = home / "sessions" / "sess-root-1"
        session_dir.mkdir(parents=True, exist_ok=True)
        create_incarnation(session_dir)
        owner = current_owner(home, "sess-root-1")
        assert owner is not None
        recorder = SettlingRecorder(ObservationRecorder.capture(home, "sess-root-1"))
        assert recorder is not None
    else:
        owner = SessionOwner("absent-sess", "0" * 32)
        recorder = SettlingRecorder(ObservationRecorder.for_owner(home, owner))

    writer = store.Writer(database_path(home), max_bytes=max_bytes, clock_ns=clock_ns or time.time_ns)
    writer.start()
    server = CaptureServer(
        telemetry_dir,
        writer,
        home=home,
        socket_path=sock_path,
        fault_hook=fault_hook,
    )
    server.start()
    try:
        yield _Env(home, sock_path, writer, server, owner, recorder)
    finally:
        server.close()
        writer.close()


def _assert_safe_facts(facts: dict[str, object], *, expected_wire_bytes: int, forbidden_tokens: tuple[str, ...]) -> None:
    assert set(facts) == _SAFE_FACT_KEYS
    assert facts["wire_bytes"] == expected_wire_bytes
    serialized = json.dumps(facts, sort_keys=True)
    for secret in forbidden_tokens:
        assert secret not in serialized


def _collect_strings(node: object) -> list[str]:
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, list):
        for item in node:
            out.extend(_collect_strings(item))
    elif isinstance(node, dict):
        for v in node.values():
            out.extend(_collect_strings(v))
    return out


def test_typed_owner_union_and_raw_window_lifecycle(tmp_path: Path) -> None:
    """All four owner scopes are distinct closed types; session deletion affects only session owners,
    while project/proxy/probe bypass session-dir liveness and age out at the raw window."""
    # Non-session keys cannot be smuggled into SessionOwner or mismatched on the wire.
    with pytest.raises(ValueError):
        SessionOwner("project/" + "a" * 32, "b" * 32)
    with pytest.raises(ValueError):
        owner_from_wire({
            "owner_scope": "session",
            "source_session_id": "proxy/req_1",
            "source_incarnation_id": "a" * 32,
        })
    with pytest.raises(ValueError):
        owner_from_wire({
            "owner_scope": "proxy",
            "source_session_id": "sess-root-1",
            "source_incarnation_id": "a" * 32,
        })

    now_ns = [1_800_000_000 * 10**9]
    with _capture_env(tmp_path, clock_ns=lambda: now_ns[0]) as env:
        owners: list[tuple[CaptureOwner, str, str]] = [
            (env.session_owner, "session", "messages"),
            (ProjectOwner.for_project("proj-alpha"), "memory", "messages"),
            (ProxyOwner(process_generation(), "req_proxy_matrix_1"), "proxy_normalized", "messages"),
            (ProbeOwner.for_account("anthropic", "acct-1", process_generation()), "probe", "probe"),
        ]
        # Round-trip storage/wire helpers for every scope.
        for owner, owner_class, endpoint in owners:
            assert owner_from_storage_key(*owner_storage_key(owner)) == owner
            assert owner_from_wire(owner_to_wire(owner)) == owner
            assert owner_liveness(owner, env.home) == "live"
            body = json.dumps({"scope": owner_scope(owner), "note": "safe"}).encode()
            rec = SettlingRecorder(ObservationRecorder.for_owner(env.home, owner))
            facts = CaptureFacts(
                method="POST",
                endpoint_class=endpoint,
                media_type="application/json",
                serializer_version="test-v1",
                wire_bytes=len(body),
                logical_owner_class=owner_class,
                attempt_ordinal=0,
                group_id=f"grp-{owner_scope(owner)}",
                kind="provider_attempt",
            )
            outcome = rec.begin_final_body(
                owner, f"att-{owner_scope(owner)}", BytesBodyRef(body), facts, socket_path=env.socket_path
            ).wait(timeout=hang_guard(20))
            assert outcome.status == "available"
            status, manifest = reader.attempt_manifest(env.home, owner, f"att-{owner_scope(owner)}")
            assert status == "available" and manifest is not None
            assert manifest.safe_facts["logical_owner_class"] == owner_class
            read_res = reader.observation_content(env.home, owner, f"grp-{owner_scope(owner)}", "provider_attempt", 0)
            assert read_res.status == "available"

        # Delete the session directory: only SessionOwner becomes deleted and is purged by Sweep.
        trash = env.home / "trash"
        trash.mkdir(exist_ok=True)
        (env.home / "sessions" / "sess-root-1").rename(trash / "sess-root-1")
        assert owner_liveness(env.session_owner, env.home) == "source_absent"
        assert reader.attempt_manifest(env.home, env.session_owner, "att-session") == ("deleted", None)

        with closing(sqlite3.connect(database_path(env.home))) as db:
            db.execute("PRAGMA foreign_keys = ON")
            sweep = content.Sweep(env.home)
            while not sweep.step(db):
                pass

        for owner, _, _ in owners[1:]:
            assert owner_liveness(owner, env.home) == "live"
            status, manifest = reader.attempt_manifest(env.home, owner, f"att-{owner_scope(owner)}")
            assert status == "available" and manifest is not None

        # Advance past RAW_DAYS: maintenance prunes expired non-session content and never promotes it to rollups.
        now_ns[0] += (RAW_DAYS + 1) * 86_400 * 10**9
        result = env.writer.maintenance_step(now_ns[0])
        assert result["age_family"] == "raw" and result["age_rows"] >= 3
        for owner, _, _ in owners[1:]:
            status, manifest = reader.attempt_manifest(env.home, owner, f"att-{owner_scope(owner)}")
            assert status == "unavailable" and manifest is None
        with closing(sqlite3.connect(database_path(env.home))) as db:
            assert db.execute("SELECT count(*) FROM content_blobs").fetchone() == (0,)
            assert db.execute("SELECT count(*) FROM hourly_series").fetchone() == (0,)


async def test_session_admission_all_providers_byte_and_object_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normal session admission covers Anthropic (after OAuth insertion), compact Codex, and Ollama
    (including configured num_ctx), proving exact byte equality, freeze-once identity, distinct retry
    attempts, secret redaction, and preserved upstream auth headers."""
    secret = "sk-ant-api03-1234567890abcdef1234567890abcdef"
    user_msg = Message(MessageRole.USER, [TextContent(f"check token={secret} hello")])

    with _capture_env(tmp_path) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)

        # 1. Anthropic after OAuth compat billing header insertion + one retry (distinct attempts).
        anthropic_requests: list[httpx.Request] = []
        anthropic_calls = 0

        def anthropic_handler(request: httpx.Request) -> httpx.Response:
            nonlocal anthropic_calls
            anthropic_calls += 1
            anthropic_requests.append(request)
            if anthropic_calls == 1:
                return httpx.Response(503, text="temporary outage")
            return anthropic_sse_response("anthropic-ok")

        async with httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler)) as client:
            backend = AnthropicBackend(
                model="claude-sonnet-4-6",
                token_store=FakeOAuthAnthropicCredential(),
                client=client,
                diagnostics_path=tmp_path / "anthropic-diag.jsonl",
                oauth_compat_setting=True,
            )
            admission = SessionRequestAdmission(
                estimate=lambda _m, _t: 100,
                budget=lambda: 10_000,
                begin_attempt=lambda _m, _e: None,
                backend=backend,
                inference_span=lambda _b: SpanHandle(),
                capture_recorder=env.session_recorder,
            )
            admitted = await admission.admit([user_msg], [])
            run = await admission.dispatch(
                backend,
                admitted.messages,
                admitted.tool_schemas,
                purpose="foreground",
                estimated_tokens=admitted.estimated_tokens,
                control=CompletionControl(None, ResetPolicy.ALLOW_ASSISTANT_RESET, CompletionRetryBudget(), None),
            )
            events = [ev async for ev in run]
            assert any(ev.type.name == "MESSAGE_END" for ev in events)

        assert len(anthropic_requests) == 2
        assert len(spy.calls) == 2
        for idx, (req, cap) in enumerate(zip(anthropic_requests, spy.calls, strict=True)):
            # Exact bytes and exact frozen object identity.
            assert req.content == cap.body_bytes
            assert req.content is cap.body_obj
            # OAuth billing header was inserted into final body before freeze.
            decoded = json.loads(req.content)
            assert any("x-anthropic-billing-header:" in block.get("text", "") for block in decoded["system"])
            # Credentials preserved on wire, absent from safe facts.
            assert req.headers["authorization"] == "Bearer sk-ant-oat01-secret-token-value"
            assert cap.facts.logical_owner_class == "session"
            assert cap.facts.endpoint_class == "messages"
            assert cap.facts.attempt_ordinal == idx
            _assert_safe_facts(
                cap.facts.to_safe_dict(),
                expected_wire_bytes=len(req.content),
                forbidden_tokens=("sk-ant-oat01-secret-token-value", secret, "authorization"),
            )
        assert spy.calls[0].attempt_id != spy.calls[1].attempt_id
        assert spy.calls[0].facts.group_id == spy.calls[1].facts.group_id
        assert spy.wait_all() == ["available", "available"]

        # 2. Compact Codex.
        codex_requests: list[httpx.Request] = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (codex_requests.append(req), codex_sse_response("codex-ok"))[1])
        ) as client:
            codex_backend = CodexBackend(
                model="gpt-5.4",
                token_store=FakeCodexCredential(tmp_path),
                client=client,
                diagnostics_path=tmp_path / "codex-diag.jsonl",
            )
            admission = SessionRequestAdmission(
                estimate=lambda _m, _t: 100,
                budget=lambda: 10_000,
                begin_attempt=lambda _m, _e: None,
                backend=codex_backend,
                inference_span=lambda _b: SpanHandle(),
                capture_recorder=env.session_recorder,
            )
            admitted = await admission.admit([user_msg], [])
            run = await admission.dispatch(
                codex_backend,
                admitted.messages,
                admitted.tool_schemas,
                purpose="foreground",
                estimated_tokens=admitted.estimated_tokens,
                control=CompletionControl(None, ResetPolicy.ALLOW_ASSISTANT_RESET, CompletionRetryBudget(), None),
            )
            _ = [ev async for ev in run]

        assert len(codex_requests) == 1
        codex_cap = spy.calls[-1]
        assert codex_requests[0].content == codex_cap.body_bytes
        assert codex_requests[0].content is codex_cap.body_obj
        assert codex_requests[0].headers["authorization"] == "Bearer codex-oauth-secret-token"
        assert codex_cap.facts.logical_owner_class == "session"
        assert codex_cap.facts.endpoint_class == "responses"
        assert "prompt_cache_key" in json.loads(codex_requests[0].content)
        assert codex_cap.handle.wait(timeout=hang_guard(20)).status == "available"

        # 3. Ollama including configured num_ctx.
        ollama_requests: list[httpx.Request] = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (ollama_requests.append(req), ollama_ndjson_response("ollama-ok"))[1])
        ) as client:
            ollama_backend = OllamaBackend(
                model="qwen3:8b",
                base_url="http://127.0.0.1:11434",
                client=client,
                token_budget=24_576,
                model_context_window=32_768,
            )
            admission = SessionRequestAdmission(
                estimate=lambda _m, _t: 100,
                budget=lambda: 24_576,
                begin_attempt=lambda _m, _e: None,
                backend=ollama_backend,
                inference_span=lambda _b: SpanHandle(),
                capture_recorder=env.session_recorder,
            )
            admitted = await admission.admit([user_msg], [])
            run = await admission.dispatch(
                ollama_backend,
                admitted.messages,
                admitted.tool_schemas,
                purpose="foreground",
                estimated_tokens=admitted.estimated_tokens,
                control=CompletionControl(None, ResetPolicy.ALLOW_ASSISTANT_RESET, CompletionRetryBudget(), None),
            )
            _ = [ev async for ev in run]

        assert len(ollama_requests) == 1
        ollama_cap = spy.calls[-1]
        assert ollama_requests[0].content == ollama_cap.body_bytes
        assert ollama_requests[0].content is ollama_cap.body_obj
        assert json.loads(ollama_requests[0].content)["options"]["num_ctx"] == 24_576
        assert ollama_cap.facts.logical_owner_class == "session"
        assert ollama_cap.facts.endpoint_class == "chat"

        # All captures commit cleanly and redact secrets server-side.
        assert spy.wait_all() == ["available", "available", "available", "available"]
        for cap in spy.calls:
            status, manifest = reader.attempt_manifest(env.home, env.session_owner, cap.attempt_id)
            assert status == "available" and manifest is not None
            read_res = reader.observation_content(
                env.home, env.session_owner, cap.facts.group_id, "provider_attempt", cap.facts.attempt_ordinal
            )
            assert read_res.status == "available"
            strings = _collect_strings(read_res.content)
            assert not any(secret in s for s in strings)
            assert any(REDACTED_SECRET in s for s in strings)


async def test_compaction_admitted_and_direct_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both admitted compaction (SessionRequestAdmission.complete) and direct compaction fallback
    (CompactionPolicy with raw backend) classify as logical_owner_class='compaction' with exact identity."""
    messages = [
        Message(MessageRole.USER, [TextContent("summarize this work")]),
        Message(MessageRole.ASSISTANT, [TextContent("done")]),
    ]
    with _capture_env(tmp_path) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)
        sent: list[httpx.Request] = []

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (sent.append(req), ollama_ndjson_response("compact summary"))[1])
        ) as client:
            backend = OllamaBackend(model="qwen3:8b", base_url="http://127.0.0.1:11434", client=client, token_budget=8192)
            # Admitted compaction path
            admission = SessionRequestAdmission(
                estimate=lambda _m, _t: 50,
                budget=lambda: 8192,
                begin_attempt=lambda _m, _e: None,
                backend=backend,
                inference_span=lambda _b: SpanHandle(),
                capture_recorder=env.session_recorder,
            )
            policy_admitted = CompactionPolicy(admission, capture_recorder=env.session_recorder)
            summary_1 = await policy_admitted.summarize_chunked(messages)
            assert summary_1 == "compact summary"

            # Direct compaction fallback path (raw CompletionBackend, not SessionRequestAdmission)
            policy_direct = CompactionPolicy(backend, capture_recorder=env.session_recorder)
            summary_2 = await policy_direct.summarize_chunked(messages)
            assert summary_2 == "compact summary"

        assert len(sent) == 2 and len(spy.calls) == 2
        assert spy.wait_all() == ["available", "available"]
        for req, cap in zip(sent, spy.calls, strict=True):
            assert req.content == cap.body_bytes
            assert req.content is cap.body_obj
            assert cap.owner == env.session_owner
            assert cap.facts.logical_owner_class == "compaction"
            assert cap.facts.endpoint_class == "chat"
        assert spy.calls[0].attempt_id != spy.calls[1].attempt_id
        assert spy.calls[0].facts.group_id != spy.calls[1].facts.group_id


async def test_memory_reconciliation_project_owner_without_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Automatic memory reconciliation uses stable pseudonymous ProjectOwner (no session directory
    needed) and classifies as logical_owner_class='memory'."""
    with _capture_env(tmp_path, with_session=False) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)
        sent: list[httpx.Request] = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (sent.append(req), ollama_ndjson_response("memory update"))[1])
        ) as client:
            backend = OllamaBackend(model="qwen3:8b", base_url="http://127.0.0.1:11434", client=client, token_budget=4096)
            admission = SessionRequestAdmission(
                estimate=lambda *_: 0, budget=lambda: 4096, begin_attempt=lambda *_: None,
                backend=backend, inference_span=lambda _: SpanHandle(),
            )
            resp = await complete_reconciliation(
                backend,
                "reconcile facts",
                CompletionRetryBudget(),
                admission=admission,
                project_id="my-secret-project-path",
                capture_home=env.home,
                capture_socket_path=env.socket_path,
            )
            assert resp.text == "memory update"

        assert len(sent) == 1 and len(spy.calls) == 1
        cap = spy.calls[0]
        expected_owner = ProjectOwner.for_project("my-secret-project-path")
        assert cap.owner == expected_owner
        assert not isinstance(cap.owner, SessionOwner)
        assert "my-secret-project-path" not in expected_owner.project_id
        assert sent[0].content == cap.body_bytes
        assert sent[0].content is cap.body_obj
        assert cap.facts.logical_owner_class == "memory"
        assert spy.wait_all() == ["available"]
        status, manifest = reader.attempt_manifest(env.home, expected_owner, cap.attempt_id)
        assert status == "available" and manifest is not None
        assert manifest.safe_facts["logical_owner_class"] == "memory"


async def test_normalized_subscription_proxy_uses_proxy_owner_without_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normalized subscription proxy runs with ProxyOwner(process_generation, request_id) and
    logical_owner_class='proxy_normalized' without any session directory."""
    with _capture_env(tmp_path, with_session=False) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)
        creds = named_account_credentials(env.home, "anthropic", "one")
        creds.save(
            OAuthTokens(access_token="sk-ant-oat01-proxy-token", refresh_token="rt-1", expires_at=4_000_000_000)
        )
        await asyncio.to_thread(creds.store.set_default, creds.account)

        sent: list[httpx.Request] = []
        upstream_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (sent.append(req), anthropic_sse_response("proxy-ok"))[1])
        )

        def factory(provider: str, model: str, **kwargs: Any):
            assert provider == "claude"
            creds = kwargs["account_runtime"].credentials("claude", kwargs["account"])
            backend = AnthropicBackend(
                model=model,
                token_store=creds,
                client=upstream_client,
                registered_account_only=True,
                oauth_compat_setting=False,
            )
            return backend, model

        try:
            async with ProxyRuntime(
                env.home,
                factory=factory,
                capture_enabled=True,
                capture_socket_path=env.socket_path,
            ) as descriptor_path:
                descriptor = json.loads(descriptor_path.read_text())
                host_port = descriptor["base_url"].removeprefix("http://")
                host, port_s = host_port.split(":")
                body = json.dumps({
                    "model": "claude:one/claude-sonnet-4-6",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi from proxy"}],
                }).encode("utf-8")
                reader_io, writer_io = await asyncio.open_connection(host, int(port_s))
                try:
                    req_raw = (
                        f"POST /v1/messages HTTP/1.1\r\n"
                        f"Host: {host_port}\r\n"
                        f"Authorization: Bearer {descriptor['bearer']}\r\n"
                        f"anthropic-version: 2023-06-01\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(body)}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("ascii") + body
                    writer_io.write(req_raw)
                    await writer_io.drain()
                    raw_resp = await reader_io.read()
                    assert raw_resp.startswith(b"HTTP/1.1 200 OK\r\n")
                finally:
                    writer_io.close()
                    await writer_io.wait_closed()
        finally:
            await upstream_client.aclose()

        assert len(sent) == 1 and len(spy.calls) == 1
        cap = spy.calls[0]
        assert isinstance(cap.owner, ProxyOwner)
        assert cap.owner.process_generation == process_generation()
        assert cap.owner.request_id == cap.facts.group_id
        assert sent[0].content == cap.body_bytes
        assert sent[0].content is cap.body_obj
        assert cap.facts.logical_owner_class == "proxy_normalized"
        assert cap.facts.endpoint_class == "messages"
        assert spy.wait_all() == ["available"]
        status, manifest = reader.attempt_manifest(env.home, cap.owner, cap.attempt_id)
        assert status == "available" and manifest is not None
        assert manifest.safe_facts["logical_owner_class"] == "proxy_normalized"


@pytest.mark.parametrize("replay_kind", ["connect", "auth", "transient"])
async def test_raw_codex_proxy_each_passthrough_iteration_distinct_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay_kind: str
) -> None:
    """Raw Codex proxy emits a distinct attempt per passthrough iteration (connect/auth/transient
    replay), shares group_id, preserves exact byte and object identity, and excludes refresh HTTP."""
    with _capture_env(tmp_path, with_session=False) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)
        credentials = named_account_credentials(env.home, "codex", "fixture")
        credentials.save(
            OAuthTokens(
                access_token=codex_jwt("acct-codex-1"),
                refresh_token="codex-raw-refresh-token",
                expires_at=4_000_000_000,
            ),
        )

        model_requests: list[httpx.Request] = []
        refresh_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth/token" in str(request.url):
                refresh_requests.append(request)
                return httpx.Response(
                    200,
                    json={
                        "access_token": codex_jwt("acct-codex-1"),
                        "refresh_token": "codex-raw-refresh-token-2",
                        "expires_in": 3600,
                    },
                )
            model_requests.append(request)
            if len(model_requests) == 1:
                if replay_kind == "connect":
                    raise httpx.ConnectError("simulated connect failure", request=request)
                if replay_kind == "auth":
                    return httpx.Response(401, headers={"content-length": "0"}, content=b"")
                return httpx.Response(503, headers={"content-length": "0"}, content=b"")
            return codex_sse_response("raw-ok")

        raw_payload = json.dumps({
            "model": "gpt-5.4",
            "stream": True,
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "raw replay"}]}],
        }).encode("utf-8")
        writer = FakeStreamWriter()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            wire = CodexWire(
                credentials,
                _client=client,
                capture_home=env.home,
                capture_socket_path=env.socket_path,
            )
            await wire.exchange(raw_payload, writer, lambda: False, request_id=f"req_raw_{replay_kind}")  # type: ignore[arg-type]

        assert len(model_requests) == 2
        if replay_kind == "auth":
            assert len(refresh_requests) == 1
        assert len(spy.calls) == 2  # OAuth refresh never invokes recorder!
        assert spy.wait_all() == ["available", "available"]

        for ordinal, (req, cap) in enumerate(zip(model_requests, spy.calls, strict=True)):
            assert isinstance(cap.owner, ProxyOwner)
            assert cap.owner.request_id == f"req_raw_{replay_kind}"
            assert req.content == raw_payload == cap.body_bytes
            assert req.content is raw_payload is cap.body_obj
            assert cap.facts.logical_owner_class == "proxy_raw"
            assert cap.facts.endpoint_class == "raw_proxy"
            assert cap.facts.attempt_ordinal == ordinal
            assert cap.facts.group_id == f"req_raw_{replay_kind}"
            status, manifest = reader.attempt_manifest(env.home, cap.owner, cap.attempt_id)
            assert status == "available" and manifest is not None
        assert spy.calls[0].attempt_id != spy.calls[1].attempt_id


async def test_codex_websearch_classified_as_model_tool_and_ddg_excluded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex web search classifies explicitly as logical_owner_class='model_tool',
    endpoint_class='websearch', kind='provider_attempt' with exact byte/object identity, while
    DuckDuckGo fallback never invokes the capture recorder."""
    with _capture_env(tmp_path) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)
        ws_creds = named_account_credentials(env.home, "codex", "wsacct")
        account = ws_creds.account
        ws_creds.save(
            OAuthTokens(
                access_token=codex_jwt("acct-ws-1"),
                refresh_token="codex-ws-refresh",
                expires_at=4_000_000_000,
            ),
        )

        sent: list[httpx.Request] = []

        def ws_handler(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            events = [
                {"type": "response.output_text.delta", "delta": "search answer"},
                {"type": "response.completed", "response": {"status": "completed", "output": []}},
            ]
            body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events).encode()
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

        real_client = httpx.AsyncClient

        def mock_client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(ws_handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr("zeta.tools._web_clients.httpx.AsyncClient", mock_client_factory)

        # Both dispatches must enter tool execution before either resolves its recorder.
        rendezvous = threading.Barrier(2)

        class _AcctCtx:
            def __init__(self, *, concurrent: bool = False) -> None:
                self.concurrent = concurrent

            def backend_kwargs(self, provider: str, model: str | None = None) -> dict[str, object]:
                assert provider == "codex"
                if self.concurrent:
                    self.concurrent = False
                    rendezvous.wait(timeout=hang_guard(10))
                return {"home": env.home, "account": account}

        second_dir = env.home / "sessions" / "sess-root-2"
        second_dir.mkdir()
        create_incarnation(second_dir)
        second_recorder = SettlingRecorder(ObservationRecorder.capture(env.home, second_dir.name))
        assert second_recorder is not None

        async with AsyncExitStack() as resources:
            loops: list[AgentLoop] = []
            recorders = (env.session_recorder, second_recorder)
            session_dirs = (second_dir.with_name(env.session_owner.source_session_id), second_dir)
            for recorder, session_dir in zip(recorders, session_dirs, strict=True):
                conv_store = ConversationStore(session_dir, cwd=str(tmp_path))
                resources.callback(conv_store.close)
                skills = SkillCatalog.empty()
                registry = ToolRegistry(
                    tmp_path,
                    session_store=conv_store,
                    register_builtin=False,
                    skill_catalog=skills,
                    account_context=_AcctCtx(concurrent=True),
                )
                websearch.register(registry)
                loop = AgentLoop(
                    FakeBackend([]), conv_store, registry=registry, skill_catalog=skills,
                    capture_recorder=recorder,
                )
                resources.push_async_callback(loop.close)
                loops.append(loop)

            queries = ("zeta telemetry session one", "zeta telemetry session two")
            calls = [ToolCall(f"call_ws_{i}", "websearch", {"query": query}) for i, query in enumerate(queries)]
            results = await asyncio.wait_for(
                asyncio.gather(*(
                    execute_owned_tool(loop, call, validated_tool_result)
                    for loop, call in zip(loops, calls, strict=True)
                )),
                timeout=hang_guard(15),
            )
            for res in results:
                assert not res.is_error, res.content
                assert res.structured_content["backend"] == "codex"

            assert len(sent) == len(spy.calls) == 2
            owners_by_query = dict(zip(queries, (recorder.owner for recorder in recorders), strict=True))
            assert spy.wait_all() == ["available", "available"]
            sent_bodies = {request.content: request.content for request in sent}
            for cap in spy.calls:
                query = json.loads(cap.body_bytes)["input"][0]["content"][0]["text"]
                assert cap.owner == owners_by_query.pop(query)
                assert sent_bodies[cap.body_bytes] is cap.body_obj
                assert cap.facts.logical_owner_class == "model_tool"
                assert cap.facts.endpoint_class == "websearch"
                assert cap.facts.kind == "provider_attempt"
                status, manifest = reader.attempt_manifest(env.home, cap.owner, cap.attempt_id)
                assert status == "available" and manifest is not None
                assert manifest.safe_facts["logical_owner_class"] == "model_tool"
                assert manifest.safe_facts["endpoint_class"] == "websearch"

            # Bare registry execution does not inherit the session's recorder.
            bare = await loops[0].tool_registry.execute(
                ToolCall("call_ws_bare", "websearch", {"query": "bare registry"}),
            )
            assert bare["structuredContent"]["backend"] == "codex"
            assert len(spy.calls) == 2, "bare registry execution must not capture"

            web_clients = SessionWebClients()
            resources.push_async_callback(web_clients.close)
            shaped = await websearch._websearch(
                SimpleNamespace(account_context=_AcctCtx(), web_clients=web_clients),
                {"query": "registry-shaped caller"}, AbortSignal(),
            )
            assert shaped["structuredContent"]["backend"] == "codex"
            assert len(sent) == 4 and len(spy.calls) == 2

            # Direct codex.search with explicit scope also classifies as model_tool.
            with logical_call_scope(
                recorder=ObservationRecorder.for_owner(env.home, ProjectOwner.for_project("ws-direct")),
                logical_owner_class="session",
                socket_path=env.socket_path,
            ):
                direct_res = await codex_websearch.search(
                    "direct query", AbortSignal(), home=env.home, account=account, web_clients=web_clients
                )
                assert direct_res.answer == "search answer"
            assert len(spy.calls) == 3
            assert spy.calls[2].facts.logical_owner_class == "model_tool"
            assert spy.calls[2].facts.endpoint_class == "websearch"
            assert spy.wait_all() == ["available", "available", "available"]

            # generate_image uses the same side-call helper under its own endpoint class.
            png = base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAwS2OUAAAAABJRU5ErkJggg=="
            )
            image_done = {"type": "image_generation_call", "status": "completed", "result": base64.b64encode(png).decode()}
            image_sse = "".join(f"data: {json.dumps(ev)}\n\n" for ev in (
                {"type": "response.output_item.done", "item": image_done},
                {"type": "response.completed", "response": {"status": "completed"}},
            )).encode()
            monkeypatch.setattr(
                "zeta.tools._web_clients.httpx.AsyncClient",
                lambda *a, **kw: real_client(*a, **{**kw, "transport": httpx.MockTransport(
                    lambda _request: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=image_sse)
                )}),
            )
            with logical_call_scope(
                recorder=ObservationRecorder.for_owner(env.home, ProjectOwner.for_project("img-direct")),
                logical_owner_class="session",
                socket_path=env.socket_path,
            ):
                image_clients = SessionWebClients()
                resources.push_async_callback(image_clients.close)
                image = await codex_image.generate(
                    "a teal pixel", AbortSignal(), image_clients, home=env.home, account=account
                )
                assert image.data == png
            assert len(spy.calls) == 4
            image_cap = spy.calls[3]
            assert image_cap.facts.endpoint_class == "image_generation"
            assert image_cap.facts.logical_owner_class == "model_tool"
            assert spy.wait_all() == ["available"] * 4
            status, manifest = reader.attempt_manifest(env.home, image_cap.owner, image_cap.attempt_id)
            assert status == "available" and manifest is not None
            assert manifest.safe_facts["endpoint_class"] == "image_generation"

            # DuckDuckGo fallback never invokes capture, even in a recorded session.
            def ddg_handler(request: httpx.Request) -> httpx.Response:
                html = '<a class="result__a" href="https://example.com/a">Example</a><a class="result__snippet">Snippet</a>'
                return httpx.Response(200, headers={"content-type": "text/html"}, text=html)

            monkeypatch.setattr(
                "zeta.tools._web_clients.httpx.AsyncClient",
                lambda *a, **kw: real_client(*a, **{**kw, "transport": httpx.MockTransport(ddg_handler)}),
            )

            async def _no_codex(*_args: Any, **_kwargs: Any):
                raise CodexLoginRequiredError("no login")

            monkeypatch.setattr(codex_websearch, "search", _no_codex)
            ddg_res = await execute_owned_tool(
                loops[0], ToolCall("call_ws_ddg", "websearch", {"query": "ddg fallback"}), validated_tool_result,
            )
            assert ddg_res.structured_content["backend"] == "duckduckgo"
            assert len(spy.calls) == 4


async def test_recovery_probes_use_probe_owner_and_exclude_account_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery probes classify as ProbeOwner + logical_owner_class='probe' + endpoint_class='probe'
    across Anthropic, Codex, and Ollama, while account-usage pre-checks never invoke the recorder."""
    with _capture_env(tmp_path, with_session=False) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)
        claude_creds = named_account_credentials(env.home, "anthropic", "probeacct")
        claude_creds.save(
            OAuthTokens(access_token="sk-ant-oat01-probe", refresh_token="rt-probe", expires_at=4_000_000_000),
        )

        usage_hits: list[httpx.Request] = []
        probe_hits: list[httpx.Request] = []

        def anthropic_probe_handler(request: httpx.Request) -> httpx.Response:
            if "usage" in str(request.url):
                usage_hits.append(request)
                return httpx.Response(200, json={"five_hour": {"utilization": 10.0, "resets_at": "2030-01-01T00:00:00Z"}})
            probe_hits.append(request)
            return anthropic_sse_response("x")

        async with httpx.AsyncClient(transport=httpx.MockTransport(anthropic_probe_handler)) as client:
            anthropic_backend = AnthropicBackend(
                model="claude-sonnet-4-6",
                token_store=claude_creds,
                client=client,
                diagnostics_path=tmp_path / "p-anth.jsonl",
                oauth_compat_setting=False,
            )
            assert await probe_readiness(
                anthropic_backend, capture_home=env.home, capture_socket_path=env.socket_path
            ) is Readiness.READY

        assert len(usage_hits) == 1
        assert len(probe_hits) == 1
        assert len(spy.calls) == 1  # usage pre-check excluded!
        expected_anthropic_owner = probe_owner(anthropic_backend)
        assert isinstance(expected_anthropic_owner, ProbeOwner)
        assert spy.calls[0].owner == expected_anthropic_owner
        assert probe_hits[0].content is spy.calls[0].body_obj
        assert spy.calls[0].facts.logical_owner_class == "probe"
        assert spy.calls[0].facts.endpoint_class == "probe"
        assert spy.calls[0].handle.wait(timeout=hang_guard(20)).status == "available"

        # Codex probe
        codex_hits: list[httpx.Request] = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (codex_hits.append(req), codex_sse_response("x"))[1])
        ) as client:
            codex_backend = CodexBackend(
                model="gpt-5.4",
                token_store=FakeCodexCredential(tmp_path),
                client=client,
                diagnostics_path=tmp_path / "p-codex.jsonl",
            )
            assert await probe_readiness(
                codex_backend, capture_home=env.home, capture_socket_path=env.socket_path
            ) is Readiness.READY
        assert len(codex_hits) == 1 and len(spy.calls) == 2
        assert codex_hits[0].content is spy.calls[1].body_obj
        assert spy.calls[1].facts.logical_owner_class == "probe"
        assert spy.calls[1].facts.endpoint_class == "probe"
        assert spy.calls[1].handle.wait(timeout=hang_guard(20)).status == "available"

        # Ollama probe (includes num_ctx and num_predict=1)
        ollama_hits: list[httpx.Request] = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (ollama_hits.append(req), ollama_ndjson_response("x"))[1])
        ) as client:
            ollama_backend = OllamaBackend(
                model="qwen3:8b", base_url="http://127.0.0.1:11434", client=client, token_budget=16_384
            )
            assert await probe_readiness(
                ollama_backend, capture_home=env.home, capture_socket_path=env.socket_path
            ) is Readiness.READY
        assert len(ollama_hits) == 1 and len(spy.calls) == 3
        assert ollama_hits[0].content is spy.calls[2].body_obj
        assert json.loads(ollama_hits[0].content)["options"] == {"num_ctx": 16_384, "num_predict": 1}
        assert spy.calls[2].facts.logical_owner_class == "probe"
        assert spy.calls[2].facts.endpoint_class == "probe"

        assert spy.wait_all() == ["available", "available", "available"]
        for cap in spy.calls:
            status, manifest = reader.attempt_manifest(env.home, cap.owner, cap.attempt_id)
            assert status == "available" and manifest is not None
            assert manifest.safe_facts["logical_owner_class"] == "probe"
            assert manifest.safe_facts["endpoint_class"] == "probe"


async def test_codex_transport_stream_direct_and_scheduled_recovery_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct CodexResponsesTransport.stream and ProviderRecoveryCoordinator scheduled probes
    capture exact frozen bytes with explicit provenance and object identity."""
    with _capture_env(tmp_path) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)
        payload = json.dumps({"model": "gpt-5.4", "stream": True, "input": []}).encode("utf-8")
        direct_reqs: list[httpx.Request] = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: (direct_reqs.append(req), codex_sse_response("direct"))[1])
        ) as client:
            with logical_call_scope(
                recorder=env.session_recorder,
                logical_owner_class="session",
                socket_path=env.socket_path,
            ):
                async with CodexResponsesTransport.stream(
                    client,
                    "https://chatgpt.com/backend-api/codex/responses",
                    {"authorization": "Bearer secret-direct-tok"},
                    "sess-direct-1",
                    payload,
                ) as response:
                    assert response.status_code == 200
        assert len(direct_reqs) == 1 and len(spy.calls) == 1
        assert direct_reqs[0].content is payload is spy.calls[0].body_obj
        assert spy.calls[0].facts.endpoint_class == "responses"
        assert spy.calls[0].facts.logical_owner_class == "session"
        assert spy.calls[0].handle.wait(timeout=hang_guard(20)).status == "available"

        # ProviderRecoveryCoordinator scheduled probe captures under ProbeOwner.
        activated = asyncio.Event()
        sched_reqs: list[httpx.Request] = []
        coordinator = ProviderRecoveryCoordinator(
            capture_home=env.home,
            capture_socket_path=env.socket_path,
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: (sched_reqs.append(req), ollama_ndjson_response("ok"))[1])
            ) as client:
                ollama = OllamaBackend(
                    model="qwen3:8b", base_url="http://127.0.0.1:11434", client=client, token_budget=8192
                )
                now = coordinator.wall()
                from datetime import timedelta

                coordinator.subscribe(
                    ("ollama", ollama.base_url),
                    "run-1",
                    ollama,
                    deadline=(now + timedelta(seconds=10)).isoformat(),
                    schedule=RecoverySchedule(now.isoformat(), 0),
                    activate=lambda _s: asyncio.sleep(0, result=activated.set()),
                    update=lambda _s, _expired: asyncio.sleep(0),
                )
                await asyncio.wait_for(activated.wait(), timeout=hang_guard(10))
        finally:
            await coordinator.close()

        assert len(sched_reqs) == 1 and len(spy.calls) == 2
        sched_cap = spy.calls[1]
        assert isinstance(sched_cap.owner, ProbeOwner)
        assert sched_reqs[0].content is sched_cap.body_obj
        assert sched_cap.facts.logical_owner_class == "probe"
        assert sched_cap.facts.endpoint_class == "probe"
        assert sched_cap.handle.wait(timeout=hang_guard(20)).status == "available"


async def test_excluded_control_plane_sends_never_invoke_recorder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Credential refresh, account usage, and Ollama /api/show never invoke begin_final_body even
    when a logical_call_scope is active."""
    with _capture_env(tmp_path) as env:
        spy = _CaptureSpy(monkeypatch, socket_path=env.socket_path)

        with logical_call_scope(
            recorder=env.session_recorder,
            logical_owner_class="session",
            socket_path=env.socket_path,
        ):
            # 1. Anthropic OAuth token refresh
            anth_driver = AnthropicCredentialDriver()
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda _req: httpx.Response(
                        200,
                        json={"access_token": "new-a", "refresh_token": "ref-a2", "expires_in": 3600},
                    )
                )
            ) as client:
                refreshed = await anth_driver.refresh("ref-a", client)
                assert refreshed.access_token == "new-a"

            # 2. Codex OAuth token refresh
            codex_driver = CodexCredentialDriver()
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda _req: httpx.Response(
                        200,
                        json={"access_token": "new-c", "refresh_token": "ref-c2", "expires_in": 3600},
                    )
                )
            ) as client:
                refreshed = await codex_driver.refresh("ref-c", client)
                assert refreshed.access_token == "new-c"

            # 3. Account usage request
            usage_creds = named_account_credentials(env.home, "anthropic", "usageonly")
            usage_creds.save(
                OAuthTokens(access_token="tok-u", refresh_token="ref-u", expires_at=4_000_000_000),
            )
            usage = AccountUsage(usage_creds.store)
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={}))
            ) as client:
                resp = await usage._request(usage_creds.account, client)
                assert resp.status_code == 200

            # 4. Ollama /api/show
            real_sync_client = httpx.Client
            monkeypatch.setattr(
                "zeta.providers.ollama.httpx.Client",
                lambda *a, **kw: real_sync_client(
                    *a,
                    **{
                        **kw,
                        "transport": httpx.MockTransport(
                            lambda _req: httpx.Response(
                                200, json={"model_info": {"qwen3.context_length": 32768}}
                            )
                        ),
                    },
                ),
            )
            assert model_context_window("qwen3:8b", "http://127.0.0.1:11434") == 32768

        assert spy.calls == []


async def test_transport_starts_without_waiting_for_receiver_transform_or_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider HTTP transport starts and completes immediately even when the capture receiver
    is stalled before admission or when begin_final_body fails."""
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    session_dir = home / "sessions" / "sess-nonblock"
    session_dir.mkdir(parents=True)
    create_incarnation(session_dir)
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "sess-nonblock"))
    assert recorder is not None

    def check_liveness(owner: CaptureOwner, capture_home: Path) -> str:
        assert threading.current_thread() is not provider_thread, "capture checked session paths on the provider thread"
        checked_off_loop.set()
        return owner_liveness(owner, capture_home)

    provider_thread = threading.current_thread()
    checked_off_loop = threading.Event()
    monkeypatch.setattr("zeta.telemetry.capture_client.owner_liveness", check_liveness)

    # Create a stalled AF_UNIX listener that accepts connections and never replies.
    stalled_sock_path = short_socket_path(tmp_path, "stall")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(stalled_sock_path))
    listener.listen(4)
    accepted: list[socket.socket] = []
    stop_accept = threading.Event()

    def _accept_and_hold() -> None:
        listener.settimeout(0.05)
        while not stop_accept.is_set():
            try:
                conn, _ = listener.accept()
                accepted.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break

    t = threading.Thread(target=_accept_and_hold, daemon=True)
    t.start()
    try:
        spy = _CaptureSpy(monkeypatch, socket_path=stalled_sock_path)
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return anthropic_sse_response("fast-reply")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = AnthropicBackend(
                model="claude-sonnet-4-6",
                token_store=AnthropicApiKeyCredential("sk-ant-api03-test"),
                client=client,
                diagnostics_path=tmp_path / "nb-diag.jsonl",
                oauth_compat_setting=False,
            )
            with logical_call_scope(
                recorder=recorder,
                logical_owner_class="session",
                socket_path=stalled_sock_path,
            ):
                run = backend.complete(
                    [Message(MessageRole.USER, [TextContent("nonblocking")])],
                    [],
                    control=CompletionControl(None, ResetPolicy.NO_RESET, CompletionRetryBudget(), None),
                )
                events = [ev async for ev in run]
                assert any(ev.type.name == "MESSAGE_END" for ev in events)

        assert len(requests) == 1
        assert len(spy.calls) == 1
        assert checked_off_loop.wait(hang_guard(10)), "capture did not check session paths off-loop"
        # Capture cannot finish while the receiver is stalled.
        assert not spy.calls[0].handle.done
        spy.calls[0].handle.cancel()
        assert spy.calls[0].handle.wait(timeout=hang_guard(10)).status == "cancelled"

        # Also prove capture failure never blocks or alters provider sends.
        def _boom(*_args: Any, **_kwargs: Any):
            raise RuntimeError("simulated telemetry failure")

        monkeypatch.setattr(ObservationRecorder, "begin_final_body", _boom)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _req: codex_sse_response("isolated-ok"))
        ) as client:
            codex_backend = CodexBackend(
                model="gpt-5.4",
                token_store=FakeCodexCredential(tmp_path),
                client=client,
                diagnostics_path=tmp_path / "iso-diag.jsonl",
            )
            with logical_call_scope(recorder=recorder, logical_owner_class="session"):
                run = codex_backend.complete(
                    [Message(MessageRole.USER, [TextContent("still works")])],
                    [],
                    control=CompletionControl(None, ResetPolicy.NO_RESET, CompletionRetryBudget(), None),
                )
                events = [ev async for ev in run]
                assert any(ev.type.name == "MESSAGE_END" for ev in events)
    finally:
        stop_accept.set()
        listener.close()
        t.join(timeout=hang_guard(10))
        for conn in accepted:
            conn.close()
        if stalled_sock_path.exists():
            stalled_sock_path.unlink()


def test_attempt_output_is_discarded_when_attempt_setup_fails_after_it_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.telemetry.attempt_output import drain_capture
    from zeta.telemetry.final_body import observe_final_body

    def accept_body(_recorder, _owner, _attempt, lease, _facts, **_kwargs) -> None:
        lease.release()

    def fault(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated fault after the attempt output opened")

    # test-contract: seam the body upload is accepted; the attempt operation fails after the output opened.
    monkeypatch.setattr(ObservationRecorder, "begin_final_body", accept_body)
    monkeypatch.setattr(ObservationRecorder, "begin_operation", fault)
    recorder = ObservationRecorder(tmp_path, SessionOwner("session", "a" * 32))
    with logical_call_scope(recorder=recorder, logical_owner_class="session") as call:
        output = observe_final_body(
            b"{}", endpoint_class="messages", serializer_version="v1", adapter="anthropic",
            provider="anthropic", model=None,
        )
        assert output is None
        assert drain_capture(hang_guard()), "a failed attempt setup leaked its output's live slot and drain hold"
        assert call is not None and call.output is None
