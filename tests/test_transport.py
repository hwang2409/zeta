import asyncio
import gc
import json
import threading
import weakref
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console

import zeta.providers.stream_diagnostics as stream_diagnostics_module
from tests.support.owned import hang_guard
from zeta.codex import CodexHTTPError, CodexStreamError
from zeta.protocol.types import (
    ErrorInfo,
)
from zeta.providers.anthropic_errors import AnthropicStreamError
from zeta.providers.completion import retryable_provider_error
from zeta.providers.transport import (
    HTTPClientLease,
    LocalEffectClosedError,
    ProviderLocalEffects,
    build_response_error,
    cleanup_transport,
    close_transport_resources,
)
from zeta.tui import loop_errors as loop_errors_module
from zeta.tui.loop_errors import run_prompt_toolkit


class _PartialErrorBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.finished = asyncio.Event()
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"partial provider error"
        await self.finished.wait()

    async def aclose(self) -> None:
        self.closed.set()


@pytest.mark.asyncio


@pytest.mark.asyncio
async def test_response_error_body_is_bounded_and_keeps_response_metadata() -> None:
    request = httpx.Request("POST", "https://test.invalid")
    response = httpx.Response(
        503,
        headers={"retry-after": "2"},
        content=b"x" * 9000,
        request=request,
    )

    error = await build_response_error(
        response,
        lambda status, body, headers: RuntimeError(
            f"{status}:{len(body)}:{headers['retry-after']}"
        ),
    )

    assert str(error) == "503:8192:2"


@pytest.mark.asyncio
async def test_transport_close_survives_overlapping_cancellation() -> None:
    started = [asyncio.Event(), asyncio.Event()]
    close_tasks: list[asyncio.Task[None]] = []

    async def block(index: int) -> None:
        task = asyncio.current_task()
        assert task is not None
        close_tasks.append(task)
        started[index].set()
        await asyncio.wait_for(asyncio.Event().wait(), 10)

    async def cancel_then_close() -> None:
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        except asyncio.CancelledError:
            await asyncio.wait_for(close_transport_resources(block(0), block(1)), 10)

    owner = asyncio.create_task(cancel_then_close())
    await asyncio.wait_for(asyncio.sleep(0), 10)
    owner.cancel()
    asyncio.get_running_loop().call_soon(owner.cancel)

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(owner, 10)
    await asyncio.wait_for(asyncio.sleep(0), 10)

    assert all(event.is_set() for event in started)
    assert all(task.done() for task in close_tasks)
    assert not set(close_tasks) & asyncio.all_tasks()
    close_refs = [weakref.ref(task) for task in close_tasks]
    close_tasks.clear()
    gc.collect()
    assert all(
        reference() is None or reference().done()  # type: ignore[union-attr]
        for reference in close_refs
    )


@pytest.mark.asyncio
async def test_detached_close_failure_reaches_loop_diagnostics() -> None:
    loop = asyncio.get_running_loop()
    contexts: list[dict[str, object]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))
    owner_ready = asyncio.Event()

    async def failed_close() -> None:
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        except asyncio.CancelledError:
            raise RuntimeError("detached close canary") from None

    async def cancel_then_close() -> None:
        owner_ready.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        except asyncio.CancelledError:
            await asyncio.wait_for(close_transport_resources(failed_close()), 10)

    try:
        owner = asyncio.create_task(cancel_then_close())
        await asyncio.wait_for(owner_ready.wait(), 10)
        owner.cancel()
        await asyncio.wait_for(owner, 10)
        callbacks_flushed = loop.create_future()
        loop.call_soon(callbacks_flushed.set_result, None)
        await asyncio.wait_for(callbacks_flushed, 10)
    finally:
        loop.set_exception_handler(previous_handler)

    assert len(contexts) == 1
    assert contexts[0] == {
        "exception_type": "builtins.RuntimeError",
        "stage": "background_close",
        "index": 0,
        "primary_outcome": "success",
    }




@pytest.mark.asyncio


class _FailingCloseClient:
    async def aclose(self) -> None:
        raise RuntimeError("cleanup-secret-canary")


@pytest.mark.asyncio
async def test_cleanup_diagnostic_failure_preserves_primary_and_is_secret_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = ValueError("primary-provider-secret-canary")
    diagnostic_canary = "diagnostic-write-secret-canary"
    diagnostics: list[dict[str, object]] = []
    printed: list[object] = []

    async def fail_diagnostic_write(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(diagnostic_canary)

    monkeypatch.setattr(
        stream_diagnostics_module.StreamDiagnostics,
        "record_cleanup_failure",
        fail_diagnostic_write,
    )
    # test-contract: seam capture the real TUI handler's diagnostic record
    monkeypatch.setattr(
        loop_errors_module,
        "_schedule_diagnostic",
        lambda _path, record: diagnostics.append(record),
    )

    class PromptApplication:
        async def run_async(self, *, set_exception_handler: bool) -> BaseException | None:
            assert not set_exception_handler
            return await asyncio.wait_for(
                cleanup_transport(
                    stream_context=None,
                    response=None,
                    client=_FailingCloseClient(),
                    owns_client=True,
                    primary_exception=primary,
                    http_error_type=RuntimeError,
                    diagnostics_path=tmp_path / "provider.jsonl",
                    provider="test-provider",
                ),
                hang_guard(10),
            )

    session = SimpleNamespace(app=PromptApplication())
    app = SimpleNamespace(
        _print_event_row=lambda _event, row, **_kwargs: printed.append(row),
        _invalidate_prompt=lambda: None,
    )

    (result,) = await asyncio.wait_for(
        asyncio.gather(run_prompt_toolkit(session, app), return_exceptions=True), 10
    )

    assert result is primary
    assert diagnostic_canary not in repr(result)
    rendered_output = StringIO()
    console = Console(file=rendered_output, color_system=None, width=120)
    for unit in printed:
        console.print(unit)
    rendered = rendered_output.getvalue()
    logged = repr(diagnostics)
    assert printed and diagnostics
    assert diagnostic_canary not in rendered
    assert diagnostic_canary not in logged
    assert "primary-provider-secret-canary" not in rendered
    assert "primary-provider-secret-canary" not in logged


@pytest.mark.asyncio
async def test_cleanup_diagnostic_generator_exit_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[dict[str, object]] = []

    async def exit_diagnostic_write(*_args: object, **_kwargs: object) -> None:
        raise GeneratorExit

    monkeypatch.setattr(
        stream_diagnostics_module.StreamDiagnostics,
        "record_cleanup_failure",
        exit_diagnostic_write,
    )
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))
    primary = ValueError("primary-provider-secret-canary")
    try:
        with pytest.raises(GeneratorExit) as raised:
            await asyncio.wait_for(
                cleanup_transport(
                    stream_context=None,
                    response=None,
                    client=_FailingCloseClient(),
                    owns_client=True,
                    primary_exception=primary,
                    http_error_type=RuntimeError,
                    diagnostics_path=tmp_path / "provider.jsonl",
                    provider="test-provider",
                ),
                hang_guard(10),
            )
    finally:
        loop.set_exception_handler(previous_handler)

    assert raised.value.__cause__ is primary
    assert contexts == []


@pytest.mark.asyncio
async def test_cleanup_diagnostic_generator_exit_preserves_primary_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = asyncio.CancelledError()

    async def exit_diagnostic_write(*_args: object, **_kwargs: object) -> None:
        raise GeneratorExit

    monkeypatch.setattr(
        stream_diagnostics_module.StreamDiagnostics,
        "record_cleanup_failure",
        exit_diagnostic_write,
    )

    with pytest.raises(asyncio.CancelledError) as raised:
        await asyncio.wait_for(
            cleanup_transport(
                stream_context=None,
                response=None,
                client=_FailingCloseClient(),
                owns_client=True,
                primary_exception=primary,
                http_error_type=RuntimeError,
                diagnostics_path=tmp_path / "provider.jsonl",
                provider="test-provider",
            ),
            hang_guard(10),
        )

    assert raised.value is primary


@pytest.mark.asyncio
async def test_unwritable_cleanup_diagnostic_emits_sanitized_fallback(
    tmp_path: Path,
) -> None:
    blocked_parent = tmp_path / "not-a-directory"
    blocked_parent.write_text("file blocks directory creation")
    primary = ValueError("primary-provider-secret-canary")
    contexts: list[dict[str, object]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))
    try:
        result = await asyncio.wait_for(
            cleanup_transport(
                stream_context=None,
                response=None,
                client=_FailingCloseClient(),
                owns_client=True,
                primary_exception=primary,
                http_error_type=RuntimeError,
                diagnostics_path=blocked_parent / "provider.jsonl",
                provider="test-provider",
            ),
            hang_guard(10),
        )
    finally:
        loop.set_exception_handler(previous_handler)

    assert result is primary
    assert contexts == [
        {
            "exception_type": "builtins.OSError",
            "stage": "client_diagnostic",
            "index": 0,
            "primary_outcome": "error",
        }
    ]
    assert "primary-provider-secret-canary" not in repr(contexts)
    assert "cleanup-secret-canary" not in repr(contexts)


@pytest.mark.asyncio
async def test_detached_cleanup_diagnostics_are_bounded_when_writes_stall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_reports = asyncio.Event()
    started_reports = 0
    contexts: list[dict[str, object]] = []

    async def stalled_diagnostic_write(*_args: object, **_kwargs: object) -> None:
        nonlocal started_reports
        started_reports += 1
        await asyncio.wait_for(release_reports.wait(), 10)

    monkeypatch.setattr(
        stream_diagnostics_module.StreamDiagnostics,
        "record_cleanup_failure",
        stalled_diagnostic_write,
    )
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))

    async def flush_callbacks() -> None:
        for _ in range(2):
            flushed = loop.create_future()
            loop.call_soon(flushed.set_result, None)
            await asyncio.wait_for(flushed, 10)

    class CancelledFailingCloseClient:
        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def aclose(self) -> None:
            self.started.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 10)
            except asyncio.CancelledError:
                raise RuntimeError("cleanup-secret-canary") from None

    try:
        for index in range(17):
            client = CancelledFailingCloseClient()
            owner = asyncio.create_task(
                cleanup_transport(
                    stream_context=None,
                    response=None,
                    client=client,
                    owns_client=True,
                    primary_exception=None,
                    http_error_type=RuntimeError,
                    diagnostics_path=tmp_path / f"provider-{index}.jsonl",
                    provider="test-provider",
                )
            )
            await asyncio.wait_for(client.started.wait(), 10)
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(owner, 10)
            await asyncio.wait_for(flush_callbacks(), 10)

        assert started_reports == 16
        assert len(contexts) == 1
        assert contexts[0]["exception_type"] == "builtins.RuntimeError"
        assert contexts[0]["stage"] == "client_diagnostic_dropped"
        assert contexts[0]["index"] == 1
        assert "cleanup-secret-canary" not in repr(contexts)
    finally:
        release_reports.set()
        await asyncio.wait_for(flush_callbacks(), 10)
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_cleanup_diagnostic_is_secret_safe_and_written_off_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread = threading.get_ident()
    write_thread: list[int] = []
    write_started = threading.Event()
    real_write = stream_diagnostics_module.write_stream_diagnostic

    def observed_write(path: Path, record: object, **kwargs: object) -> None:
        write_thread.append(threading.get_ident())
        write_started.set()
        real_write(path, record, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        stream_diagnostics_module, "write_stream_diagnostic", observed_write
    )
    diagnostics_path = tmp_path / "provider.jsonl"
    primary = ValueError("primary-provider-secret-canary")

    outcome = await asyncio.wait_for(
        cleanup_transport(
            stream_context=None,
            response=None,
            client=_FailingCloseClient(),
            owns_client=True,
            primary_exception=primary,
            http_error_type=RuntimeError,
            diagnostics_path=diagnostics_path,
            provider="test-provider",
        ),
        hang_guard(10),
    )

    assert outcome is primary
    assert write_started.is_set()
    assert write_thread and write_thread[0] != loop_thread
    raw_record = diagnostics_path.read_text()
    record = json.loads(raw_record)
    assert "cleanup-secret-canary" not in raw_record
    assert "primary-provider-secret-canary" not in raw_record
    assert record["exception"] == "builtins.RuntimeError"
    assert record["stage"] == "client"
    assert record["index"] == 0
    assert record["primary_outcome"] == "error"


@pytest.mark.parametrize("status_code", [520, 521, 522, 523, 524, 529])
def test_cloudflare_transient_statuses_are_retryable(status_code: int) -> None:
    error = CodexHTTPError("provider failure", status_code=status_code)

    assert retryable_provider_error(error)


def test_wrapped_request_timeout_is_retryable() -> None:
    error = CodexHTTPError("request failed")
    error.__cause__ = TimeoutError()

    assert retryable_provider_error(error)


@pytest.mark.parametrize("status_code", [525, 526, 527, 528, 530, 400, 401, 404])
def test_non_retryable_statuses_stay_non_retryable(status_code: int) -> None:
    error = CodexHTTPError("provider failure", status_code=status_code)

    assert not retryable_provider_error(error)


def test_http_400_retry_hint_does_not_override_terminal_status() -> None:
    error = CodexHTTPError("overloaded", status_code=400)
    error.retryable = True

    assert not retryable_provider_error(error)


@pytest.mark.parametrize("code", ["auth_error", "permission_denied", "context_length_exceeded"])
def test_terminal_code_ignores_retryable_event_data(code: str) -> None:
    error = RuntimeError("terminal provider error")
    error.code = code

    assert not retryable_provider_error(error, {"retryable": True})


def test_http_429_remains_retryable() -> None:
    error = CodexHTTPError("rate limited", status_code=429)

    assert retryable_provider_error(error)


def test_server_error_code_is_retryable() -> None:
    error = RuntimeError("server_error: stream error")
    error.code = "server_error"

    assert retryable_provider_error(error)


@pytest.mark.parametrize(
    "error",
    [
        ErrorInfo("stream_error", "loop wording can change", retryable=True),
        AnthropicStreamError("anthropic wording can change", retryable=True),
        CodexStreamError("codex wording can change", retryable=True),
    ],
)
def test_early_stream_close_is_retryable(error: object) -> None:
    assert retryable_provider_error(error)


def test_other_stream_errors_are_not_retryable() -> None:
    assert not retryable_provider_error(
        ErrorInfo("stream_error", "provider disconnected")
    )


def test_server_error_with_permanent_4xx_status_is_not_retried() -> None:
    error = CodexHTTPError("server_error", status_code=400)
    error.code = "server_error"

    assert not retryable_provider_error(error)


@pytest.mark.parametrize("status_code", [400, 408, 409, 425, 429])
@pytest.mark.parametrize("code", [None, "server_error"])
def test_retry_precedence_for_4xx_statuses(
    status_code: int, code: str | None
) -> None:
    error = CodexHTTPError("provider failure", status_code=status_code)
    error.code = code

    assert retryable_provider_error(error) is (status_code != 400)


@pytest.mark.parametrize(
    "case",
    [
        "success",
        "error",
        "caller-cancelled-twice",
        "caller-cancelled-then-error",
        "close-joins-and-seals",
        "close-caller-cancelled",
        "close-joins-failing-write",
    ],
)
@pytest.mark.asyncio
async def test_provider_local_effects_lifecycle(case: str) -> None:
    owner = ProviderLocalEffects("fixture local write")
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    exited = threading.Event()

    def held_write(*, fail: bool = False) -> str:
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(hang_guard(10)), "local effect barrier timed out"
            if fail:
                raise OSError("disk full")
            return "committed"
        finally:
            exited.set()

    try:
        if case == "success":
            assert await asyncio.wait_for(owner.run(lambda: "ok"), hang_guard(10)) == "ok"
            assert owner.active_count == 0
            await asyncio.wait_for(owner.close(), hang_guard(10))
            assert owner.sealed
            return

        if case == "error":
            def boom() -> None:
                raise OSError("disk full")

            with pytest.raises(OSError, match="disk full"):
                await asyncio.wait_for(owner.run(boom), hang_guard(10))
            assert owner.active_count == 0
            return

        fail = case in {"caller-cancelled-then-error", "close-joins-failing-write"}
        run_task = asyncio.create_task(owner.run(held_write, fail=fail))
        await asyncio.wait_for(entered.wait(), hang_guard(10))
        assert owner.active_count == 1

        if case in {"caller-cancelled-twice", "caller-cancelled-then-error"}:
            run_task.cancel()
            await asyncio.sleep(0)
            run_task.cancel()
            await asyncio.sleep(0)
            assert not run_task.done()
            assert not exited.is_set()
            release.set()
            with pytest.raises(asyncio.CancelledError) as raised:
                await asyncio.wait_for(run_task, hang_guard(10))
            assert exited.is_set()
            assert owner.active_count == 0
            if case == "caller-cancelled-then-error":
                notes = getattr(raised.value, "__notes__", ())
                assert any("disk full" in note for note in notes)
            return

        close_first = asyncio.create_task(owner.close())
        close_second = asyncio.create_task(owner.close())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert owner.sealed
        assert not close_first.done()
        assert not close_second.done()

        if case == "close-joins-and-seals":
            invoked = False

            def late() -> None:
                nonlocal invoked
                invoked = True

            with pytest.raises(LocalEffectClosedError):
                await owner.run(late)
            assert not invoked
            release.set()
            await asyncio.wait_for(asyncio.gather(close_first, close_second), hang_guard(10))
            assert exited.is_set()
            assert await asyncio.wait_for(run_task, hang_guard(10)) == "committed"
            await asyncio.wait_for(owner.close(), hang_guard(10))
            return

        if case == "close-caller-cancelled":
            close_first.cancel()
            await asyncio.sleep(0)
            close_first.cancel()
            await asyncio.sleep(0)
            assert not close_first.done()
            assert not exited.is_set()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(close_first, hang_guard(10))
            assert exited.is_set()
            await asyncio.wait_for(close_second, hang_guard(10))
            assert await asyncio.wait_for(run_task, hang_guard(10)) == "committed"
            return

        # close-joins-failing-write
        release.set()
        await asyncio.wait_for(asyncio.gather(close_first, close_second), hang_guard(10))
        assert exited.is_set()
        with pytest.raises(OSError, match="disk full"):
            await asyncio.wait_for(run_task, hang_guard(10))
    finally:
        release.set()


@pytest.mark.parametrize(
    "case",
    [
        "past-attempt-bound-joined-by-backend-close",
        "sealed-close-preserves-401-without-writing",
        "reject-oserror-preserves-401",
    ],
)
@pytest.mark.asyncio
async def test_openai_compat_401_local_rejection_lifecycle(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.completion import ManualDeadlineClock
    from zeta.accounts.registry import AccountError
    from zeta.models.catalog import OpenAIModelMetadata
    from zeta.providers import must_complete_close, stream_attempt
    from zeta.providers.openai_compat import OpenAICompatBackend
    from zeta.providers.openai_errors import OpenAICompatError

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    exited = threading.Event()
    reject_calls: list[str] = []

    class _FakeStaticCredential:
        async def access_token(self) -> str:
            return "fixture-key"

        def login_required_error(self) -> AccountError:
            return AccountError("account openai:mem is unavailable; sign in again")

        def reject(self, key: str) -> None:
            reject_calls.append(key)
            if case == "reject-oserror-preserves-401":
                raise OSError("disk full")
            loop.call_soon_threadsafe(entered.set)
            try:
                assert release.wait(hang_guard(10)), "rejection barrier timed out"
            finally:
                exited.set()

    clock = ManualDeadlineClock()
    monkeypatch.setattr(must_complete_close, "CLOSE_CLOCK", clock)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(401, json={"error": {"message": "bad key"}})
        )
    ) as client:
        service = OpenAICompatBackend(
            model="openai:fixture/vendor/model",
            base_url="https://fixture.invalid/v1",
            capabilities=OpenAIModelMetadata(),
            client=client,
            credential=_FakeStaticCredential(),  # type: ignore[arg-type]
        )
        try:
            if case == "sealed-close-preserves-401-without-writing":
                await service._lease.close_local_effects()
                attempt = service.create_attempt([], [])
                try:
                    with pytest.raises(OpenAICompatError, match="unavailable") as raised:
                        await asyncio.wait_for(attempt.__anext__(), hang_guard(10))
                    assert raised.value.code == "auth_error"
                    assert raised.value.status_code == 401
                    assert reject_calls == []
                finally:
                    await asyncio.wait_for(attempt.aclose(), hang_guard(10))
                return

            if case == "reject-oserror-preserves-401":
                attempt = service.create_attempt([], [])
                try:
                    with pytest.raises(OpenAICompatError, match="unavailable") as raised:
                        await asyncio.wait_for(attempt.__anext__(), hang_guard(10))
                    assert raised.value.code == "auth_error"
                    assert raised.value.status_code == 401
                    assert reject_calls == ["fixture-key"]
                finally:
                    await asyncio.wait_for(attempt.aclose(), hang_guard(10))
                return

            # past-attempt-bound-joined-by-backend-close
            attempt = service.create_attempt([], [])
            reader = asyncio.create_task(attempt.__anext__())
            try:
                await asyncio.wait_for(entered.wait(), hang_guard(10))
                # HTTP borrow was released before the local rejection write began.
                assert service._lease._active_borrows == 0
                attempt_close = asyncio.create_task(attempt.aclose())
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not attempt_close.done()
                # Attempt close still respects its own 20 s bound without extending grace.
                clock.advance(clock.now() + stream_attempt.ATTEMPT_CLOSE_BOUND)
                with pytest.raises(RuntimeError, match="did not finish within 20 s"):
                    await asyncio.wait_for(attempt_close, hang_guard(10))
                assert not exited.is_set()
                # Backend close must still hold until the started local write exits.
                backend_close = asyncio.create_task(service.aclose())
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not backend_close.done()
                assert not exited.is_set()
                release.set()
                outcome = await asyncio.wait_for(backend_close, hang_guard(10))
                assert outcome.failures == ()
                assert exited.is_set()
                await asyncio.wait_for(asyncio.gather(reader, return_exceptions=True), hang_guard(10))
                assert reject_calls == ["fixture-key"]
            finally:
                release.set()
                if not reader.done():
                    reader.cancel()
                await asyncio.wait_for(asyncio.gather(reader, return_exceptions=True), hang_guard(10))
        finally:
            release.set()
            await asyncio.wait_for(service.aclose(), hang_guard(10))


@pytest.mark.asyncio
async def test_http_client_lease_aclose_owner_joins_local_effect_when_cancelled() -> None:
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    exited = threading.Event()

    def held() -> None:
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(hang_guard(10)), "lease local effect barrier timed out"
        finally:
            exited.set()

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200))
    ) as client:
        lease = HTTPClientLease(client)
        effect = asyncio.create_task(lease.run_local_effect(held))
        try:
            await asyncio.wait_for(entered.wait(), hang_guard(10))
            closing = asyncio.create_task(lease.aclose_owner())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not closing.done()
            closing.cancel()
            await asyncio.sleep(0)
            closing.cancel()
            await asyncio.sleep(0)
            assert not closing.done()
            assert not exited.is_set()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, hang_guard(10))
            assert exited.is_set()
            await asyncio.wait_for(effect, hang_guard(10))
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(effect, return_exceptions=True), hang_guard(10))
            await asyncio.wait_for(lease.aclose_owner(), hang_guard(10))


@pytest.mark.parametrize(
    "case",
    [
        "successful-report",
        "cancel-held-write",
        "close-failure",
        "sealed-admission",
        "repeated-close",
    ],
)
@pytest.mark.asyncio
async def test_provider_cleanup_diagnostic_lifecycle(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.providers.ollama import OllamaBackend

    loop = asyncio.get_running_loop()
    diagnostics_path = tmp_path / f"provider-{case}.jsonl"
    stream_started = asyncio.Event()
    close_entered = asyncio.Event()
    release_stream_close = asyncio.Event()
    write_entered = asyncio.Event()
    release_write = threading.Event()
    write_exited = threading.Event()
    write_calls: list[Path] = []
    report_calls: list[Path] = []
    real_write = stream_diagnostics_module.write_stream_diagnostic
    real_record = stream_diagnostics_module.StreamDiagnostics.record_cleanup_failure

    async def observed_record(path: Path, **kwargs: object) -> None:
        report_calls.append(path)
        await real_record(path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        stream_diagnostics_module.StreamDiagnostics,
        "record_cleanup_failure",
        observed_record,
    )

    class _FailingCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            stream_started.set()
            if case == "successful-report":
                yield b'{"message":{"role":"assistant","content":"ok"},"done":true}\n'
                return
            await asyncio.wait_for(asyncio.Event().wait(), hang_guard(10))

        async def aclose(self) -> None:
            close_entered.set()
            if case == "successful-report":
                raise RuntimeError("stream-close-secret-canary")
            if case == "sealed-admission":
                while not release_stream_close.is_set():
                    try:
                        await asyncio.wait_for(release_stream_close.wait(), hang_guard(10))
                    except asyncio.CancelledError:
                        continue
                raise RuntimeError("stream-close-secret-canary")
            try:
                await asyncio.wait_for(asyncio.Event().wait(), hang_guard(10))
            except asyncio.CancelledError:
                await asyncio.sleep(0)
                raise RuntimeError("stream-close-secret-canary") from None

    def observed_write(path: Path, record: object, **kwargs: object) -> bool:
        write_calls.append(path)
        if case in {"cancel-held-write", "close-failure", "repeated-close"}:
            loop.call_soon_threadsafe(write_entered.set)
            try:
                assert release_write.wait(hang_guard(10)), "diagnostic write barrier timed out"
                return real_write(path, record, **kwargs)  # type: ignore[arg-type]
            finally:
                write_exited.set()
        return real_write(path, record, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(stream_diagnostics_module, "write_stream_diagnostic", observed_write)

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_FailingCloseStream())

    real_async_client = httpx.AsyncClient
    owned_client = case == "close-failure"
    if owned_client:
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: real_async_client(**{**kw, "transport": httpx.MockTransport(handle)}),
        )
        client: httpx.AsyncClient | None = None
    else:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    backend = OllamaBackend(
        base_url="https://fixture.invalid",
        client=client,
        diagnostics_path=diagnostics_path,
    )
    if owned_client:
        orig_client_aclose = backend._lease.client.aclose

        async def failing_client_aclose() -> None:
            await orig_client_aclose()
            raise RuntimeError("client-close-secret-canary")

        monkeypatch.setattr(backend._lease.client, "aclose", failing_client_aclose)

    async def flush_callbacks() -> None:
        for _ in range(10):
            flushed = loop.create_future()
            loop.call_soon(flushed.set_result, None)
            await asyncio.wait_for(flushed, hang_guard(10))

    reader: asyncio.Task[object] | None = None
    attempt = backend.create_attempt([], [])
    try:
        if case == "successful-report":
            events = []
            while True:
                try:
                    events.append(await asyncio.wait_for(attempt.__anext__(), hang_guard(10)))
                except StopAsyncIteration:
                    break
            outcome = await asyncio.wait_for(backend.aclose(), hang_guard(10))
            assert outcome.failures == ()
            assert len(write_calls) == 1
            raw = diagnostics_path.read_text(encoding="utf-8")
            record = json.loads(raw)
            assert record["type"] == "provider_cleanup_failed"
            assert record["provider"] == "ollama"
            assert record["stage"] == "response"
            assert record["exception"] == "builtins.RuntimeError"
            assert "stream-close-secret-canary" not in raw
            return

        reader = asyncio.create_task(attempt.__anext__())
        await asyncio.wait_for(stream_started.wait(), hang_guard(10))
        attempt_close = asyncio.create_task(attempt.aclose())
        await asyncio.wait_for(close_entered.wait(), hang_guard(10))
        attempt_close.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(attempt_close, hang_guard(10))
        reader.cancel()
        await asyncio.wait_for(asyncio.gather(reader, return_exceptions=True), hang_guard(10))
        await flush_callbacks()
        if case == "sealed-admission":
            await asyncio.wait_for(backend._lease.close_local_effects(), hang_guard(10))
            release_stream_close.set()
            await asyncio.wait_for(flush_callbacks(), hang_guard(10))
            outcome = await asyncio.wait_for(backend.aclose(), hang_guard(10))
            assert outcome.failures == ()
            assert report_calls == [], (
                "diagnostic write was admitted after provider lease sealed"
            )
            assert write_calls == [], "diagnostic write was admitted after provider lease sealed"
            assert not diagnostics_path.exists()
            return

        assert backend._lease._active_borrows == 0
        assert not write_exited.is_set()

        await asyncio.wait_for(write_entered.wait(), hang_guard(10))
        assert not write_exited.is_set()

        if case == "cancel-held-write":
            backend_close = asyncio.create_task(backend.aclose())
            # test-contract: latency bounded negative window: close stays pending while the effect is held
            await asyncio.wait({backend_close}, timeout=0.2)
            assert not backend_close.done(), (
                "backend close returned while cleanup diagnostic write was still held"
            )
            assert not write_exited.is_set()
            release_write.set()
            outcome = await asyncio.wait_for(backend_close, hang_guard(10))
            assert outcome.failures == ()
            assert write_exited.is_set()
            raw = diagnostics_path.read_text(encoding="utf-8")
            record = json.loads(raw)
            assert record["type"] == "provider_cleanup_failed"
            assert record["cancelled"] is True
            assert "stream-close-secret-canary" not in raw
            return

        if case == "close-failure":
            backend_close = asyncio.create_task(backend.aclose())
            # test-contract: latency bounded negative window: close stays pending while the effect is held
            await asyncio.wait({backend_close}, timeout=0.2)
            assert not backend_close.done(), (
                "backend close with failing client returned before held diagnostic write drained"
            )
            assert not write_exited.is_set()
            release_write.set()
            outcome = await asyncio.wait_for(backend_close, hang_guard(10))
            assert write_exited.is_set()
            assert len(outcome.failures) == 1
            assert isinstance(outcome.failures[0].error, RuntimeError)
            raw = diagnostics_path.read_text(encoding="utf-8")
            assert json.loads(raw)["type"] == "provider_cleanup_failed"
            assert "stream-close-secret-canary" not in raw
            assert "client-close-secret-canary" not in raw
            return

        # repeated-close
        close_first = asyncio.create_task(backend.aclose())
        close_second = asyncio.create_task(backend.aclose())
        # test-contract: latency bounded negative window: close stays pending while the effect is held
        await asyncio.wait({close_first, close_second}, timeout=0.2)
        close_first.cancel()
        await asyncio.sleep(0)
        close_first.cancel()
        await asyncio.sleep(0)
        assert not close_first.done(), (
            "cancelled backend close returned while cleanup diagnostic write was still held"
        )
        assert not close_second.done(), (
            "concurrent repeated backend close returned while cleanup diagnostic write was still held"
        )
        assert not write_exited.is_set()
        release_write.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close_first, hang_guard(10))
        assert write_exited.is_set()
        assert (await asyncio.wait_for(close_second, hang_guard(10))).failures == ()
        assert (await asyncio.wait_for(backend.aclose(), hang_guard(10))).failures == ()
        assert len(write_calls) == 1
    finally:
        release_stream_close.set()
        release_write.set()
        if reader is not None and not reader.done():
            reader.cancel()
        if reader is not None:
            await asyncio.wait_for(asyncio.gather(reader, return_exceptions=True), hang_guard(10))
        await asyncio.wait_for(attempt.aclose(), hang_guard(10))
        await asyncio.wait_for(backend.aclose(), hang_guard(10))
        if client is not None:
            await asyncio.wait_for(client.aclose(), hang_guard(10))
