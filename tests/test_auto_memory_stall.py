"""Automatic memory never stops silently: stalls, provider holds, and resume backlog are visible."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import zeta.memory.auto as auto_memory
from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.test_accounts import _codex_hello_sse
from tests.test_accounts_exhaustion import _codex_token
from tests.test_auto_memory import SESSION, _no_op_proposal, _proposal, _runner
from zeta.context_eviction.token_estimates import estimated_text_tokens
from zeta.core.slash import create_slash_registry
from zeta.core.store import ConversationStore
from zeta.memory.auto import AutoMemoryConfig, AutoMemoryReconciler
from zeta.memory.provider import complete_reconciliation
from zeta.oauth import OAuthTokens, ProviderLoginRequiredError
from zeta.project_memory_commands import run_memory_command
from zeta.project_registry import ProjectRegistryError
from zeta.providers.codex import CodexBackend
from zeta.runtime.loop import AgentLoop
from zeta.server.slash_commands import ServerSlashSession
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.tui.app import TUIApp


def _memory_line(output: str) -> str:
    """Return the value of the `/status` automatic-memory line."""
    line = next(line for line in output.splitlines() if line.startswith("automatic_memory"))
    return line.split(": ", 1)[1]


async def _status_lines(tmp_path: Path, runner: AutoMemoryReconciler | None) -> tuple[str, str]:
    """Render `/status` through the TUI and the serve slash session; return each memory line."""
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / f"status-{time.monotonic_ns()}" / "sessions"),
        skill_catalog=SkillCatalog.empty(),
    )
    loop.memory_reconciler = runner
    app = TUIApp(loop, provider="codex", model="offline")
    runtime = SimpleNamespace(
        loop=loop,
        state=SimpleNamespace(usage_tracker=app._usage_tracker),
        opened=SimpleNamespace(
            metadata=SimpleNamespace(
                session_id=loop.store.session_id,
                provider="codex",
                model="offline",
                context_files=(),
                vim_mode=True,
                plan_mode=False,
            )
        ),
    )
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())
    try:
        tui = await registry.dispatch(app, "/status")
        serve = await registry.dispatch(ServerSlashSession(runtime), "/status")
    finally:
        # the runner belongs to the test, not to this status-only loop
        loop.memory_reconciler = None
        await app.close()
    assert tui is not None and serve is not None
    return _memory_line(tui), _memory_line(serve)


def _append_rows(session_dir: Path, start: int, end: int) -> None:
    with (session_dir / "conversation.jsonl").open("a", encoding="utf-8") as handle:
        for seq in range(start, end + 1):
            handle.write(
                json.dumps(
                    {
                        "seq": seq,
                        "id": f"m{seq}",
                        "parent_id": f"m{seq - 1}",
                        "type": "message",
                        "data": {"message": {"role": "user", "content": [{"type": "text", "text": f"fact {seq}"}]}},
                    }
                )
                + "\n"
            )


def _diagnostics(runner: AutoMemoryReconciler) -> list[dict[str, object]]:
    path = runner.state.diagnostics_path
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.asyncio
async def test_scheduling_failure_stalls_visibly_and_next_activity_reconciles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, registry, _project_id, notices = await asyncio.to_thread(
        _runner, tmp_path, _no_op_proposal, token_threshold=1, minimum_interval=0, shutdown_grace_seconds=0
    )
    real_read = registry.memory_transactions.read
    failures = [ProjectRegistryError("project lease context unavailable")]

    def read_failing_once(project_id: str):
        if failures:
            raise failures.pop()
        return real_read(project_id)

    monkeypatch.setattr(registry.memory_transactions, "read", read_failing_once)
    try:
        runner.activity(4)
        await await_or_fail(runner.drain(), what="stalled drain")

        status = runner.automatic_memory_status
        assert status is not None and status.startswith(
            "stalled: ProjectRegistryError while scheduling; behind: 4 rows since "
        ), status
        assert notices == ["automatic project-memory reconciliation stalled: ProjectRegistryError while scheduling"]
        stalled = [row for row in _diagnostics(runner) if row["outcome"] == "stalled"]
        assert [(row["session_id"], row["stall_code"], row["detail"]) for row in stalled] == [
            (SESSION, "scheduling_error", "ProjectRegistryError")
        ]

        runner.activity(4)
        await await_or_fail(runner.drain(), what="recovered drain")

        assert runner.last_reconciled_seq == 4
        assert runner.automatic_memory_status == "healthy"
    finally:
        await runner.close()


@pytest.mark.asyncio
async def test_resume_extracts_only_the_recent_window_and_receipts_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, int]] = []

    def invoke(prompt: str, budget=None) -> str:
        rows = json.loads(prompt.split("Completed transcript rows:", 1)[1].strip())
        calls.append((rows[0]["seq"], rows[-1]["seq"]))
        return _proposal(prompt)

    runner, registry, project_id, _ = await asyncio.to_thread(
        _runner, tmp_path, invoke, transcript_count=10, minimum_interval=0
    )
    lines = (runner.session_dir / "conversation.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    # the window holds exactly the last three rows
    # test-contract: complexity a real 200k-token transcript is too large for this unit test
    monkeypatch.setattr(
        auto_memory,
        "_CATCH_UP_WINDOW_TOKENS",
        sum(estimated_text_tokens(line) for line in lines[-3:]),
        raising=False,
    )
    # an earlier process extracted row 5 and left a ready retry for rows 2-3
    runner.state.record_success(
        seq_start=5,
        seq_end=5,
        reason="tokens",
        end_offset=sum(len(line.encode()) for line in lines[:5]),
        end_tokens=sum(estimated_text_tokens(line) for line in lines[:5]),
    )
    runner.state.record_failure(
        seq_start=2, seq_end=3, validation_summary="provider failed", reason="tokens",
        usage={}, retry_backoff_seconds=0, now=0, occurred_at="2026-12-01T00:00:00+00:00",
    )
    try:
        runner.catch_up()
        # an eviction queued before the first resume step, inside the skipped rows
        runner.before_eviction(4, 6)
        await await_or_fail(runner.drain(), what="resume drain")
        listing = await asyncio.to_thread(run_memory_command, registry, project_id, "retry", runner)
    finally:
        await runner.close()

    assert calls and min(start for start, _end in calls) == 8, calls
    assert runner.last_reconciled_seq == 10
    receipts = runner.terminal_receipts()
    window = auto_memory._CATCH_UP_WINDOW_TOKENS
    assert [(item.seq_start, item.seq_end, item.validation_summary) for item in receipts] == [
        (1, 7, f"skipped on resume: 6 unextracted rows in seq 1-7 were older than the {window}-token catch-up window")
    ]
    assert listing == f"{receipts[0].key} skipped on resume: rows 1-7 (~1 calls if retried)"
    assert [(row["seq_start"], row["seq_end"]) for row in _diagnostics(runner) if row["outcome"] == "skipped"] == [(1, 7)]

    calls.clear()
    restarted = AutoMemoryReconciler(
        registry=registry,
        project_id=project_id,
        session_id=SESSION,
        session_dir=runner.session_dir,
        invoke=invoke,
        config=AutoMemoryConfig(minimum_interval=0),
    )
    try:
        restarted.catch_up()
        await await_or_fail(restarted.drain(), what="restart drain")
    finally:
        await restarted.close()
    assert calls == []
    assert restarted.last_reconciled_seq == 10
    assert [item.seq_end for item in restarted.terminal_receipts()] == [7]


@pytest.mark.asyncio
async def test_quiet_backlog_reads_behind_in_status(tmp_path: Path) -> None:
    now = [1_000.0]
    runner, _registry, _project_id, _ = await asyncio.to_thread(
        _runner, tmp_path, _no_op_proposal, idle_seconds=600, retry_clock=lambda: now[0]
    )
    first = (runner.session_dir / "conversation.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)[0]
    # an earlier reconcile covered row 1
    runner.state.record_success(
        seq_start=1, seq_end=1, reason="tokens", end_offset=len(first.encode()), end_tokens=estimated_text_tokens(first)
    )
    try:
        runner.activity(4)
        # a fresh backlog inside the idle window is normal scheduling, not "behind"
        assert await _status_lines(tmp_path, runner) == ("pending: 3 rows",) * 2
        now[0] += 600
        tui, serve = await _status_lines(tmp_path, runner)
        assert tui == serve == "behind: 3 rows since 1970-01-01T00:16:40+00:00"
    finally:
        await runner.close()


@pytest.mark.parametrize("wake", ["reset", "relogin"])
@pytest.mark.asyncio
async def test_provider_hold_is_visible_and_clears_without_restart(tmp_path: Path, wake: str) -> None:
    accounts_home = tmp_path / "accounts"
    await asyncio.to_thread(advance, accounts_home, expected_epoch=0)
    credentials = named_account_credentials(accounts_home, "codex", "work")
    await asyncio.to_thread(
        credentials.save, OAuthTokens(_codex_token("work"), "refresh", 4_000_000_000)
    )
    relogin = _codex_token("relogin")
    resets_at = int(time.time()) + 120
    requests: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request.headers["authorization"])
        if len(requests) == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "type": "usage_limit_reached",
                        "message": "The usage limit has been reached",
                        "resets_at": resets_at,
                        "limit_window_minutes": 10080,
                    }
                },
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_codex_hello_sse().replace('"hello"', json.dumps(json.dumps({"operations": []}))),
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    backend = CodexBackend(
        client=client,
        token_store=credentials,
        base_url="https://test.invalid/codex/responses",
    )
    runner, _registry, _project_id, _ = await asyncio.to_thread(_runner, tmp_path, minimum_interval=0)
    finished = asyncio.Event()

    from zeta.core.context_parts.admission import SessionRequestAdmission

    admission = SessionRequestAdmission(
        estimate=lambda *_: 0, budget=lambda: 1, begin_attempt=lambda *_: None,
        backend=backend, inference_span=lambda *_: None,
    )

    async def invoke(prompt: str, budget):
        try:
            return await complete_reconciliation(backend, prompt, budget, admission=admission)
        finally:
            finished.set()

    runner.invoke = invoke
    waits: list[float] = []
    held: list[tuple[str, str]] = []

    async def fake_wait(delay: float) -> None:
        waits.append(delay)
        if len(waits) == 1:
            held.append(await _status_lines(tmp_path, runner))
            # the session keeps working while memory is held
            _append_rows(runner.session_dir, 5, 6)
            runner.activity(6)
            held.append(await _status_lines(tmp_path, runner))
            if wake == "relogin":
                await asyncio.to_thread(
                    credentials.save, OAuthTokens(relogin, "refresh", 4_000_000_000)
                )

    backend._completion_wait = fake_wait
    try:
        runner.catch_up()
        # drain starts the worker and returns once memory is held
        await await_or_fail(runner.drain(), what="drain until held")
        await await_or_fail(finished.wait(), what="held reconcile")
        await await_or_fail(runner.drain(), what="drain after hold")
        after = await _status_lines(tmp_path, runner)
    finally:
        await runner.close()
        await client.aclose()

    first_tui, first_serve = held[0]
    assert first_tui == first_serve
    assert first_tui.startswith("stalled: provider held: codex:work subscription limit until "), first_tui
    # an account switch cannot wake this background hold; only a re-login or the reset can
    assert "; log in on the pinned account to retry sooner; behind: 4 rows since " in first_tui, first_tui
    assert held[1][0] == held[1][1] and "; behind: 6 rows since " in held[1][0]
    # rows 5-6 wait for the next idle or token trigger
    assert after == ("pending: 2 rows",) * 2
    assert runner.last_reconciled_seq == 4
    if wake == "reset":
        # the hold polls until the reset time, then probes once
        assert sum(waits) >= 115 and requests == [f"Bearer {_codex_token('work')}"] * 2
    else:
        assert waits == [5] and requests == [f"Bearer {_codex_token('work')}", f"Bearer {relogin}"]
    assert [
        (row["stall_code"], row["detail"]) for row in _diagnostics(runner) if row["outcome"] == "stalled"
    ] == [("provider_hold", "codex")]


@pytest.mark.asyncio
async def test_status_is_healthy_only_after_a_reconcile_and_shows_the_login_pause(tmp_path: Path) -> None:
    now = [1_000.0]
    credential = ["logged-out"]
    calls: list[str] = []

    def invoke(prompt: str, budget=None) -> str:
        calls.append(credential[0])
        if credential[0] == "logged-out":
            raise ProviderLoginRequiredError("not logged in")
        return _no_op_proposal(prompt)

    runner, _registry, _project_id, notices = await asyncio.to_thread(
        _runner,
        tmp_path,
        invoke,
        token_threshold=1,
        minimum_interval=0,
        retry_backoff_seconds=60,
        retry_clock=lambda: now[0],
    )

    async def settle(what: str) -> None:
        runner.activity(4)
        await await_or_fail(runner.drain(), what=what)

    try:
        assert await _status_lines(tmp_path, None) == ("off", "off")
        assert await _status_lines(tmp_path, runner) == ("behind: no reconcile yet",) * 2
        # set after the base-reachable assertions: the base reconciler has no such parameter
        runner._credential_generation = lambda: credential[0]

        await settle("first attempt")
        tui, serve = await _status_lines(tmp_path, runner)
        assert tui == serve
        assert tui.startswith(
            "paused: model gpt-5.6-luna uses provider codex, but codex is not logged in; "
            "log in with `zeta accounts login codex <name>`; behind: 4 rows since "
        ), tui

        # inside the backoff, appends and drains do not reach the provider
        for _ in range(10):
            await settle("paused drain")
        assert len(calls) == 1

        # one attempt per backoff while still logged out, with no repeated notice
        now[0] += 60
        for _ in range(10):
            await settle("backoff drain")
        assert len(calls) == 2
        assert len(notices) == 1 and notices[0].startswith("automatic project-memory reconciliation paused: ")
        assert (await _status_lines(tmp_path, runner))[0].startswith("paused: ")

        # a re-login reopens the gate at once, inside the backoff
        credential[0] = "relogin"
        await settle("relogin drain")
        assert calls == ["logged-out", "logged-out", "relogin"]
        assert runner.last_reconciled_seq == 4
        assert await _status_lines(tmp_path, runner) == ("healthy", "healthy")
    finally:
        await runner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["eviction", "scheduled-retry", "scheduled-retry-cas-conflict"])
async def test_login_pause_resumes_unfinished_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    scheduled = mode != "eviction"
    conflict = mode == "scheduled-retry-cas-conflict"
    # Force one row per scan chunk without replacing the scanner or extraction.
    # test-contract: seam force multiple chunks with a small transcript
    monkeypatch.setattr(auto_memory, "_MAX_TRANSCRIPT_CHUNK_BYTES", 1)
    now = [1_000.0]
    credential = ["initial"]
    calls: list[int] = []
    receipts_at_call: list[list[dict]] = []
    cas_calls: list[tuple[str, int, int] | None] = []
    publications: list[tuple[list[dict], list[dict]]] = []

    def invoke(prompt: str, budget=None) -> str:
        rows = json.loads(prompt.split("Completed transcript rows:", 1)[1])
        assert len(rows) == 1
        seq = rows[0]["seq"]
        calls.append(seq)
        if conflict:
            receipts_at_call.append(failures())
        if seq == 2:
            if credential[0] == "initial":
                raise ProviderLoginRequiredError("not logged in")
            if conflict and not cas_calls:
                return _proposal(prompt)
            if scheduled:
                raise RuntimeError("retry failed after login")
        return _no_op_proposal(prompt)

    runner, registry, project_id, notices = await asyncio.to_thread(
        _runner, tmp_path, invoke, transcript_count=3, token_threshold=10**9,
        minimum_interval=0, retry_backoff_seconds=60, retry_clock=lambda: now[0],
    )
    runner._credential_generation = lambda: credential[0]

    def failures() -> list[dict]:
        return json.loads(runner.position_path.read_text(encoding="utf-8"))["pending_failures"]

    try:
        original_failures = []
        if scheduled:
            await asyncio.to_thread(
                runner.state.record_failure,
                seq_start=1, seq_end=3, validation_summary="initial failure",
                reason="eviction", usage={}, retry_backoff_seconds=60, now=now[0],
                occurred_at="2026-10-08T00:00:00+00:00",
            )
            original_failures = failures()
            if conflict:
                real_cas = registry._compare_and_swap_entries
                real_publish = runner.state._publish_bytes

                def cas_with_stale_digest(*args, **kwargs):
                    cas_calls.append(kwargs["evidence"])
                    kwargs["expected_digest"] = "0" * 64
                    return real_cas(*args, **kwargs)

                def observe_publish(directory_fd: int, name: str, payload: bytes) -> None:
                    before = failures()
                    real_publish(directory_fd, name, payload)
                    publications.append((before, failures()))

                # test-contract: seam force the real entry CAS to reject the stale snapshot
                monkeypatch.setattr(registry, "_compare_and_swap_entries", cas_with_stale_digest)
                # test-contract: seam observe the real atomic position publication
                monkeypatch.setattr(runner.state, "_publish_bytes", observe_publish)
            now[0] += 60
        else:
            runner.before_eviction(1, 3)
        await await_or_fail(runner.drain(), what="pause after first no-op chunk")
        assert calls == [1, 2]
        assert notices[-1].startswith("automatic project-memory reconciliation paused: ")
        assert (await asyncio.to_thread(registry._entry_memory_log, project_id)) == []
        assert runner.last_reconciled_seq == (0 if scheduled else 1)
        assert failures() == original_failures, "auth pause must not replace or age a retry receipt"

        credential[0] = "rotated"
        runner.activity(3)
        await await_or_fail(runner.drain(), what="resume unfinished chunks after login")
        if conflict:
            assert calls == [1, 2, 2, 2, 3], "entry CAS conflict must retry only the unfinished suffix"
            assert cas_calls == [(SESSION, 2, 2)]
            assert receipts_at_call == [original_failures] * len(calls)
            assert publications == [(original_failures, failures())], "replace the original receipt in one write"
        else:
            assert calls == [1, 2, 2, 3], "relogin must not replay the paid no-op chunk"
        assert (await asyncio.to_thread(registry._entry_memory_log, project_id)) == []
        if scheduled:
            (tail,) = failures()
            assert (tail["seq_start"], tail["seq_end"]) == (2, 2)
            assert tail["attempt_count"] == 2
            assert tail["retry_after"] == now[0] + 120
            assert "scheduled-retry" in tail["reason"]
            assert runner.last_reconciled_seq == 1
            assert runner.state.unreconciled_rows(3) == 1
        else:
            assert failures() == []
            assert runner.last_reconciled_seq == 3
    finally:
        await runner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "relogin_at", ["entry-sample", "entry-write", "entry-write-alone", "unchanged", "paused"],
)
async def test_static_credential_login_pause_check_is_nonblocking_and_wakes_on_relogin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relogin_at: str,
) -> None:
    import functools
    import threading

    from tests.support.storage_homes import initialize_storage_home
    from zeta.accounts import AccountId, AccountStore
    from zeta.accounts.static import StaticCredentials
    from zeta.providers.completion import credential_fingerprint

    accounts_home = tmp_path / "accounts"
    initialize_storage_home(accounts_home)
    account = AccountId("openai", "mem")
    creds = StaticCredentials(AccountStore(accounts_home), account)
    await asyncio.to_thread(creds.save, "initial-secret-key-canary")
    await asyncio.to_thread(creds.reject, "initial-secret-key-canary")

    # The first request already selected the rejected credential when the
    # scheduler's generation read is blocked in the entry-sample case.
    rejected = await await_or_fail(asyncio.to_thread(creds.read), what="select rejected key")
    now = [1_000.0]
    calls: list[str | None] = []

    async def invoke(prompt: str, budget=None) -> str:
        if relogin_at == "entry-sample" and not calls:
            key = rejected
        else:
            key = await await_or_fail(asyncio.to_thread(creds.read), what="select current key")
        calls.append(key)
        if key is None:
            raise ProviderLoginRequiredError("openai account unavailable")
        return _no_op_proposal(prompt)

    runner, _registry, _project_id, notices = await asyncio.to_thread(
        _runner,
        tmp_path,
        invoke,
        provider="openai",
        model="openai:fixture/vendor/model",
        token_threshold=1,
        minimum_interval=0,
        retry_backoff_seconds=60,
        retry_clock=lambda: now[0],
    )
    loop_thread = threading.get_ident()
    check_threads: list[int] = []
    check_entered = asyncio.Event()
    release_check = threading.Event()
    block_next_check = relogin_at == "entry-sample"
    relogin_key = "relogin-replacement-secret-key-canary"
    event_loop = asyncio.get_running_loop()
    real_fingerprint = functools.partial(credential_fingerprint, creds)

    def observed_fingerprint() -> tuple[int, ...] | None:
        nonlocal block_next_check
        check_threads.append(threading.get_ident())
        sampled = real_fingerprint()
        if block_next_check and threading.get_ident() != loop_thread:
            block_next_check = False
            event_loop.call_soon_threadsafe(check_entered.set)
            assert release_check.wait(hang_guard(10)), "credential fingerprint barrier timed out"
        return sampled

    runner._credential_generation = observed_fingerprint
    # Hold pause entry after the failed credential is sampled.
    publish_pause = runner.state.record_pause

    def gated_pause(**kwargs):
        event_loop.call_soon_threadsafe(check_entered.set)
        assert release_check.wait(hang_guard(10)), "pause publication barrier timed out"
        publish_pause(**kwargs)

    if relogin_at != "paused":
        if relogin_at in {"entry-write", "entry-write-alone", "unchanged"}:
            monkeypatch.setattr(runner.state, "record_pause", gated_pause)
        drain = None
        try:
            runner.catch_up()
            drain = asyncio.create_task(runner.drain())
            await await_or_fail(check_entered.wait(), what="pause entry after initial sample")
            if relogin_at != "unchanged":
                await asyncio.to_thread(creds.save, relogin_key)
            with_activity = relogin_at in {"entry-sample", "entry-write"}
            if with_activity:
                await asyncio.to_thread(_append_rows, runner.session_dir, 5, 6)
                runner.activity(6)
                runner.before_eviction(5, 6)
            release_check.set()
            await await_or_fail(drain, what="settle after pause entry")
            if relogin_at == "unchanged":
                assert calls == [None], "unchanged credentials must not spin"
                assert runner.last_reconciled_seq == 0
            else:
                assert calls == [None, relogin_key], "relogin during pause write must trigger exactly one next attempt"
                assert runner.last_reconciled_seq == (6 if with_activity else 4)
            assert sum(row["outcome"] == "paused" for row in _diagnostics(runner)) == 1
            assert loop_thread not in check_threads
        finally:
            release_check.set()
            await runner.close()
            if drain is not None:
                await await_or_fail(drain, what="settle entry drain")
        return

    try:
        runner.activity(4)
        await await_or_fail(runner.drain(), what="first paused attempt")
        assert calls == [None]
        assert check_threads, "pause must record credential fingerprint"
        assert loop_thread not in check_threads, (
            "pause credential fingerprint ran synchronously on the event loop thread"
        )
        tui, serve = await _status_lines(tmp_path, runner)
        assert tui == serve and tui.startswith("paused: "), tui

        # Foreground transcript activity inside backoff must not block on stat I/O.
        block_next_check = True
        runner.activity(4)
        await await_or_fail(check_entered.wait(), what="off-loop credential check starts")
        # Event loop remains responsive while the credential stat is held off-loop.
        tick = asyncio.create_task(asyncio.sleep(0))
        await await_or_fail(tick, what="event loop ticks while credential check is held")
        release_check.set()
        await await_or_fail(runner.drain(), what="paused drain settles")
        assert calls == [None], "still-rejected credential inside backoff must not call provider"
        assert loop_thread not in check_threads, (
            "login gate credential fingerprint ran synchronously on the event loop thread"
        )

        # Actual static-key relogin wakes the gate inside backoff without polling or key exposure.
        await asyncio.to_thread(creds.save, relogin_key)
        runner.activity(4)
        await await_or_fail(runner.drain(), what="relogin drain")
        assert calls == [None, relogin_key]
        assert runner.last_reconciled_seq == 4
        assert loop_thread not in check_threads
        tui_after, serve_after = await _status_lines(tmp_path, runner)
        assert (tui_after, serve_after) == ("healthy", "healthy")
        rendered_state = repr((notices, tui, serve, tui_after, serve_after, _diagnostics(runner)))
        assert "initial-secret-key-canary" not in rendered_state
        assert relogin_key not in rendered_state
    finally:
        release_check.set()
        await runner.close()
