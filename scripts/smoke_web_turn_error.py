"""Installed-wheel Chromium check: a failed turn's error stays visible after reload (ZETA-637)."""

from __future__ import annotations

import json
from pathlib import Path

FAILED_STATUS = "Turn failed"
RETRY_REPLY = "RETRY_OK reply"


def _append_retry_reply(client) -> None:
    """A TUI retry stores the reply right after the failed row, with no new user row: add it to every history page."""
    upstream = client.connect_to_server()

    def response(raw):
        frame = json.loads(raw) if isinstance(raw, str) else None
        result = frame.get("result") if isinstance(frame, dict) else None
        messages = result.get("messages") if isinstance(result, dict) else None
        messages = messages if isinstance(messages, list) else []
        turns = [i for i, row in enumerate(messages) if isinstance(row, dict) and row.get("role") in ("user", "assistant")]
        if turns and messages[turns[-1]].get("failed_turn"):
            reply = {"id": "retry-ok", "role": "assistant", "content": [{"type": "text", "text": RETRY_REPLY}]}
            messages.insert(turns[-1] + 1, reply)
            raw = json.dumps(frame)
        client.send(raw)

    client.on_message(upstream.send)
    upstream.on_message(response)


def _connect(page, base: str, token: str) -> None:
    from playwright.sync_api import expect

    page.goto(base)
    field = page.get_by_label("Serve token")
    field.fill(token)
    field.press("Enter")
    expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)


def _notices(page) -> list[str]:
    return page.locator('#entries li[data-kind="notice"] .entry-text').all_inner_texts()


def check_turn_error(browser, base: str, tokens: dict, artifacts: Path, *, live_sid: str) -> None:
    """Live error, Reload transcript, and a fresh tab all show the same failure and status."""
    from playwright.sync_api import expect

    page_errors: list[str] = []
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        _connect(page, base, tokens["controller_token"])
        # Reuse the resident root (serve is near its resident cap): Join, then Reclaim.
        page.locator(f'.session-select[data-session="{live_sid}"]').click()
        acquire = page.locator("#acquire")
        expect(acquire).to_have_text("Join live work", timeout=15000)
        acquire.click()
        expect(acquire).to_have_text("Reclaim session", timeout=15000)
        acquire.click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        before = _notices(page)

        # The fixture model answers this prompt with HTTP 400, so the turn fails.
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("CHILD_FAILHARD please")
        page.get_by_role("button", name="Send", exact=True).click()
        notice = page.locator('#entries li[data-kind="notice"] .entry-text')
        expect(notice).to_have_count(len(before) + 1, timeout=20000)
        error_text = _notices(page)[-1]
        assert error_text and error_text != "The turn failed.", f"live: expected the provider error, got {error_text!r}"
        expect(page.locator("#session-status")).not_to_have_text("Turn running", timeout=15000)
        live_status = page.locator("#session-status").inner_text()
        page.screenshot(path=artifacts / "turn-error-live.png")

        # Reload rebuilds every entry node; wait until none of the live nodes remain.
        page.evaluate("document.querySelectorAll('#entries > li').forEach((li) => { li.dataset.beforeReload = '1'; })")
        page.get_by_role("button", name="Reload transcript").click()
        expect(page.locator("#entries > li[data-before-reload]")).to_have_count(0, timeout=15000)
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#entries")).to_contain_text("CHILD_FAILHARD please", timeout=15000)
        reloaded = _notices(page)
        assert reloaded.count(error_text) == 1 and reloaded[-1] == error_text, (
            f"reload: expected the turn error {error_text!r} once, last; got notices {reloaded!r}"
        )
        expect(page.locator("#session-status")).to_have_text(FAILED_STATUS, timeout=15000)
        page.screenshot(path=artifacts / "turn-error-reloaded.png")

        with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="dark") as fresh_ctx:
            fresh = fresh_ctx.new_page()
            fresh.on("pageerror", lambda err: page_errors.append(str(err)))
            _connect(fresh, base, tokens["controller_token"])
            fresh.locator(f'.session-select[data-session="{live_sid}"]').click()
            expect(fresh.locator("#access")).to_have_text("Live · read-only", timeout=15000)
            expect(fresh.locator("#entries")).to_contain_text("CHILD_FAILHARD please", timeout=15000)
            fresh_notices = _notices(fresh)
            assert fresh_notices.count(error_text) == 1 and fresh_notices[-1] == error_text, (
                f"fresh tab: expected the turn error {error_text!r} once, last; got notices {fresh_notices!r}"
            )
            expect(fresh.locator("#session-status")).to_have_text(FAILED_STATUS, timeout=15000)
            fresh.screenshot(path=artifacts / "turn-error-fresh-tab.png")

            # Child transcripts share the projection rule: a stored failed child turn shows its error.
            child = fresh.evaluate("""async () => {
              const {childPage, childTranscript} = await import('/web/child-replay.js');
              const render = childTranscript();
              const {model} = childPage({messages: [
                {id: 'u1', role: 'user', content: [{type: 'text', text: 'child prompt'}]},
                {id: 'a1', role: 'assistant', content: [],
                 failed_turn: {code: 'backend_error', message: '<b>child failed</b>', provider_error: true}},
              ]}, 'run-1', {terminal: true});
              render(model, '', true);
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
              const rows = [...document.querySelectorAll('#child-entries li[data-kind="notice"] .entry-text')];
              return {texts: rows.map((n) => n.textContent), bold: document.querySelectorAll('#child-entries b').length,
                      failed: model.failed};
            }""")
            assert child == {"texts": ["<b>child failed</b>"], "bold": 0, "failed": True}, f"child: {child!r}"

        # History [user, failed row, successful reply] (a TUI retry): the reply clears the failed status.
        with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as retry_ctx:
            retry = retry_ctx.new_page()
            retry.on("pageerror", lambda err: page_errors.append(str(err)))
            retry.route_web_socket("**/web/socket", _append_retry_reply)
            _connect(retry, base, tokens["controller_token"])
            retry.locator(f'.session-select[data-session="{live_sid}"]').click()
            expect(retry.locator("#entries")).to_contain_text(RETRY_REPLY, timeout=15000)
            retry.evaluate("document.querySelectorAll('#entries > li').forEach((li) => { li.dataset.beforeReload = '1'; })")
            retry.get_by_role("button", name="Reload transcript").click()
            expect(retry.locator("#entries > li[data-before-reload]")).to_have_count(0, timeout=15000)
            expect(retry.locator("#entries")).to_contain_text(RETRY_REPLY, timeout=15000)
            retry_notices = _notices(retry)
            assert retry_notices.count(error_text) == 1, (
                f"retry: expected the earlier turn error {error_text!r} once; got notices {retry_notices!r}"
            )
            retry_status = retry.locator("#session-status").inner_text()
            assert retry_status == "Ready", f"retry: expected status 'Ready' after reload, got {retry_status!r}"
            retry.screenshot(path=artifacts / "turn-error-retry.png")

        assert live_status == FAILED_STATUS, f"live: expected status {FAILED_STATUS!r}, got {live_status!r}"
        assert not page_errors, f"turn-error page errors: {page_errors!r}"
    print("turn-error smoke: live, reload, fresh tab, and child transcript show the failed turn; a later reply clears it")
