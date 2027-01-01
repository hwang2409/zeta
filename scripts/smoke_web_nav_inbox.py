"""Smoke checks for M6 history/deep-links, M1 non-live approvals note, and m8 stop parity."""

from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlsplit

_NOT_FOUND = "Session from link was not found on this server."


def _connect(page, url: str, token: str, *, role: str = "controller") -> None:
    from playwright.sync_api import expect

    page.goto(url)
    if role != "controller":
        page.get_by_label("Connect as").select_option(role)
    field = page.get_by_label("Serve token")
    field.fill(token)
    field.press("Enter")
    expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)


def _hash_params(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).fragment)


def _brief(error: AssertionError) -> str:
    lines = str(error).splitlines()
    actual = next((line.strip() for line in lines if line.startswith("Actual value")), "")
    return " ".join(part for part in (lines[0] if lines else "", actual) if part)


def _socket_log(page, hold: dict | None = None) -> list:
    """Record every hello session_id the page sends; hold the reply to a matching history read."""
    hellos: list = []

    def route(client):
        upstream = client.connect_to_server()
        pending: set = set()

        def request(raw):
            frame = json.loads(raw)
            if frame.get("method") == "hello":
                hellos.append(frame["params"].get("session_id"))
            if (hold is not None and hold.get("session") and frame.get("method") == "session_history_read"
                    and frame["params"].get("session_id") == hold["session"]):
                pending.add(frame["id"])
            upstream.send(raw)

        def response(raw):
            frame = json.loads(raw)
            if frame.get("id") in pending:
                pending.discard(frame["id"])
                hold["held"] = (client, raw)
                hold["session"] = None
                return
            client.send(raw)

        client.on_message(request)
        upstream.on_message(response)

    page.route_web_socket("**/web/socket", route)
    return hellos


def check_ownership_table(browser, base: str, tokens: dict, live_sid: str) -> None:
    """One rule decides an automatic exact-id reclaim: only a resident session this tab owned.

    live_sid is a resident session with no connected owner (its tab closed, so it waits in reconnect grace).
    """
    from playwright.sync_api import expect

    token = tokens["controller_token"]
    failures: list[str] = []

    def row(name: str, page, hellos: list, session_id: str, *, access: str | None, owner_hello: bool,
            acquire: str | None = None, list_status: str | None = None) -> None:
        try:
            if list_status is not None:
                expect(page.locator("#list-status")).to_have_text(list_status, timeout=15000)
                assert not urlsplit(page.url).fragment, f"hash kept: {page.url!r}"
            if access is not None:
                expect(page.locator("#access")).to_have_text(access, timeout=15000)
                expect(page.locator("#session-meta")).to_contain_text(session_id, timeout=15000)
            if acquire is not None:
                expect(page.locator("#acquire")).to_have_text(acquire, timeout=15000)
            sent = session_id in hellos
            assert sent == owner_hello, f"owner hello sent={sent}, expected {owner_hello}: {hellos!r}"
        except AssertionError as error:
            failures.append(f"{name}: {_brief(error)}")

    def select(page, session_id: str) -> None:
        page.locator(f'.session-select[data-session="{session_id}"]').click()

    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        own = ctx.new_page()
        own_hellos = _socket_log(own)
        _connect(own, base, token)
        stored = own.locator("#rows > li", has_text="Stored").filter(has_not_text="Outside scope").first
        stored_sid = stored.locator(".session-select").get_attribute("data-session")
        select(own, live_sid)
        acquire = own.locator("#acquire")
        expect(own.locator("#access")).to_have_text(re.compile(r"^Live · (owner|read-only)$"), timeout=15000)
        if own.locator("#access").inner_text() != "Live · owner":
            expect(acquire).to_have_text("Join live work", timeout=15000)
            acquire.click()
            expect(acquire).to_have_text("Reclaim session", timeout=15000)
            acquire.click()
        expect(own.locator("#access")).to_have_text("Live · owner", timeout=15000)

        own.reload()
        own_hellos.clear()
        _connect(own, base, token)
        select(own, live_sid)
        row("own session reload", own, own_hellos, live_sid, access="Live · owner", owner_hello=True)

        select(own, stored_sid)
        expect(own.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        own_hellos.clear()
        own.go_back()
        row("Back/Forward to own session", own, own_hellos, live_sid, access="Live · owner", owner_hello=True)

    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        page = ctx.new_page()
        hellos = _socket_log(page)
        _connect(page, base, token)
        select(page, live_sid)
        row("fresh tab click on resident session in grace", page, hellos, live_sid,
            access="Live · read-only", acquire="Join live work", owner_hello=False)
        select(page, stored_sid)
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        page.go_back()
        row("Back/Forward to a foreign resident session", page, hellos, live_sid,
            access="Live · read-only", acquire="Join live work", owner_hello=False)

    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        page = ctx.new_page()
        hellos = _socket_log(page)
        _connect(page, f"{base}#session={live_sid}", token)
        row("deep link in a fresh tab", page, hellos, live_sid,
            access="Live · read-only", acquire="Join live work", owner_hello=False)

    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        page = ctx.new_page()
        hellos = _socket_log(page)
        unknown = "f" * 32
        _connect(page, f"{base}#session={unknown}", token)
        row("unknown id", page, hellos, unknown, access=None, owner_hello=False, list_status=_NOT_FOUND)

    assert not failures, "ownership table:\n" + "\n".join(failures)


def check_route_history(browser, base: str, tokens: dict) -> None:
    """Back while a session operation runs, and Back from a deep-linked first entry."""
    from playwright.sync_api import expect

    token = tokens["controller_token"]
    failures: list[str] = []
    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        page = ctx.new_page()
        hold: dict = {}
        _socket_log(page, hold)
        _connect(page, base, token)
        stored = page.locator("#rows > li", has_text="Stored").filter(has_not_text="Outside scope")
        first = stored.nth(0).locator(".session-select")
        second = stored.nth(1).locator(".session-select")
        first_sid, second_sid = first.get_attribute("data-session"), second.get_attribute("data-session")
        first.click()
        expect(page.locator("#session-meta")).to_contain_text(first_sid, timeout=15000)
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        hold["session"] = second_sid
        second.click()
        expect(page.locator("#session-meta")).to_contain_text(second_sid, timeout=15000)
        for _ in range(150):
            if hold.get("held"):
                break
            page.wait_for_timeout(100)
        assert hold.get("held"), "expected the second history read to be held"
        page.go_back()
        client, raw = hold.pop("held")
        client.send(raw)
        try:
            expect(page.locator("#session-meta")).to_contain_text(first_sid, timeout=15000)
            expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
            assert _hash_params(page.url).get("session") == [first_sid], page.url
        except AssertionError as error:
            failures.append(f"Back while a session read runs: {_brief(error)}")

    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        page = ctx.new_page()
        _connect(page, f"{base}#session={first_sid}", token)
        expect(page.locator("#session-meta")).to_contain_text(first_sid, timeout=15000)
        page.go_back()
        try:
            expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
            expect(page.locator("#rows")).to_be_visible()
            expect(page.locator("#transcript")).to_be_hidden()
            assert urlsplit(page.url).scheme.startswith("http") and not urlsplit(page.url).fragment, page.url
        except AssertionError as error:
            failures.append(f"Back from a deep-linked first entry: {_brief(error)}")

    assert not failures, "route history:\n" + "\n".join(failures)


def check_nav_and_m1(browser, base: str, tokens: dict, release, live_sid: str) -> None:
    """M6 Back/Forward + hash deep link, M1 non-live approvals note, and m8 observer stop parity.

    live_sid is an idle resident session whose tab closed; m8 takes it explicitly instead of starting
    a new resident session (closed tabs keep sessions resident for the reconnect grace, near the cap).
    """
    from playwright.sync_api import expect

    page_errors: list[str] = []

    # 1. Back/Forward between session, panel, and list without disconnect + M1 non-live approvals note.
    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        _connect(page, base, tokens["controller_token"])

        # Pick an in-scope stored (non-live) session row.
        stored_row = page.locator("#rows > li", has_text="Stored").filter(has_not_text="Outside scope").first
        stored_btn = stored_row.locator(".session-select")
        stored_sid = stored_btn.get_attribute("data-session")
        assert stored_sid, "expected a stored session id in the catalog"

        stored_btn.click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        assert _hash_params(page.url).get("session") == [stored_sid], f"expected session hash, got {page.url!r}"
        assert tokens["controller_token"] not in page.url

        # M1 + n5: Approvals button visible at 1440 and shows stored-session note when opened.
        open_approvals = page.locator("#open-approvals")
        expect(open_approvals).to_be_visible()
        open_approvals.click()
        expect(page.locator("#approval-panel")).to_be_visible()
        expect(page.locator("#approval-empty")).to_have_text(
            "This session is not running. Approvals show only for live sessions."
        )
        assert _hash_params(page.url).get("panel") == ["approvals"], f"expected approvals panel hash, got {page.url!r}"

        # m14: at 1440 when connected, the connection rail is folded into the masthead.
        expect(page.locator(".rail")).to_be_hidden()
        expect(page.locator("#masthead-meta")).to_be_visible()
        expect(page.locator("#masthead-disconnect")).to_be_visible()

        # Also verify n5 button visibility and note at 390px.
        page.set_viewport_size({"width": 390, "height": 844})
        expect(page.locator("#approval-panel")).to_be_visible()
        expect(page.locator("#approval-empty")).to_have_text(
            "This session is not running. Approvals show only for live sessions."
        )

        # Back closes approvals panel without disconnecting.
        page.go_back()
        expect(page.locator("#connection")).to_have_text("Connected")
        expect(page.locator("#approval-panel")).to_be_hidden()
        expect(open_approvals).to_be_visible()
        assert _hash_params(page.url).get("session") == [stored_sid]
        assert "panel" not in _hash_params(page.url)

        # Back returns to session list without disconnecting.
        page.go_back()
        expect(page.locator("#connection")).to_have_text("Connected")
        expect(page.locator("#transcript")).to_be_hidden()
        expect(page.locator("#rows")).to_be_visible()
        assert not urlsplit(page.url).fragment, f"expected empty hash on list, got {page.url!r}"

        # Forward returns to the session without disconnecting, then Forward again replays approvals panel (N2).
        page.go_forward()
        expect(page.locator("#connection")).to_have_text("Connected")
        expect(page.locator("#transcript")).to_be_visible()
        expect(page.locator("#session-meta")).to_contain_text(stored_sid)
        assert _hash_params(page.url).get("session") == [stored_sid]
        assert "panel" not in _hash_params(page.url)
        page.go_forward()
        expect(page.locator("#approval-panel")).to_be_visible()
        assert _hash_params(page.url).get("panel") == ["approvals"], f"N2: Forward lost approvals panel: {page.url!r}"
        assert not page.evaluate("localStorage.length + sessionStorage.length")

    # 2. M6 hash deep link opens the target session after connect.
    with browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        _connect(page, f"{base}#session={stored_sid}", tokens["controller_token"])
        expect(page.locator("#transcript")).to_be_visible(timeout=15000)
        expect(page.locator("#session-meta")).to_contain_text(stored_sid, timeout=15000)
        assert _hash_params(page.url).get("session") == [stored_sid]
        assert tokens["controller_token"] not in page.url

    # 3. m8: after Stop, owner and observer tabs show the same state text ("Turn stopped.").
    release.clear()
    with (
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as owner_ctx,
        browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark") as obs_ctx,
    ):
        owner = owner_ctx.new_page()
        observer = obs_ctx.new_page()
        owner.on("pageerror", lambda err: page_errors.append(str(err)))
        observer.on("pageerror", lambda err: page_errors.append(str(err)))

        _connect(owner, base, tokens["controller_token"])
        # A fresh context never owned this resident session: it reads, then takes it explicitly.
        owner.locator(f'.session-select[data-session="{live_sid}"]').click()
        acquire = owner.locator("#acquire")
        expect(acquire).to_have_text("Join live work", timeout=15000)
        acquire.click()
        expect(acquire).to_have_text("Reclaim session", timeout=15000)
        acquire.click()
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(owner.locator("#session-meta")).to_contain_text(live_sid, timeout=15000)

        _connect(observer, f"{base}#session={live_sid}", tokens["observer_token"], role="observer")
        expect(observer.locator("#access")).to_have_text("Live · read-only", timeout=15000)

        draft = owner.get_by_role("textbox", name="Message")
        draft.fill("m8 stop parity slow turn")
        draft.press("Control+Enter")
        expect(owner.locator("#session-status")).to_have_text("Turn running", timeout=15000)
        expect(observer.locator("#session-status")).to_have_text("Turn running", timeout=15000)

        owner.locator("#stop").click()
        expect(owner.locator("#session-status")).to_have_text("Turn stopped.", timeout=15000)
        expect(observer.locator("#session-status")).to_have_text("Turn stopped.", timeout=15000)

    check_ownership_table(browser, base, tokens, live_sid)
    check_route_history(browser, base, tokens)
    check_slow_refresh_stale(browser, base, tokens)
    check_inbox_list_default(browser, base, tokens)
    check_empty_older_page(browser, base, tokens)
    assert not page_errors, f"nav-inbox smoke page errors: {page_errors!r}"
    print("nav-inbox smoke: N2/N3/m4/m6/n5/m14, M6 history/deep-link, ownership table, and m8 stop parity checks passed")


def check_slow_refresh_stale(browser, base: str, tokens: dict) -> None:
    """N3: Refresh failure keeps the last loaded rows marked stale and offers Retry."""
    from playwright.sync_api import expect

    fail_next = False

    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()

        def route(client):
            upstream = client.connect_to_server()
            fail_ids: set = set()

            def request(raw):
                nonlocal fail_next
                frame = json.loads(raw)
                if fail_next and frame.get("method") == "list_sessions":
                    fail_next = False
                    fail_ids.add(frame["id"])
                    client.send(json.dumps({
                        "jsonrpc": "2.0", "id": frame["id"],
                        "error": {"code": -32000, "message": "synthetic list timeout"},
                    }))
                    return
                upstream.send(raw)

            client.on_message(request)
            upstream.on_message(client.send)

        page.route_web_socket("**/web/socket", route)
        _connect(page, base, tokens["controller_token"])
        initial_count = page.locator("#rows > li").count()
        assert initial_count > 0, "expected initial session rows before Refresh"

        fail_next = True
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.locator("#rows")).to_have_attribute("data-stale", "true", timeout=15000)
        expect(page.locator("#rows > li")).to_have_count(initial_count)
        expect(page.locator("#list-status")).to_contain_text("stale")
        retry = page.locator("#list-retry")
        expect(retry).to_be_visible()

        retry.click()
        expect(page.locator("#rows")).not_to_have_attribute("data-stale", "true", timeout=15000)
        expect(retry).to_be_hidden(timeout=15000)
        expect(page.locator("#rows > li")).to_have_count(initial_count)
        expect(page.locator("#list-status")).to_contain_text("Showing")


def check_inbox_list_default(browser, base: str, tokens: dict) -> None:
    """m6: opening inbox from the session list auto-selects the most recent session's project."""
    from playwright.sync_api import expect

    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()
        _connect(page, base, tokens["controller_token"])
        page.locator("#project-inbox summary").click()
        expect(page.locator("#inbox-project")).not_to_have_value("", timeout=15000)


def check_empty_older_page(browser, base: str, tokens: dict) -> None:
    """r5: an Older page with no renderable entries skips ahead automatically, or explains why it is empty."""
    from playwright.sync_api import expect

    target_sid: list[str] = []

    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()

        def route(client):
            upstream = client.connect_to_server()

            def request(raw):
                frame = json.loads(raw)
                if frame.get("method") == "session_history_read" and target_sid:
                    params = frame.get("params") or {}
                    if params.get("session_id") == target_sid[0]:
                        cursor = params.get("cursor")
                        if cursor is None:
                            result = {
                                "messages": [{"id": "m-newest", "role": "user", "content": [{"type": "text", "text": "Newest visible message"}]}],
                                "next_cursor": "empty-slice",
                            }
                        elif cursor == "empty-slice":
                            result = {
                                "messages": [
                                    {"event": "turn_start"},
                                    {"role": "assistant", "agent_instance_id": "child:1", "content": [{"type": "text", "text": "nested only"}]},
                                ],
                                "next_cursor": "older-visible",
                            }
                        elif cursor == "older-visible":
                            result = {
                                "messages": [{"id": "m-older", "role": "user", "content": [{"type": "text", "text": "Older visible message after empty slice"}]}],
                                "next_cursor": "only-empty-end",
                            }
                        else:
                            result = {
                                "messages": [{"event": "turn_start"}],
                                "next_cursor": None,
                            }
                        client.send(json.dumps({"jsonrpc": "2.0", "id": frame["id"], "result": result}))
                        return
                upstream.send(raw)

            client.on_message(request)
            upstream.on_message(client.send)

        page.route_web_socket("**/web/socket", route)
        _connect(page, base, tokens["controller_token"])
        stored_btn = page.locator("#rows > li", has_text="Stored").filter(has_not_text="Outside scope").first.locator(".session-select")
        sid = stored_btn.get_attribute("data-session")
        assert sid
        target_sid.append(sid)
        stored_btn.click()
        expect(page.locator("#entries")).to_contain_text("Newest visible message", timeout=15000)

        # Clicking Older once skips the empty-slice page and lands on the older visible message.
        page.locator("#older").click()
        expect(page.locator("#entries")).to_contain_text("Older visible message after empty slice", timeout=15000)

        # Clicking Older again reaches an empty terminal slice and explains why it is empty.
        page.locator("#older").click()
        expect(page.locator("#transcript-empty")).to_contain_text("background or internal events", timeout=15000)
