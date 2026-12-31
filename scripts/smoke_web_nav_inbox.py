"""Smoke checks for M6 history/deep-links, M1 non-live approvals note, and m8 stop parity."""

from __future__ import annotations

import json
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


def _resident_in_grace(browser, base: str, token: str) -> str:
    """Create a resident session in a tab, then close that tab so the session waits in its reconnect grace."""
    from playwright.sync_api import expect

    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        page = ctx.new_page()
        _connect(page, base, token)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        return page.locator("#session-meta").inner_text().split(" · ")[0]


def check_ownership_table(browser, base: str, tokens: dict) -> None:
    """One rule decides an automatic exact-id reclaim: only a resident session this tab owned."""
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
            failures.append(f"{name}: {str(error).splitlines()[0]}")

    with browser.new_context(viewport={"width": 1280, "height": 820}) as own_ctx:
        own = own_ctx.new_page()
        own_hellos = _socket_log(own)
        _connect(own, base, token)
        own.get_by_role("button", name="New session").click()
        expect(own.locator("#access")).to_have_text("Live · owner", timeout=15000)
        own_sid = own.locator("#session-meta").inner_text().split(" · ")[0]
        stored = own.locator("#rows > li", has_text="Stored").filter(has_not_text="Outside scope").first
        stored_sid = stored.locator(".session-select").get_attribute("data-session")

        own.reload()
        _connect(own, base, token)
        own.locator(f'.session-select[data-session="{own_sid}"]').click()
        row("own session reload", own, own_hellos, own_sid, access="Live · owner", owner_hello=True)

        own.locator(f'.session-select[data-session="{stored_sid}"]').click()
        expect(own.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        own_hellos.clear()
        own.go_back()
        row("Back/Forward to own session", own, own_hellos, own_sid, access="Live · owner", owner_hello=True)

        click_sid = _resident_in_grace(browser, base, token)
        with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
            page = ctx.new_page()
            hellos = _socket_log(page)
            _connect(page, base, token)
            page.locator(f'.session-select[data-session="{click_sid}"]').click()
            row("fresh tab click on resident session in grace", page, hellos, click_sid,
                access="Live · read-only", acquire="Join live work", owner_hello=False)

            page.locator(f'.session-select[data-session="{stored_sid}"]').click()
            expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
            page.go_back()
            row("Back/Forward to a foreign resident session", page, hellos, click_sid,
                access="Live · read-only", acquire="Join live work", owner_hello=False)

        link_sid = _resident_in_grace(browser, base, token)
        with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
            page = ctx.new_page()
            hellos = _socket_log(page)
            _connect(page, f"{base}#session={link_sid}", token)
            row("deep link in a fresh tab", page, hellos, link_sid,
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
        assert _hash_params(page.url).get("session") == [first_sid], page.url
        client, raw = hold.pop("held")
        client.send(raw)
        expect(page.locator("#session-meta")).to_contain_text(first_sid, timeout=15000)
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        assert _hash_params(page.url).get("session") == [first_sid], page.url

    with browser.new_context(viewport={"width": 1280, "height": 820}) as ctx:
        page = ctx.new_page()
        _connect(page, f"{base}#session={first_sid}", token)
        expect(page.locator("#session-meta")).to_contain_text(first_sid, timeout=15000)
        page.go_back()
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        expect(page.locator("#rows")).to_be_visible()
        expect(page.locator("#transcript")).to_be_hidden()
        assert urlsplit(page.url).scheme.startswith("http") and not urlsplit(page.url).fragment, page.url


def check_nav_and_m1(browser, base: str, tokens: dict, release) -> None:
    """M6 Back/Forward + hash deep link, M1 non-live approvals note, and m8 observer stop parity."""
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

        # M1: Approvals button visible at 1440 and shows non-live note when opened.
        open_approvals = page.locator("#open-approvals")
        expect(open_approvals).to_be_visible()
        open_approvals.click()
        expect(page.locator("#approval-panel")).to_be_visible()
        expect(page.locator("#approval-empty")).to_have_text(
            "Approvals for a session owned by another process are not visible here."
        )
        assert _hash_params(page.url).get("panel") == ["approvals"], f"expected approvals panel hash, got {page.url!r}"

        # Also verify M1 button visibility and note at 390px.
        page.set_viewport_size({"width": 390, "height": 844})
        expect(page.locator("#approval-panel")).to_be_visible()
        expect(page.locator("#approval-empty")).to_have_text(
            "Approvals for a session owned by another process are not visible here."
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

        # Forward returns to the session without disconnecting.
        page.go_forward()
        expect(page.locator("#connection")).to_have_text("Connected")
        expect(page.locator("#transcript")).to_be_visible()
        expect(page.locator("#session-meta")).to_contain_text(stored_sid)
        assert _hash_params(page.url).get("session") == [stored_sid]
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
        owner.get_by_role("button", name="New session").click()
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        live_sid = owner.locator("#session-meta").inner_text().split(" · ")[0]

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

    check_ownership_table(browser, base, tokens)
    check_route_history(browser, base, tokens)
    assert not page_errors, f"nav-inbox smoke page errors: {page_errors!r}"
    print("nav-inbox smoke: M6 history/deep-link, ownership table, M1 non-live approvals note, and m8 stop parity checks passed")
