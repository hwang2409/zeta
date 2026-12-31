"""Smoke checks for M6 history/deep-links, M1 non-live approvals note, and m8 stop parity."""

from __future__ import annotations

from urllib.parse import parse_qs, urlsplit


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

    assert not page_errors, f"nav-inbox smoke page errors: {page_errors!r}"
    print("nav-inbox smoke: M6 history/deep-link, M1 non-live approvals note, and m8 stop parity checks passed")
