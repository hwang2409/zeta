"""Installed-wheel Chromium check of the app shell: every project on the home with its count and
"n more", server search past page one, deep links with Back, links to unknown sessions or views, tab
titles, the Inbox view, and the phone layout (no horizontal scroll, the session owns the screen, the
transcript keeps its share with the keyboard open).

Runs last in the wheel smoke: it adds enough newer sessions that older fixtures leave the first 50 rows.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BULK = 52  # more than one state_sessions page (50 rows)


def _seed_bulk(zeta_home: Path, user_home: Path) -> None:
    from zeta.core.session import SessionManager
    from zeta.project_registry import ProjectRegistry

    registry = ProjectRegistry(zeta_home / "projects")
    projects = {name: registry.create_project(name, name) for name in ("beta-shell", "alpha-shell")}
    manager = SessionManager(zeta_home, user_home=user_home)
    for number in range(BULK):
        # Interleaved, so the group of the newest session (alpha) comes first and beta second.
        name = "alpha-shell" if number % 2 else "beta-shell"
        cwd = user_home / name
        cwd.mkdir(exist_ok=True)
        opened = manager.create(
            provider="ollama", model="fixture:1", cwd=cwd, auto_project=False,
            project_id=projects[name].project_id, name=f"Bulk {name} {number:02d}",
        )
        opened.store.close()


def nav(page):
    return page.get_by_role("navigation", name="App")


def check_shell(browser, base: str, home: Path, artifacts: Path) -> None:
    from playwright.sync_api import expect

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(_seed_bulk, home / "zeta", home).result()
    errors: list[str] = []
    with browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base)
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        rows = page.locator("#session-groups .session")
        groups = page.locator("#session-groups .session-group")
        expect(page.locator("#list-status")).to_have_text(re.compile(r"^\d+ sessions in \d+ groups$"), timeout=15000)
        # Groups follow the latest activity; rows inside a group are recent first, five per group.
        names = page.locator("#session-groups .group-name")
        expect(names.first).to_have_text("alpha-shell")
        expect(names.nth(1)).to_have_text("beta-shell")
        # Every project shows, even one whose only session is older than the newest 50 rows.
        expect(groups.filter(has=page.locator(".group-name", has_text=re.compile("^smoke$")))).to_have_count(1)
        alpha = groups.first
        expect(alpha.locator(".group-count")).to_have_text(f"{BULK // 2} sessions")
        expect(alpha.locator(".session-name").first).to_have_text(f"Bulk alpha-shell {BULK - 1:02d}")
        expect(alpha.locator(".session-name").nth(1)).to_have_text(f"Bulk alpha-shell {BULK - 3:02d}")
        expect(alpha.locator(".session")).to_have_count(5)
        page.screenshot(path=artifacts / "shell-01-home-1280.png")
        # "n more in <project>" pages that project only.
        alpha.get_by_role("button", name=f"{BULK // 2 - 5} more in alpha-shell").click()
        expect(alpha.locator(".session")).to_have_count(25, timeout=15000)
        alpha.get_by_role("button", name="1 more in alpha-shell").click()
        expect(alpha.locator(".session")).to_have_count(BULK // 2, timeout=15000)
        expect(alpha.locator(".group-more")).to_have_count(0)
        expect(groups.nth(1).locator(".session")).to_have_count(5)
        assert page.title() == "Sessions · zeta", page.title()

        # Server search finds a session that is past the first page of the unfiltered list.
        fallback = page.get_by_role("button", name="First line fallback second line trimmed")
        expect(fallback).to_have_count(0)
        page.locator("#session-search").fill("First line fallback")
        expect(rows).to_have_count(1, timeout=15000)
        expect(page.locator("#list-status")).to_have_text("1 session matching “First line fallback”")
        fallback.click()
        expect(page.locator("#session-title")).to_have_text("First line fallback second line trimmed", timeout=15000)
        expect(page.locator("#entries")).to_contain_text("First line fallback", timeout=15000)
        expect(page).to_have_title("First line fallback second line trimmed · zeta")
        match = re.search(r"#session=([0-9a-f]{32})$", page.url)
        assert match, page.url
        session_id = match.group(1)
        page.go_back()
        expect(page.locator("#transcript")).to_be_hidden()
        # No session is open, so no row stays marked as the open one.
        expect(page.locator('#session-groups .session-select[aria-current="true"]')).to_have_count(0)
        expect(page.locator("#session-search")).to_have_value("First line fallback")
        page.locator("#session-search").fill("")
        expect(page.locator("#list-status")).to_have_text(re.compile(r"in \d+ groups"), timeout=15000)

        # The Inbox view has its own URL; Back returns to the sessions home.
        nav(page).get_by_role("link", name="Inbox").click()
        expect(page.locator("#project-inbox")).to_be_visible()
        expect(page.locator("#catalog")).to_be_hidden()
        expect(page.locator("#inbox-panel-title")).to_be_focused()
        assert page.url.endswith("#view=inbox"), page.url
        expect(nav(page).get_by_role("link", name="Inbox")).to_have_attribute("aria-current", "page")
        expect(page).to_have_title("Inbox · zeta")
        page.go_back()
        expect(page.locator("#catalog")).to_be_visible()
        expect(page.locator("#project-inbox")).to_be_hidden()

    # A deep link opens the session with its history; Back lands on the sessions home of the same tab.
    with browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"{base}#session={session_id}")
        expect(page.locator("#session-title")).to_have_text("First line fallback second line trimmed", timeout=15000)
        expect(page.locator("#entries")).to_contain_text("First line fallback", timeout=15000)
        page.go_back()
        expect(page.locator("#catalog-title")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript")).to_be_hidden()
        assert page.url.rstrip("#") == base.rstrip("/") + "/", page.url
        page.go_forward()
        expect(page.locator("#session-title")).to_have_text("First line fallback second line trimmed", timeout=15000)
        # A link to an unknown session closes the pane and puts a valid URL in its place.
        page.evaluate("location.hash = '#session=' + '1'.repeat(32)")
        expect(page.locator("#route-notice")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript")).to_be_hidden()
        assert page.url.rstrip("#") == base.rstrip("/") + "/", page.url
        expect(page).to_have_title("Sessions · zeta")
        page.locator("#session-groups .session-select").first.click()
        expect(page.locator("#session-title")).to_be_visible(timeout=15000)
        expect(page.locator("#route-notice")).to_be_hidden()
        page.evaluate("location.hash = '#view=nonsense'")
        expect(page.locator("#transcript")).to_be_hidden(timeout=15000)
        assert page.url.rstrip("#") == base.rstrip("/") + "/", page.url
        page.goto(f"{base}#view=inbox")
        expect(page.locator("#project-inbox")).to_be_visible(timeout=15000)

    # Phone: no horizontal scroll at 320 px, Back keeps the list position, the composer stays in view.
    with browser.new_context(viewport={"width": 320, "height": 640}, color_scheme="dark", has_touch=True) as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base)
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        expect(page.locator("#list-status")).to_have_text(re.compile(r"in \d+ groups"), timeout=15000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "horizontal scroll at 320 px"
        search_box = page.locator("#session-search").bounding_box()
        assert search_box and search_box["height"] >= 44, f"search under 44 px: {search_box!r}"
        catalog = page.locator("#catalog")
        assert catalog.evaluate("el => el.scrollWidth <= el.clientWidth"), "list scrolls sideways at 320 px"
        for item in nav(page).get_by_role("link").all():
            box = item.bounding_box()
            assert box and box["height"] >= 44, f"nav target under 44 px: {box!r}"
        page.screenshot(path=artifacts / "shell-02-home-320.png")
        catalog.evaluate("el => { el.scrollTop = 900; }")
        scrolled = catalog.evaluate("el => el.scrollTop")
        assert scrolled > 0
        target = page.locator("#session-groups .session-select").nth(12)
        target.scroll_into_view_if_needed()
        scrolled = catalog.evaluate("el => el.scrollTop")
        target.click()
        expect(page.locator("#session-title")).to_be_visible(timeout=15000)
        expect(nav(page)).to_be_hidden()
        # The session owns the screen: no app masthead, one 44 px head row with the connection dot.
        expect(page.locator(".bar")).to_be_hidden()
        expect(page.locator("#session-connection")).to_have_attribute("data-state", "online")
        head = page.locator(".session-bar").bounding_box()
        assert head and 44 <= head["height"] <= 46, f"session head is not one row: {head!r}"
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "horizontal scroll in a session"
        page.locator("#back-sessions").click()
        expect(page.locator("#catalog-title")).to_be_visible()
        assert abs(catalog.evaluate("el => el.scrollTop") - scrolled) <= 2, "Back lost the list position"

        page.set_viewport_size({"width": 390, "height": 844})
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        composer = page.locator("#composer").bounding_box()
        scroll = page.locator("#transcript-scroll").bounding_box()
        assert composer and composer["y"] + composer["height"] <= 844.5, f"composer off screen: {composer!r}"
        assert scroll and scroll["height"] >= 844 * 0.55, f"transcript under 55% of the screen: {scroll!r}"
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "horizontal scroll at 390 px"
        page.screenshot(path=artifacts / "shell-03-session-390.png")
        # Keyboard open at 320x640 (the visual viewport shrinks by 336 px): the transcript keeps >= 40%.
        page.set_viewport_size({"width": 320, "height": 640})
        page.locator("#draft").focus()
        page.set_viewport_size({"width": 320, "height": 304})
        page.wait_for_timeout(200)
        scroll = page.locator("#transcript-scroll").bounding_box()
        composer = page.locator("#composer").bounding_box()
        assert scroll and scroll["height"] >= 304 * 0.4, f"transcript under 40% with the keyboard open: {scroll!r}"
        assert composer and composer["y"] + composer["height"] <= 304.5, f"composer under the keyboard: {composer!r}"
        expect(page.locator("#stop")).to_be_hidden()
        page.screenshot(path=artifacts / "shell-04-keyboard-320.png")
    assert not errors, errors
    print("shell smoke: every project on the home, server search, deep links, unknown links, titles, inbox, phone layout passed")
