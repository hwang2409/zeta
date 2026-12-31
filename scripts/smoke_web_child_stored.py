"""Smoke: the child tree and a child transcript of a stored root (not resident on serve)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STORED_NOTICE = "Stored child transcript · read-only. Refresh child agents for newer messages."


def _child(parent_dir: Path, local_id: str, run_id: str, state: str, text: str, name: str = "") -> Path:
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        with_message_origin,
    )

    with ConversationStore(parent_dir / "agents", session_id=local_id) as child:
        child.start_agent_lifecycle(
            model="fixture:1", handle=run_id, started_at=f"2026-11-08T00:00:0{local_id}+00:00",
            depth=run_id.count(":"), agent_type="general", description=name or f"Stored {text} child",
        )
        child.append_message(with_message_origin(
            Message(MessageRole.USER, [TextContent(f"{text} child task")]), MessageOrigin.USER,
        ))
        child.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"{text} child answer")]))
        if state != "running":
            child.finish_agent_lifecycle(
                state, final_result=f"{text} {state}", turns_used=1, finished_at="2026-11-08T00:01:00+00:00",
            )
        return child.session_dir


def _seed(zeta_home: Path, user_home: Path) -> str:
    from zeta.core.session import SessionManager

    opened = SessionManager(zeta_home, user_home=user_home).create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="Stored parent fixture",
    )
    sid = opened.metadata.session_id
    try:
        first = _child(opened.store.session_dir, "1", f"{sid}:1", "completed", "first")
        _child(first, "1", f"{sid}:1:1", "completed", "nested")
        _child(opened.store.session_dir, "2", f"{sid}:2", "failed", "broken")
    finally:
        opened.store.close()
    return sid


def check_child_stored(browser, base: str, tokens: dict, home: Path, artifacts: Path) -> None:
    from playwright.sync_api import expect

    with ThreadPoolExecutor(max_workers=1) as pool:
        sid = pool.submit(_seed, home / "zeta", home).result(timeout=15)
    shots = artifacts / "child-stored"
    shots.mkdir(parents=True, exist_ok=True)
    for width, height, scheme in ((1440, 900, "light"), (390, 844, "dark")):
        with browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme) as ctx:
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
            page.goto(base)
            field = page.get_by_label("Serve token")
            field.fill(tokens["controller_token"])
            field.press("Enter")
            expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
            page.locator(f'.session-select[data-session="{sid}"]').click()
            page.get_by_role("button", name="Child agents").click()
            tree = page.locator("#child-tree")
            # finished branches start collapsed; opening one reads its nested runs
            for name in ("Stored first child", "Stored broken child"):
                expect(tree.get_by_role("button", name=name, exact=True)).to_be_visible(timeout=15000)
            expect(tree.get_by_role("button", name="Stored nested child", exact=True)).to_have_count(0)
            tree.get_by_role("button", name="Nested runs under Stored first child").click()
            expect(tree.get_by_role("button", name="Stored nested child", exact=True)).to_be_visible(timeout=15000)
            nested = tree.get_by_role("button", name="Stored nested child", exact=True)
            assert nested.evaluate("el => Boolean(el.closest('li').parentElement.closest('li'))"), tree.inner_text()
            expect(tree.locator(".child-row", has=page.get_by_role("button", name="Stored broken child", exact=True))
                   .locator(".tag").first).to_have_text("failed")
            expect(page.locator("#child-list-status")).to_have_text("")
            if width > 600:
                expect(page.locator("#child-detail-empty-help")).to_have_text("Select a child run to read its transcript.")
            tree.get_by_role("button", name="Stored first child", exact=True).click()
            expect(page.locator("#child-entries")).to_contain_text("first child answer", timeout=15000)
            expect(page.locator("#child-replay-status")).to_have_text(STORED_NOTICE)
            expect(page.locator("#child-compose")).to_be_hidden()
            expect(page.locator("#child-send-scope")).to_have_text("")
            page.screenshot(path=shots / f"child-stored-{width}-{scheme}.png")
            # m7: a reopened panel keeps the last tree on screen while it reads it again
            page.get_by_role("button", name="Parent transcript").click()
            page.get_by_role("button", name="Child agents").click()
            assert page.locator("#child-tree .child-row button bdi").count() >= 3, "reopen cleared the tree"
            expect(tree.get_by_role("button", name="Stored nested child", exact=True)).to_be_visible(timeout=15000)
            assert not errors, errors
    # a child deep link opens the stored root's child transcript in a fresh context
    with browser.new_context(viewport={"width": 1440, "height": 900}) as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
        page.goto(f"{base}#session={sid}&panel=children&child={sid}:1:1")
        field = page.get_by_label("Serve token")
        field.fill(tokens["controller_token"])
        field.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        expect(page.locator("#child-entries")).to_contain_text("nested child answer", timeout=15000)
        expect(page.locator("#child-replay-status")).to_have_text(STORED_NOTICE)
        page.locator("#child-tree").get_by_role("button", name="Stored first child", exact=True).click()
        expect(page.locator("#child-entries")).to_contain_text("first child answer", timeout=15000)
        assert page.url.endswith((f"child={sid}%3A1", f"child={sid}:1")), page.url
        assert not errors, errors
    check_tree_scale(browser, base, tokens, home, artifacts)
    print("child-stored smoke: stored child tree and transcript passed")


BULK = 1001  # nested runs under the first direct child: more than the old 1,000-run tree cap
DIRECT = 60


def _bulk(parent_dir: Path, parent_run_id: str, count: int) -> None:
    """Bare lifecycle records: the tree lists runs from these files only."""
    for number in range(1, count + 1):
        slot = parent_dir / "agents" / str(number)
        slot.mkdir(parents=True)
        (slot / "agent_lifecycle.json").write_text(json.dumps({
            "agent_type": "general", "current_step": "done", "depth": parent_run_id.count(":") + 1,
            "description": f"Bulk run {number}", "elapsed": 1.0, "finished_at": "2026-11-08T00:01:00+00:00",
            "handle": f"{parent_run_id}:{number}", "model": "fixture:1", "started_at": "2026-11-08T00:00:00+00:00",
            "state": "completed", "tool_calls": 0, "turns_used": 1,
        }))


def _seed_scale(zeta_home: Path, user_home: Path) -> str:
    from zeta.core.session import SessionManager

    opened = SessionManager(zeta_home, user_home=user_home).create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="Large tree fixture",
    )
    sid = opened.metadata.session_id
    root = opened.store.session_dir
    try:
        first = _child(root, "1", f"{sid}:1", "completed", "bulk", "Bulk branch with a very long description "
                       "that keeps going so that the tree row has to end in an ellipsis instead of wrapping")
        _bulk(first, f"{sid}:1", BULK)
        for number in range(2, DIRECT + 1):
            name = {45: "Live lead", 50: "Done branch", DIRECT: "Late direct child"}.get(number, f"Worker {number}")
            state = {45: "running", 7: "failed"}.get(number, "completed")
            path = _child(root, str(number), f"{sid}:{number}", state, f"w{number}", name)
            if number == 45:
                for nested in (1, 2):
                    _child(path, str(nested), f"{sid}:45:{nested}", "running" if nested == 1 else "completed",
                           f"lead{nested}", f"Lead helper {nested}")
            if number == 50:
                _child(path, "1", f"{sid}:50:1", "completed", "done1", "Done helper")
                deep = _child(path, "2", f"{sid}:50:2", "completed", "done2", "Done reviewer")
                _child(deep, "1", f"{sid}:50:2:1", "completed", "deep", "Deep target")
    finally:
        opened.store.close()
    return sid


def _connect(page, base: str, tokens: dict, url: str) -> None:
    from playwright.sync_api import expect

    page.goto(url)
    field = page.get_by_label("Serve token")
    field.fill(tokens["controller_token"])
    field.press("Enter")
    expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)


def check_tree_scale(browser, base: str, tokens: dict, home: Path, artifacts: Path) -> None:
    """N1/N4: a root with more runs than the old cap reaches every direct child; deep links
    load their branch; one-line rows, collapsed branches, filter, and arrow keys."""
    from playwright.sync_api import expect

    with ThreadPoolExecutor(max_workers=1) as pool:
        sid = pool.submit(_seed_scale, home / "zeta", home).result(timeout=60)
    shots = artifacts / "child-tree-scale"
    shots.mkdir(parents=True, exist_ok=True)
    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
        _connect(page, base, tokens, base)
        page.locator(f'.session-select[data-session="{sid}"]').click()
        expect(page.locator("#catalog")).to_be_visible()
        page.get_by_role("button", name="Child agents").click()
        tree = page.locator("#child-tree")
        late = tree.get_by_role("button", name="Late direct child", exact=True)
        expect(late).to_be_visible(timeout=15000)
        expect(page.locator("#child-list-status")).to_have_text("")
        expect(tree.locator(":scope > li")).to_have_count(DIRECT)
        # the sessions sidebar gives the tree its width while the child panel is open
        expect(page.locator("#catalog")).to_be_hidden()
        assert page.locator(".child-tree-pane").bounding_box()["width"] > 450
        # one-line rows: a long name ends in an ellipsis and keeps its full text as a tooltip
        bulk = tree.locator(f'button[data-select][data-run="{sid}:1"]')
        assert bulk.bounding_box()["height"] < 40, bulk.bounding_box()
        assert bulk.get_attribute("title").startswith("Bulk branch with a very long description")
        # finished branches start collapsed (the 1,001-run branch is not read); running ones open
        expect(tree.get_by_role("button", name=f"Nested runs under {bulk.get_attribute('title')}")).to_have_attribute(
            "aria-expanded", "false")
        expect(tree.get_by_role("button", name="Bulk run 1", exact=True)).to_have_count(0)
        expect(tree.get_by_role("button", name="Lead helper 2", exact=True)).to_be_visible(timeout=15000)
        expect(tree.get_by_role("button", name="Done helper", exact=True)).to_have_count(0)
        page.screenshot(path=shots / "tree-1440-light.png")
        # a late direct child opens its transcript
        late.click()
        expect(page.locator("#child-entries")).to_contain_text(f"w{DIRECT} child answer", timeout=15000)
        # opening a large branch reads it on demand
        tree.get_by_role("button", name=f"Nested runs under {bulk.get_attribute('title')}").click()
        expect(tree.get_by_role("button", name=f"Bulk run {BULK}", exact=True)).to_be_attached(timeout=15000)
        bulk.focus()
        page.keyboard.press("ArrowLeft")
        expect(tree.get_by_role("button", name="Bulk run 1", exact=True)).to_have_count(0)
        # arrow keys move through visible rows; one tab stop for the whole tree
        expect(bulk).to_be_focused()
        page.keyboard.press("ArrowDown")
        expect(tree.locator(f'button[data-select][data-run="{sid}:2"]')).to_be_focused()
        page.keyboard.press("End")
        expect(late).to_be_focused()
        page.keyboard.press("Home")
        expect(bulk).to_be_focused()
        assert tree.locator("button[tabindex='0']").count() == 1
        # filter by name and by state
        page.get_by_label("Filter runs").fill("late direct")
        expect(tree.locator("button[data-select]")).to_have_count(1)
        page.get_by_label("Filter runs").fill("")
        page.get_by_label("State").select_option("failed")
        expect(tree.locator("button[data-select]")).to_have_text(["Worker 7"])
        page.get_by_label("State").select_option("running")
        expect(tree.locator("button[data-select]")).to_have_text(["Live lead", "Lead helper 1"])
        page.get_by_label("State").select_option("")
        # closing the panel brings the sessions sidebar back
        page.get_by_role("button", name="Parent transcript").click()
        expect(page.locator("#catalog")).to_be_visible()
        assert not errors, errors
    for width, height, scheme in ((1440, 900, "light"), (390, 844, "dark")):
        with browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme) as ctx:
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
            # a deep link to a run two collapsed branches down reads each branch, then opens it
            _connect(page, base, tokens, f"{base}#session={sid}&panel=children&child={sid}:50:2:1")
            expect(page.locator("#child-entries")).to_contain_text("deep child answer", timeout=15000)
            expect(page.locator("#child-title")).to_have_text("Deep target")
            if width > 600:
                expect(page.locator("#child-tree").get_by_role("button", name="Deep target", exact=True)).to_have_attribute(
                    "aria-current", "true")
                expect(page.locator("#child-tree").get_by_role("button", name="Deep target", exact=True)).to_be_in_viewport()
                page.screenshot(path=shots / f"deeplink-{width}-{scheme}.png")
            else:
                page.get_by_role("button", name="Child tree", exact=True).click()
                expect(page.locator("#child-tree").get_by_role("button", name="Deep target", exact=True)).to_be_visible()
                page.screenshot(path=shots / f"tree-{width}-{scheme}.png")
            # a run that does not exist says so and leaves the user in the tree
            page.close()
            page = ctx.new_page()
            page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
            _connect(page, base, tokens, f"{base}#session={sid}&panel=children&child={sid}:50:9")
            expect(page.locator("#child-list-status")).to_have_text("Child run not found.", timeout=15000)
            expect(page.locator("#child-tree").get_by_role("button", name="Done branch", exact=True)).to_be_visible()
            expect(page.locator("#child-detail")).to_be_hidden()
            assert "child=" not in page.url, page.url
            assert not errors, errors
    print("child tree scale smoke: every direct child, lazy branches, deep links, filter, arrow keys passed")
