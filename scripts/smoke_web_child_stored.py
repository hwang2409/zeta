"""Smoke: the child tree and a child transcript of a stored root (not resident on serve)."""

from __future__ import annotations

import json
import os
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
    # a child deep link opens the stored root's child transcript in a fresh context and keeps child in the hash (N2)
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
        assert "panel=children" in page.url and (
            f"child={sid}%3A1%3A1" in page.url or f"child={sid}:1:1" in page.url
        ), f"N2: deep link lost panel/child in hash: {page.url!r}"
        page.locator("#child-tree").get_by_role("button", name="Stored first child", exact=True).click()
        expect(page.locator("#child-entries")).to_contain_text("first child answer", timeout=15000)
        assert page.url.endswith((f"child={sid}%3A1", f"child={sid}:1")), page.url
        # N2: Back then Forward replays child selection with matching URL
        page.go_back()
        expect(page.locator("#child-entries")).to_contain_text("nested child answer", timeout=15000)
        assert "panel=children" in page.url and (
            f"child={sid}%3A1%3A1" in page.url or f"child={sid}:1:1" in page.url
        ), f"N2: Back lost child in hash: {page.url!r}"
        page.go_forward()
        expect(page.locator("#child-entries")).to_contain_text("first child answer", timeout=15000)
        assert page.url.endswith((f"child={sid}%3A1", f"child={sid}:1")), f"N2: Forward lost child: {page.url!r}"
        assert not errors, errors
    # N2: 390 narrow Back/Forward through Child agents -> child -> Child tree -> Back -> Forward
    with browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark") as ctx:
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
        expect(tree.get_by_role("button", name="Stored first child", exact=True)).to_be_visible(timeout=15000)
        tree.get_by_role("button", name="Stored first child", exact=True).click()
        expect(page.locator("#child-entries")).to_contain_text("first child answer", timeout=15000)
        assert "panel=children" in page.url and (
            f"child={sid}%3A1" in page.url or f"child={sid}:1" in page.url
        ), page.url
        page.locator("#child-back-tree").click()
        expect(tree.get_by_role("button", name="Stored first child", exact=True)).to_be_visible(timeout=15000)
        assert "panel=children" in page.url and "child=" not in page.url, f"N2: Child tree kept child in hash: {page.url!r}"
        # Back returns to child detail; Forward returns to tree; Back 3x -> Forward 2x replays panel + child
        page.go_back()
        expect(page.locator("#child-entries")).to_contain_text("first child answer", timeout=15000)
        assert "panel=children" in page.url and (
            f"child={sid}%3A1" in page.url or f"child={sid}:1" in page.url
        ), f"N2: Back after Child tree disagreed with URL: {page.url!r}"
        page.go_back()
        expect(tree.get_by_role("button", name="Stored first child", exact=True)).to_be_visible(timeout=15000)
        assert "panel=children" in page.url and "child=" not in page.url, page.url
        page.go_back()
        expect(page.locator("#children")).to_be_hidden(timeout=15000)
        assert "panel=" not in page.url, page.url
        page.go_forward()
        expect(page.locator("#children")).to_be_visible(timeout=15000)
        assert "panel=children" in page.url and "child=" not in page.url, f"N2: Forward 1 failed: {page.url!r}"
        page.go_forward()
        expect(page.locator("#child-entries")).to_contain_text("first child answer", timeout=15000)
        assert "panel=children" in page.url and (
            f"child={sid}%3A1" in page.url or f"child={sid}:1" in page.url
        ), f"N2: Forward 2 failed: {page.url!r}"
        assert not errors, errors
    check_tree_scale(browser, base, tokens, home, artifacts, other_sid=sid)
    check_open_branch_rotation(browser, base, tokens, home)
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


def check_tree_scale(browser, base: str, tokens: dict, home: Path, artifacts: Path, *, other_sid: str) -> None:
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
                # r2: same-tab hash change to a missing child clears the detail pane and shows not-found in view.
                page.evaluate(f"() => {{ location.hash = '#session={sid}&panel=children&child={sid}:50:999'; }}")
                expect(page.locator("#child-detail")).to_be_hidden(timeout=15000)
                expect(page.locator("#child-list-status")).to_have_text("Child run not found.", timeout=15000)
                expect(page.locator("#child-list-status")).to_be_in_viewport()
                expect(page.locator("#child-detail-empty-help")).to_contain_text("Child run not found.")
                assert "child=" not in page.url, page.url
                # r2: same-tab hash change back to an existing nested child scrolls its row into view.
                page.evaluate("() => { document.querySelector('.child-tree-pane').scrollTop = 0; }")
                page.evaluate(f"() => {{ location.hash = '#session={sid}&panel=children&child={sid}:50:2:1'; }}")
                expect(page.locator("#child-title")).to_have_text("Deep target", timeout=15000)
                expect(page.locator("#child-tree").get_by_role("button", name="Deep target", exact=True)).to_be_in_viewport(
                    timeout=15000)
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
    # N2: Forward replays the panel, then a nested child whose branches this root has not read
    # (Back to another session cleared the level cache)
    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
        _connect(page, base, tokens, f"{base}#session={other_sid}")
        expect(page.locator("#session-title")).to_have_text("Stored parent fixture", timeout=15000)
        page.locator(f'.session-select[data-session="{sid}"]').click()
        expect(page.locator("#session-title")).to_have_text("Large tree fixture", timeout=15000)
        page.get_by_role("button", name="Child agents").click()
        tree = page.locator("#child-tree")
        tree.get_by_role("button", name="Nested runs under Done branch").click(timeout=15000)
        tree.get_by_role("button", name="Nested runs under Done reviewer").click(timeout=15000)
        tree.get_by_role("button", name="Deep target", exact=True).click(timeout=15000)
        expect(page.locator("#child-entries")).to_contain_text("deep child answer", timeout=15000)
        for _ in range(3):
            page.go_back()
        expect(page.locator("#session-title")).to_have_text("Stored parent fixture", timeout=15000)
        expect(page.locator("#children")).to_be_hidden()
        page.go_forward()
        expect(page.locator("#session-title")).to_have_text("Large tree fixture", timeout=15000)
        page.go_forward()
        expect(tree.get_by_role("button", name="Done branch", exact=True)).to_be_visible(timeout=15000)
        assert "panel=children" in page.url and "child=" not in page.url, f"N2: Forward to the panel failed: {page.url!r}"
        expect(tree.get_by_role("button", name="Deep target", exact=True)).to_have_count(0)
        page.go_forward()
        expect(page.locator("#child-entries")).to_contain_text("deep child answer", timeout=15000)
        expect(page.locator("#child-title")).to_have_text("Deep target")
        assert f"child={sid}%3A50%3A2%3A1" in page.url or f"child={sid}:50:2:1" in page.url, (
            f"N2: Forward lost the nested child: {page.url!r}")
        assert not errors, errors
    print("child tree scale smoke: every direct child, lazy branches, deep links, filter, arrow keys passed")


OPEN_BRANCHES = 20  # more than children.js's 16-branch refresh cap


def _write_lifecycle(slot: Path, run_id: str, *, state: str, description: str, started_at: str) -> None:
    slot.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "agent_type": "general", "current_step": "done" if state != "running" else "working",
        "depth": run_id.count(":"), "description": description, "elapsed": 1.0,
        "finished_at": "2026-11-08T00:05:00+00:00" if state != "running" else None,
        "handle": run_id, "model": "fixture:1", "started_at": started_at,
        "state": state, "tool_calls": 0, "turns_used": 1,
    }
    if state != "running":
        record["final_result"] = f"{description} {state}"
    tmp = slot / "agent_lifecycle.json.tmp"
    tmp.write_text(json.dumps(record))
    os.replace(tmp, slot / "agent_lifecycle.json")


def _seed_open_rotation(zeta_home: Path, user_home: Path) -> tuple[str, Path]:
    from zeta.core.session import SessionManager

    opened = SessionManager(zeta_home, user_home=user_home).create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="Open branch rotation fixture",
    )
    sid = opened.metadata.session_id
    root = opened.store.session_dir
    try:
        for number in range(1, OPEN_BRANCHES + 1):
            branch_id = f"{sid}:{number}"
            branch_dir = root / "agents" / str(number)
            name = "Late open branch" if number == OPEN_BRANCHES else f"Open branch {number}"
            started = f"2026-11-08T00:{number // 60:02d}:{number % 60:02d}+00:00"
            _write_lifecycle(branch_dir, branch_id, state="running", description=name, started_at=started)
            child_name = "Late nested worker" if number == OPEN_BRANCHES else f"Branch {number} child"
            _write_lifecycle(
                branch_dir / "agents" / "1", f"{branch_id}:1", state="running",
                description=child_name, started_at=started,
            )
        empty_id = f"{sid}:{OPEN_BRANCHES + 1}"
        empty_dir = root / "agents" / str(OPEN_BRANCHES + 1)
        _write_lifecycle(
            empty_dir, empty_id, state="completed", description="Empty slot branch",
            started_at="2026-11-08T00:02:00+00:00",
        )
        (empty_dir / "agents" / "1").mkdir(parents=True)  # counted in child_count, no lifecycle yet
    finally:
        opened.store.close()
    return sid, root / "agents" / str(OPEN_BRANCHES) / "agents" / "1"


def check_open_branch_rotation(browser, base: str, tokens: dict, home: Path) -> None:
    """Branches past the 16-per-refresh cap still load and refresh instead of starving."""
    from playwright.sync_api import expect

    with ThreadPoolExecutor(max_workers=1) as pool:
        sid, late_nested_slot = pool.submit(_seed_open_rotation, home / "zeta", home).result(timeout=30)
    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
        _connect(page, base, tokens, base)
        page.locator(f'.session-select[data-session="{sid}"]').click()
        page.get_by_role("button", name="Child agents").click()
        tree = page.locator("#child-tree")
        refresh_btn = page.locator("#child-refresh")
        expect(tree.get_by_role("button", name="Late open branch", exact=True)).to_be_visible(timeout=15000)
        expect(refresh_btn).to_have_attribute("aria-disabled", "false", timeout=15000)
        late_nested = tree.get_by_role("button", name="Late nested worker", exact=True)
        for _ in range(3):
            if late_nested.count() > 0:
                break
            refresh_btn.click()
            expect(refresh_btn).to_have_attribute("aria-disabled", "false", timeout=15000)
        expect(late_nested).to_be_visible(timeout=2000)
        expect(tree.get_by_text("Loading nested runs…", exact=True)).to_have_count(0)
        late_tag = tree.locator(".child-row", has=page.get_by_role("button", name="Late nested worker", exact=True)).locator(".tag").first
        expect(late_tag).to_have_text("running")
        # Finishing the nested run updates its status even while 19 earlier branches remain active.
        _write_lifecycle(
            late_nested_slot, f"{sid}:{OPEN_BRANCHES}:1", state="completed",
            description="Late nested worker", started_at=f"2026-11-08T00:00:{OPEN_BRANCHES:02d}+00:00",
        )
        for _ in range(3):
            if late_tag.inner_text() == "completed":
                break
            refresh_btn.click()
            expect(refresh_btn).to_have_attribute("aria-disabled", "false", timeout=15000)
        expect(late_tag).to_have_text("completed", timeout=2000)
        # A branch with child slots but no lifecycle yet shows a note when opened.
        tree.get_by_role("button", name="Nested runs under Empty slot branch").click()
        expect(tree.get_by_text("No readable child runs yet.", exact=True)).to_be_visible(timeout=15000)
        assert not errors, errors
    print("open branch rotation smoke: >16 open branches loaded, updated, and empty slot noted")
