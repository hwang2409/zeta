"""Smoke: the child tree and a child transcript of a stored root (not resident on serve)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STORED_NOTICE = "Stored child transcript · read-only. Refresh child agents for newer messages."


def _child(parent_dir: Path, local_id: str, run_id: str, state: str, text: str) -> Path:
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
            depth=run_id.count(":"), agent_type="general", description=f"Stored {text} child",
        )
        child.append_message(with_message_origin(
            Message(MessageRole.USER, [TextContent(f"{text} child task")]), MessageOrigin.USER,
        ))
        child.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"{text} child answer")]))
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
            # every depth comes from the stored listing, with the failed child's status
            for name in ("Stored first child", "Stored nested child", "Stored broken child"):
                expect(tree.get_by_role("button", name=name, exact=True)).to_be_visible(timeout=15000)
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
    print("child-stored smoke: stored child tree and transcript passed")
