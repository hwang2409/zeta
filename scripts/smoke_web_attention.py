"""Synthetic approvals and project queue scenarios for smoke_web_wheel.py."""

import json
from concurrent.futures import ThreadPoolExecutor

from playwright.sync_api import expect


def seed(home):
    from zeta.attention_records import AttentionStore
    from zeta.core.session import SessionManager
    from zeta.storage_format import WRITER_EPOCH

    manager = SessionManager(home / "zeta", user_home=home)
    project = manager.project_registry.create_project("Browser fixture", "Synthetic browser queue", str(home.resolve()))
    for name in ("Approval owner", "Stored predecessor"):
        session = manager.create(provider="ollama", model="fixture:1", cwd=home, auto_project=False,
                                 project_id=project.project_id, name=name)
        try:
            if name == "Approval owner":
                root = session.store.session_id
                continue
            owner = session.store.session_id
            store = AttentionStore(session.store.session_dir, writer_epoch=WRITER_EPOCH)
            records = [store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                                     entry_seq=None, title=title, why="Synthetic queue detail", kind=kind)
                       for title, kind in (("Pick a route", "decision"), ("Read this FYI", "answer"),
                                           ("Waiting for reply", "decision"))]
        finally:
            session.store.close()
    return project.project_id, root, owner, [item.id for item in records]


def login(page, base, tokens, observer=False):
    page.goto(base)
    if observer:
        page.get_by_label("Connect as").select_option("observer")
    field = page.get_by_label("Serve token")
    field.fill(tokens["observer_token" if observer else "controller_token"])
    field.press("Enter")
    expect(page.locator("#connection")).to_have_text("Connected")


def inbox(page, project, view="action"):
    get = page.locator
    if not get("#project-inbox").evaluate("node => node.open"):
        get("#project-inbox summary").click()
    get("#inbox-project").select_option(project)
    get("#inbox-filter").select_option(view)
    return get("#inbox-rows")


def check_queue(page, observer, project, root, owner_id, ids, writes, home, artifacts):
    rows = inbox(page, project)
    expect(rows.get_by_text("Pick a route", exact=True)).to_be_visible()
    expect(rows.get_by_text("Read this FYI", exact=True)).to_have_count(0)
    page.get_by_role("button", name="Review actions: Pick a route").click()
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_hidden()
    expect(page.locator("#inbox-write-sender")).to_contain_text(root)
    reply_text = "Pick <b>route A</b>\nSecond line of reply"
    page.get_by_label("Message body").fill(reply_text)
    page.get_by_role("button", name="Reply and close").click()
    expect(rows.get_by_text("Pick a route", exact=True)).to_have_count(0)
    stored = json.loads((home / "zeta" / "sessions" / owner_id / "attention" / f"{ids[0]}.json").read_text())
    assert stored["decision"] == reply_text, f"stored decision lost line 2: {stored['decision']!r}"
    expect(page.locator("#inbox-feedback")).to_have_text("replied to 1 attention item(s)")
    page.get_by_label("View", exact=True).select_option("fyi")
    page.get_by_role("button", name="Review actions: Read this FYI").click()
    page.get_by_role("button", name="Dismiss", exact=True).click()
    expect(page.locator("#inbox-feedback")).to_have_text(f"dismissed {ids[1]}")
    page.get_by_label("View", exact=True).select_option("done")
    expect(rows.get_by_text("Pick a route", exact=True)).to_be_visible()
    expect(rows.get_by_text("Read this FYI", exact=True)).to_be_visible()
    expect(rows.get_by_text("Closed by message", exact=False)).to_have_count(1)
    assert [call for method, call in writes if method == "slash_run"] == [
        {"session_id": root, "text": f"/decisions batch {json.dumps([{'id': ids[0], 'reply': reply_text}], separators=(',', ':'))}"},
        {"session_id": root, "text": f"/decisions dismiss {ids[1]}"},
    ]

    page.get_by_label("View", exact=True).select_option("action")
    page.get_by_role("button", name="Review actions: Waiting for reply").click()
    page.get_by_label("Message body").fill("<b>literal inbox body</b>")
    page.get_by_role("button", name="Send correlated message").click()
    expect(page.locator("#inbox-feedback")).to_contain_text("Message sent")
    sent, = [call for method, call in writes if method == "project_inbox_send"]
    assert sent["project_id"] == project and sent["mutation"]["in_reply_to"] == ids[2]
    assert sent["mutation"]["delivery_id"] and "to_session" not in sent["mutation"]
    page.get_by_label("View", exact=True).select_option("inbox")
    button = page.get_by_role("button", name="Read message: Re: Waiting for reply", exact=True)
    button.click()
    detail = page.locator("#inbox-detail")
    expect(detail.locator("pre")).to_have_text("<b>literal inbox body</b>")
    expect(detail.locator("b")).to_have_count(0)
    page.screenshot(path=artifacts / "07-project-inbox-light.png")

    inbox(observer, project, "inbox")
    observer.get_by_role("button", name="Read message: Re: Waiting for reply", exact=True).click()
    expect(observer.locator("#inbox-detail")).to_have_text("Message bodies require controller access.")
    observer.get_by_role("button", name="New project message").click()
    expect(observer.get_by_role("button", name="Send message", exact=True)).to_be_disabled()
    expect(observer.locator("#inbox-write-help")).to_contain_text("Observers")


def check_attention(browser, base, tokens, home, artifacts):
    with ThreadPoolExecutor(max_workers=1) as executor:
        project, root, owner_id, ids = executor.submit(seed, home).result(timeout=15)
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as context:
        owner = context.new_page()
        writes = []
        block_tail = False

        def route(client):
            nonlocal block_tail
            upstream = client.connect_to_server()

            def request(raw):
                nonlocal block_tail
                frame = json.loads(raw)
                method = frame["method"]
                if method in {"approve", "deny", "slash_run", "project_inbox_send"}:
                    writes.append((method, frame["params"]))
                if method == "session_history_and_subscribe":
                    block_tail = False
                upstream.send(raw)

            def response(raw):
                frame = json.loads(raw)
                if not (block_tail and frame.get("method") == "event"):
                    client.send(raw)

            client.on_message(request)
            upstream.on_message(response)

        owner.route_web_socket("**/web/socket", route)
        login(owner, base, tokens)
        owner.get_by_role("button", name="Approval owner", exact=True).click()
        expect(owner.locator("#access")).to_have_text("Stored · read-only")
        owner.get_by_role("button", name="Resume session").click(timeout=5000)
        expect(owner.locator("#access")).to_have_text("Live · owner")
        draft = owner.get_by_role("textbox", name="Message", exact=True)
        draft.fill("Fixture approval")
        expect(owner.locator("#send")).to_be_enabled()
        draft.press("Control+Enter")
        cards = owner.locator("#approval-cards > li")
        try:
            expect(cards).to_have_count(1)
        except AssertionError as exc:
            raise AssertionError(owner.locator("#entries").inner_text() + " | " + owner.locator("#delivery-status").inner_text()) from exc
        expect(cards.locator("pre").last).to_contain_text("<b>literal approval</b>")
        expect(cards.locator("b")).to_have_count(0)
        expect(owner.locator("#session-status")).to_contain_text("1 approval waiting · review in Pending approvals above")
        expect(owner.locator("details.tool summary span").last).to_have_text("Waiting for approval")
        request_id = cards.locator(".meta").inner_text()
        owner.get_by_role("button", name="Reload transcript").click()
        expect(cards).to_have_count(1)
        expect(cards.locator(".meta")).to_have_text(request_id)
        expect(cards.get_by_role("button", name="Approve once")).to_be_enabled()
        expect(owner.locator("#session-status")).to_contain_text("1 approval waiting · review in Pending approvals above")
        expect(owner.locator("details.tool summary span").last).to_have_text("Waiting for approval")
        owner.screenshot(path=artifacts / "06-pending-approval-light.png")
        inbox(owner, project)
        owner.get_by_role("button", name="Review actions: Pick a route").click()
        expect(owner.get_by_role("button", name="Reply and close")).to_be_disabled()
        expect(owner.locator("#inbox-write-help")).to_contain_text("become idle")
        owner.get_by_role("button", name="Cancel", exact=True).click()

        peer = context.new_page()
        login(peer, base, tokens)
        peer.get_by_role("button", name="Approval owner", exact=True).click()
        expect(peer.locator("#approval-cards .meta")).to_have_text(request_id)
        expect(peer.get_by_role("button", name="Deny", exact=True)).to_be_disabled()
        peer.reload()
        login(peer, base, tokens)
        peer.get_by_role("button", name="Approval owner", exact=True).click()
        peer.get_by_role("button", name="Join live work").click()
        block_tail = True  # Let a real competing decision win before the owner sees its event.
        peer.get_by_role("button", name="Deny", exact=True).click()
        expect(peer.locator("#approval-status")).to_have_text("Denial recorded.")
        owner.get_by_role("button", name="Approve once").click()
        expect(owner.locator("#approval-status")).to_have_text("Request already resolved or expired.")
        expect(cards).to_have_count(0)
        expect(owner.locator("#session-status")).to_have_text("Ready")
        assert writes == [("approve", {"request_id": request_id})]
        peer.close()

        draft.fill("Fixture approval")
        expect(owner.locator("#send")).to_be_enabled()
        draft.press("Control+Enter")
        expect(cards).to_have_count(1)
        next_id = cards.locator(".meta").inner_text()
        assert next_id != request_id
        cards.get_by_role("button", name="Approve once").click()
        expect(owner.locator("#approval-status")).to_have_text("Approval recorded.")
        expect(cards).to_have_count(0)
        expect(owner.locator("#session-status")).to_have_text("Ready")
        assert writes[-1] == ("approve", {"request_id": next_id})

        observer = context.new_page()
        login(observer, base, tokens, observer=True)
        check_queue(owner, observer, project, root, owner_id, ids, writes, home, artifacts)
        # A detached control retained across selection must not send to the old
        # root or to a newly opened one, regardless of its disabled DOM state.
        draft.fill("Fixture approval")
        expect(owner.locator("#send")).to_be_enabled()
        draft.press("Control+Enter")
        expect(cards).to_have_count(1)
        stale = cards.get_by_role("button", name="Deny").element_handle()
        owner.get_by_role("button", name="Stored predecessor", exact=True).click()
        expect(owner.locator("#session-title")).to_have_text("Stored predecessor")
        expect(cards).to_have_count(0)
        before = list(writes)
        stale.evaluate("button => button.onclick()")
        owner.get_by_role("button", name="Reload transcript").click()
        expect(owner.locator("#access")).to_have_text("Stored · read-only")
        assert writes == before
    print("attention smoke: literal approval and inbox text, reload, decision race, root switch, action/FYI/done and correlated write passed")
