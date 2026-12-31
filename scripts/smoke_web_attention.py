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


def check_queue(page, observer, project, root, owner_id, ids, writes, home, artifacts, page_errors):
    rows = inbox(page, project)
    expect(rows.get_by_text("Pick a route", exact=True)).to_be_visible()
    expect(rows.get_by_text("Read this FYI", exact=True)).to_have_count(0)
    page.get_by_role("button", name="Review actions: Pick a route").click()
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_hidden()
    # Minor 8: Message kind and title are hidden for Reply and close.
    expect(page.locator("#inbox-kind")).to_be_hidden()
    expect(page.locator("#inbox-title")).to_be_hidden()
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
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_visible()
    # B1: New project message right after an FYI Review form must not keep Dismiss or FYI help.
    page.get_by_role("button", name="New project message").click()
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_hidden()
    expect(page.locator("#inbox-write-help")).not_to_contain_text("FYI")
    expect(page.locator("#inbox-write-sender")).to_contain_text(root)
    expect(page.locator("#inbox-kind")).to_be_visible()
    expect(page.locator("#inbox-title")).to_be_visible()
    expect(page.locator("#inbox-title")).to_be_enabled()
    page.get_by_role("button", name="Cancel", exact=True).click()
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

    # B1: owner opens New project message twice and sends both with no pageerror.
    for idx in (1, 2):
        page.get_by_role("button", name="New project message").click()
        expect(page.locator("#inbox-write-sender")).to_contain_text(root)
        expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_hidden()
        expect(page.locator("#inbox-kind")).to_be_visible()
        expect(page.locator("#inbox-title")).to_be_visible()
        expect(page.locator("#inbox-title")).to_be_enabled()
        expect(page.locator("#inbox-body")).to_be_enabled()
        page.get_by_label("Message title").fill(f"Owner project note {idx}")
        page.get_by_label("Message body").fill(f"Owner note body {idx}")
        page.get_by_role("button", name="Send message", exact=True).click()
        expect(page.locator("#inbox-feedback")).to_contain_text("Message sent")
    assert not page_errors, f"B1 pageerror: {page_errors!r}"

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
        page_errors = []
        owner.on("pageerror", lambda err: page_errors.append(str(err)))
        writes = []
        block_tail = False
        drop_approve_reply = False
        active_session_ws = None

        def route(client):
            nonlocal block_tail, drop_approve_reply, active_session_ws
            upstream = client.connect_to_server()
            dropped_approve_id = None

            def request(raw):
                nonlocal block_tail, active_session_ws, dropped_approve_id
                frame = json.loads(raw)
                method = frame["method"]
                if method in {"approve", "deny", "slash_run", "project_inbox_send"}:
                    writes.append((method, frame["params"]))
                if method == "approve" and drop_approve_reply:
                    dropped_approve_id = frame["id"]
                if method == "session_history_and_subscribe":
                    block_tail = False
                    active_session_ws = (client, upstream)
                upstream.send(raw)

            def response(raw):
                nonlocal drop_approve_reply, dropped_approve_id
                frame = json.loads(raw)
                if dropped_approve_id is not None and drop_approve_reply:
                    if frame.get("method") == "event":
                        return
                    if frame.get("id") == dropped_approve_id:
                        drop_approve_reply = False
                        dropped_approve_id = None
                        upstream.close()
                        client.close()
                        return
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
        expect(peer.locator("#approval-panel")).to_be_hidden()
        owner.get_by_role("button", name="Approve once").click()
        # Minor 5: lost race names the winning decision from approval_end.
        expect(owner.locator("#approval-status")).to_have_text("Another tab or device already denied this.")
        expect(cards).to_have_count(0)
        expect(owner.locator("#approval-panel")).to_be_hidden()
        expect(owner.locator("#session-status")).to_have_text("Ready")
        # Minor 3: denied tool card reads "Denied", not "Error".
        expect(owner.locator("details.tool summary span").last).to_have_text("Denied")
        assert writes == [("approve", {"request_id": request_id})]
        peer.close()

        # M1 + Minor 1 + M4 + Minor 2 + Minor 3: 3000-char request, hit-testable Approve, raw string args, deny, then next request clears notice.
        draft.fill("Fixture approval long")
        expect(owner.locator("#send")).to_be_enabled()
        draft.press("Control+Enter")
        expect(cards).to_have_count(1)
        long_id = cards.locator(".meta").inner_text()
        assert long_id != request_id
        # M4: previous notice ("Another tab or device already denied this.") is gone above the new card.
        expect(owner.locator("#approval-status")).to_have_text("")
        # M1: Approve button is in viewport and hit-testable without scrolling, with one scroll region only.
        hit = cards.get_by_role("button", name="Approve once").evaluate("""btn => {
          const r = btn.getBoundingClientRect();
          const panel = document.getElementById("approval-panel").getBoundingClientRect();
          const cx = r.left + r.width / 2;
          const cy = r.top + r.height / 2;
          const topEl = document.elementFromPoint(cx, cy);
          return {
            inViewport: r.top >= 0 && r.left >= 0 && r.bottom <= window.innerHeight && r.right <= window.innerWidth,
            inPanel: r.top >= panel.top && r.bottom <= panel.bottom,
            hit: Boolean(topEl && (topEl === btn || btn.contains(topEl))),
          };
        }""")
        assert hit["inViewport"] and hit["inPanel"] and hit["hit"], f"M1 failed: {hit!r}"
        pre_overflow = cards.locator("pre").last.evaluate("el => getComputedStyle(el).overflowY")
        assert pre_overflow == "visible", f"M1 nested scroll region: pre overflowY={pre_overflow!r}"
        # Minor 1: raw string arguments (real newline, tab, quotes) and JSON for non-string arguments.
        pre_text = cards.locator("pre").last.inner_text()
        assert '\n\tsecond "quoted" line' in pre_text, f"Minor 1 raw string missing: {pre_text!r}"
        assert "\\n" not in pre_text and "\\t" not in pre_text, f"Minor 1 escaped string: {pre_text!r}"
        assert "timeout: 15" in pre_text, f"Minor 1 non-string arg missing: {pre_text!r}"
        cards.get_by_role("button", name="Deny", exact=True).click()
        expect(owner.locator("#approval-status")).to_have_text("Denial recorded.")
        expect(cards).to_have_count(0)
        expect(owner.locator("#approval-panel")).to_be_hidden()
        expect(owner.locator("#session-status")).to_have_text("Ready")
        expect(owner.locator("details.tool summary span").last).to_have_text("Denied")

        # M4 + M2 + M5: new request clears old Denial notice; offline keeps card disabled with reason; keyboard approve focuses #draft.
        draft.fill("Fixture approval")
        expect(owner.locator("#send")).to_be_enabled()
        draft.press("Control+Enter")
        expect(cards).to_have_count(1)
        m4_id = cards.locator(".meta").inner_text()
        expect(owner.locator("#approval-status")).to_have_text("")

        context.set_offline(True)
        assert active_session_ws is not None
        active_session_ws[1].close()
        active_session_ws[0].close()
        try:
            expect(cards).to_have_count(1)
            expect(cards.get_by_role("button", name="Approve once")).to_be_disabled()
            expect(cards.get_by_role("button", name="Deny", exact=True)).to_be_disabled()
            expect(owner.locator("#approval-help")).to_have_text(
                "Connection lost. You can decide after the session reconnects."
            )
            offline_before = len(writes)
            cards.get_by_role("button", name="Approve once").evaluate("button => button.onclick()")
            assert len(writes) == offline_before
        finally:
            context.set_offline(False)
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(cards).to_have_count(1, timeout=15000)
        expect(cards.get_by_role("button", name="Approve once")).to_be_enabled(timeout=15000)
        expect(owner.locator("#approval-help")).to_have_text("")

        approve_btn = cards.get_by_role("button", name="Approve once")
        approve_btn.focus()
        expect(approve_btn).to_be_focused()
        approve_btn.press("Enter")
        expect(owner.locator("#approval-status")).to_have_text("Approval recorded.")
        expect(cards).to_have_count(0)
        expect(owner.locator("#approval-panel")).to_be_hidden()
        expect(owner.locator("#session-status")).to_have_text("Ready")
        assert writes[-1] == ("approve", {"request_id": m4_id})
        expect(owner.locator("#draft")).to_be_focused()

        # Minor 6: dropped approve reply after server processed it -> reclaim shows "Approval recorded." without resending.
        draft.fill("Fixture approval")
        expect(owner.locator("#send")).to_be_enabled()
        draft.press("Control+Enter")
        expect(cards).to_have_count(1)
        m6_id = cards.locator(".meta").inner_text()
        expect(owner.locator("#approval-status")).to_have_text("")
        drop_approve_reply = True
        before_m6 = len(writes)
        cards.get_by_role("button", name="Approve once").click()
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(cards).to_have_count(0, timeout=15000)
        expect(owner.locator("#approval-panel")).to_be_hidden()
        expect(owner.locator("#approval-status")).to_have_text("Approval recorded.", timeout=15000)
        expect(owner.locator("#session-status")).to_have_text("Ready", timeout=15000)
        assert not drop_approve_reply
        assert writes[before_m6:] == [("approve", {"request_id": m6_id})]

        observer = context.new_page()
        login(observer, base, tokens, observer=True)
        check_queue(owner, observer, project, root, owner_id, ids, writes, home, artifacts, page_errors)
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
        assert not page_errors, f"unexpected pageerror: {page_errors!r}"
    print("attention smoke: literal approval and inbox text, reload, decision race, root switch, action/FYI/done and correlated write passed")
