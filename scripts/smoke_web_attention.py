"""Synthetic approvals and project queue scenarios for smoke_web_wheel.py."""

import json
import re
from concurrent.futures import ThreadPoolExecutor

from playwright.sync_api import expect

_HEX32 = re.compile(r"\b[0-9a-f]{32}\b")
_WHY = "Choose <b>cache</b> & route\nSecond line with <script>window.__pwn=1</script>"
_OPTIONS = ["<i>route A</i>", "route B & fallback"]
_RECOMMENDATION = "<b>route A</b> for latency"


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
            for idx in range(1, 23):
                store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                              entry_seq=None, title=f"Bulk FYI {idx:02d}",
                              why=f"Bulk detail {idx:02d}", kind="answer")
            records = [
                store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                              entry_seq=None, title="Pick a route", why=_WHY,
                              options=_OPTIONS, recommendation=_RECOMMENDATION, kind="decision"),
                store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                              entry_seq=None, title="Read this FYI", why="Synthetic queue detail", kind="answer"),
                store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                              entry_seq=None, title="Waiting for reply", why="Synthetic queue detail", kind="decision"),
            ]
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
    # M3 + Minor 7: relative age on rows, no raw 32-hex ids in row meta.
    first_meta = rows.locator("> li .meta").first
    expect(first_meta.locator("time")).to_be_visible()
    assert not _HEX32.search(first_meta.inner_text()), f"raw id in action row meta: {first_meta.inner_text()!r}"
    page.get_by_role("button", name="Review actions: Pick a route").click()
    # M3: Review shows stored why, options, and recommendation literally, including markup characters.
    question = page.locator("#inbox-question")
    expect(question).to_be_visible()
    expect(question.locator(".question-why")).to_have_text(_WHY)
    expect(question.locator(".question-options li")).to_have_text(_OPTIONS)
    expect(question.locator(".question-recommendation")).to_have_text(_RECOMMENDATION)
    expect(question.locator("b, i, script")).to_have_count(0)
    assert page.evaluate("window.__pwn === undefined")
    expect(page.locator("#inbox-write-status")).to_have_text("")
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
    expect(page.locator("#inbox-feedback")).to_have_text("Replied to Pick a route")
    assert not _HEX32.search(page.locator("#inbox-feedback").inner_text())
    page.get_by_label("View", exact=True).select_option("fyi")
    # Minor 7: FYI rows show "FYI" (not "answer") and no raw 32-hex ids.
    fyi_meta = rows.locator("> li .meta").first.inner_text()
    assert "FYI" in fyi_meta and "answer" not in fyi_meta and not _HEX32.search(fyi_meta), fyi_meta
    page.get_by_role("button", name="Review actions: Read this FYI").click()
    expect(page.locator("#inbox-write-status")).to_have_text("")
    expect(page.locator("#inbox-correlation")).to_contain_text("closes this FYI when delivered")
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_visible()
    # B1: New project message right after an FYI Review form must not keep Dismiss or FYI help.
    page.get_by_role("button", name="New project message").click()
    expect(page.locator("#inbox-question")).to_be_hidden()
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_hidden()
    expect(page.locator("#inbox-write-help")).not_to_contain_text("FYI")
    expect(page.locator("#inbox-write-sender")).to_contain_text(root)
    expect(page.locator("#inbox-kind")).to_be_visible()
    expect(page.locator("#inbox-title")).to_be_visible()
    expect(page.locator("#inbox-title")).to_be_enabled()
    page.get_by_role("button", name="Cancel", exact=True).click()
    page.get_by_role("button", name="Review actions: Read this FYI").click()
    page.get_by_role("button", name="Dismiss", exact=True).click()
    expect(page.locator("#inbox-feedback")).to_have_text("Dismissed Read this FYI")
    assert not _HEX32.search(page.locator("#inbox-feedback").inner_text())
    page.get_by_label("View", exact=True).select_option("done")
    expect(rows.get_by_text("Pick a route", exact=True)).to_be_visible()
    expect(rows.get_by_text("Read this FYI", exact=True)).to_be_visible()
    expect(rows.get_by_text("Closed by message", exact=False)).to_have_count(1)
    assert not _HEX32.search(rows.inner_text()), f"raw id in done rows: {rows.inner_text()!r}"
    assert [call for method, call in writes if method == "slash_run"] == [
        {"session_id": root, "text": f"/decisions batch {json.dumps([{'id': ids[0], 'reply': reply_text}], separators=(',', ':'))}"},
        {"session_id": root, "text": f"/decisions dismiss {ids[1]}"},
    ]

    # Minor 9: dismiss on page 2 keeps page 2 loaded and keeps position.
    page.get_by_label("View", exact=True).select_option("fyi")
    expect(rows.locator("> li")).to_have_count(20)
    expect(page.locator("#inbox-more")).to_be_visible()
    page.locator("#inbox-more").click()
    expect(rows.locator("> li")).to_have_count(22)
    expect(page.locator("#inbox-status")).to_have_text("22 shown")
    page2_item = rows.locator("> li").nth(20)
    page2_title = page2_item.locator("strong").inner_text()
    page2_item.get_by_role("button", name=f"Review actions: {page2_title}").click()
    page.get_by_role("button", name="Dismiss", exact=True).click()
    expect(page.locator("#inbox-feedback")).to_have_text(f"Dismissed {page2_title}")
    assert not _HEX32.search(page.locator("#inbox-feedback").inner_text())
    expect(rows.locator("> li")).to_have_count(21)
    expect(page.locator("#inbox-status")).to_have_text("21 shown")
    expect(rows.locator("> li").nth(20).locator("button")).to_be_focused()

    page.get_by_label("View", exact=True).select_option("action")
    page.get_by_role("button", name="Review actions: Waiting for reply").click()
    page.get_by_label("Message body").fill("<b>literal inbox body</b>")
    page.get_by_role("button", name="Send correlated message").click()
    expect(page.locator("#inbox-feedback")).to_contain_text("Message sent")
    assert not _HEX32.search(page.locator("#inbox-feedback").inner_text())
    sent, = [call for method, call in writes if method == "project_inbox_send"]
    assert sent["project_id"] == project and sent["mutation"]["in_reply_to"] == ids[2]
    assert sent["mutation"]["delivery_id"] and "to_session" not in sent["mutation"]
    page.get_by_label("View", exact=True).select_option("inbox")
    # Minor 7 + Minor 10: project name instead of p_... id; detail opens inside clicked row, focused, with sender/kind/time.
    inbox_row_meta = rows.locator("> li .meta").first.inner_text()
    assert "Browser fixture" in inbox_row_meta and project not in inbox_row_meta, inbox_row_meta
    button = page.get_by_role("button", name="Read message: Re: Waiting for reply", exact=True)
    clicked_li = rows.locator("> li", has=button)
    button.click()
    detail = clicked_li.locator("#inbox-detail")
    expect(detail).to_be_visible()
    expect(detail.locator("pre")).to_have_text("<b>literal inbox body</b>")
    expect(detail.locator("b")).to_have_count(0)
    expect(detail.locator(".meta")).to_contain_text("Browser fixture")
    expect(detail.locator(".meta")).to_contain_text("Reply")
    expect(detail.locator(".meta time")).to_be_visible()
    assert page.evaluate("document.getElementById('inbox-detail').contains(document.activeElement)")
    page.screenshot(path=artifacts / "07-project-inbox-light.png")

    # B1: owner opens New project message twice and sends both with no pageerror.
    for idx in (1, 2):
        page.get_by_role("button", name="New project message").click()
        expect(page.locator("#inbox-write-status")).to_have_text("")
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
        assert not _HEX32.search(page.locator("#inbox-feedback").inner_text())
    assert not page_errors, f"B1 pageerror: {page_errors!r}"

    inbox(observer, project, "inbox")
    observer.get_by_role("button", name="Read message: Re: Waiting for reply", exact=True).click()
    expect(observer.locator("#inbox-detail")).to_have_text("Message bodies require controller access.")
    observer.get_by_role("button", name="New project message").click()
    expect(observer.get_by_role("button", name="Send message", exact=True)).to_be_disabled()
    expect(observer.locator("#inbox-write-help")).to_contain_text("Observers")
    observer.get_by_label("View", exact=True).select_option("fyi")
    observer.locator("#inbox-rows > li button").first.click()
    expect(observer.locator("#inbox-question")).to_have_text("Question details require controller access.")


def check_missing_detail_feature(context, base, tokens, project):
    legacy = context.new_page()

    def strip_detail(client):
        upstream = client.connect_to_server()
        hello_id = None

        def request(raw):
            nonlocal hello_id
            frame = json.loads(raw)
            if frame.get("method") == "hello":
                hello_id = frame["id"]
            upstream.send(raw)

        def response(raw):
            frame = json.loads(raw)
            if hello_id is not None and frame.get("id") == hello_id and "result" in frame:
                caps = frame["result"].get("capabilities", {})
                caps["features"] = [f for f in caps.get("features", []) if f != "state_attention_detail_v1"]
                caps["requests"] = [m for m in caps.get("requests", []) if m != "state_attention_detail"]
                client.send(json.dumps(frame))
                return
            client.send(raw)

        client.on_message(request)
        upstream.on_message(response)

    legacy.route_web_socket("**/web/socket", strip_detail)
    login(legacy, base, tokens)
    inbox(legacy, project, "fyi")
    legacy.locator("#inbox-rows > li button").first.click()
    expect(legacy.locator("#inbox-question")).to_have_text(
        "This server cannot show the question; open it in the zeta TUI."
    )
    legacy.close()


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
        # Minor 4 + nit: card meta shows time, raw id is in details, and skip link jumps from draft to Approve.
        request_id = cards.locator(".approval-id code").inner_text()
        expect(cards.locator(".meta time")).to_be_visible()
        assert request_id not in cards.locator(".meta").inner_text()
        expect(owner.locator("#approval-jump")).to_be_visible()
        draft.focus()
        owner.keyboard.press("Shift+Tab")
        expect(owner.locator("#approval-jump")).to_be_focused()
        owner.locator("#approval-jump").press("Enter")
        expect(cards.get_by_role("button", name="Approve once")).to_be_focused()
        owner.get_by_role("button", name="Reload transcript").click()
        expect(cards).to_have_count(1)
        expect(cards.locator(".approval-id code")).to_have_text(request_id)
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
        expect(peer.locator("#approval-cards .approval-id code")).to_have_text(request_id)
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
        long_id = cards.locator(".approval-id code").inner_text()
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
        m4_id = cards.locator(".approval-id code").inner_text()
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
        m6_id = cards.locator(".approval-id code").inner_text()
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
        check_missing_detail_feature(context, base, tokens, project)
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
