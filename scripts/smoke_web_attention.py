"""Synthetic approvals and project queue scenarios for smoke_web_wheel.py."""

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from playwright.sync_api import expect

_HEX32 = re.compile(r"\b[0-9a-f]{32}\b")
_WHY = "Choose <b>cache</b> & route\nSecond line with <script>window.__pwn=1</script>"
_OPTIONS = ["<i>route A</i>", "route B & fallback"]
_RECOMMENDATION = "<b>route A</b> for latency"
_LONG_WHY = ("L" + "长问题文本" * 20 + "\n") * 260  # > 64 KiB UTF-8, < 32,000 chars


def _open_note(store, **fields):
    """Seed an open FYI note the way an older writer stored it; new notes are auto-acknowledged."""
    from zeta.attention_records import encode_record

    record = replace(store.request(kind="answer", **fields), status="open", resolved_at=None)
    (store.directory / f"{record.id}.json").write_bytes(encode_record(record))
    return record


def seed(home):
    from zeta.attention_records import AttentionStore, encode_record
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
            # A note written now is auto-acknowledged at creation; the FYI view still lists it, oldest last.
            store.request(session_id=owner, project_id=project.project_id, entry_id=None, entry_seq=None,
                          title="Auto noted FYI", why="Noted at creation", kind="answer")
            for idx in range(1, 22):
                _open_note(store, session_id=owner, project_id=project.project_id, entry_id=None,
                           entry_seq=None, title=f"Bulk FYI {idx:02d}", why=f"Bulk detail {idx:02d}")
            records = [
                store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                              entry_seq=None, title="Pick a route", why=_WHY,
                              options=_OPTIONS, default=_OPTIONS[1], recommendation=_RECOMMENDATION, kind="decision"),
                _open_note(store, session_id=owner, project_id=project.project_id, entry_id=None,
                           entry_seq=None, title="Read this FYI", why="Synthetic queue detail"),
                store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                              entry_seq=None, title="Waiting for reply", why="Synthetic queue detail", kind="decision"),
                store.request(session_id=owner, project_id=project.project_id, entry_id=None,
                              entry_seq=None, title="Long why decision", why="Short until rewritten",
                              options=["Option one " + "o" * 300, "Option two"],
                              recommendation="Recommend option two " + "r" * 200, kind="decision"),
            ]
            # New requests cap why; a longer why exists only in a record an older writer stored.
            records[-1] = replace(records[-1], why=_LONG_WHY)
            (store.directory / f"{records[-1].id}.json").write_bytes(encode_record(records[-1]))
        finally:
            session.store.close()
    _retired_message(manager, project.project_id, root)
    return project.project_id, root, owner, [item.id for item in records]


def _retired_message(manager, project_id, sender):
    """One message to a gone session, retired the way `zeta inbox maintain apply` does it."""
    from zeta.project_inbox import ProjectInbox
    from zeta.project_inbox_retirement import maintenance

    inbox = ProjectInbox(manager.project_registry, sessions_root=manager.sessions_dir)
    gone = "d" * 32
    message_id = inbox.send_user(from_project=project_id, from_session=sender, to_project=project_id,
                                 kind="question", title="Stranded question", body="b", to_session=gone)
    row, = [row for row in maintenance.preview(inbox, project_id)["rows"] if row["id"] == message_id]
    result, = maintenance.apply(inbox, project_id, action="retire-exact", items=[(message_id, row["token"])],
                                reason="Synthetic gone root", retired_session=gone)
    assert result["result"] == "applied", result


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
    # m2 + m3 + m4 + Nit 3: truncated note sits right after cut why, options/rec are capped, Escape closes.
    # m-1: opening an inbox reply form must keep the desktop sidebar width stable.
    before_sidebar = page.locator("#catalog").bounding_box()
    long_btn = page.get_by_role("button", name="Review actions: Long why decision")
    long_li = rows.locator("> li", has=long_btn)
    long_btn.click()
    expect(long_li.locator("#inbox-compose")).to_be_visible()
    after_sidebar = page.locator("#catalog").bounding_box()
    assert before_sidebar and after_sidebar and abs(after_sidebar["width"] - before_sidebar["width"]) <= 1.0, (
        f"m-1: sidebar widened on inbox reply form open: {before_sidebar['width']:.1f} -> {after_sidebar['width']:.1f}"
    )
    long_question = long_li.locator("#inbox-question")
    expect(long_question.locator(".question-why")).to_have_text(_LONG_WHY)
    expect(long_question.locator(".question-truncated")).to_have_count(0)
    expect(long_question.locator(".question-default")).to_have_count(0)
    assert "Serve" not in long_question.inner_text(), long_question.inner_text()
    for selector in (".question-options", ".question-recommendation", ".question-why"):
        style = long_question.locator(selector).evaluate(
            "el => ({overflowY: getComputedStyle(el).overflowY, maxHeight: getComputedStyle(el).maxHeight})"
        )
        assert style["overflowY"] == "auto" and style["maxHeight"] != "none", (selector, style)
    page.keyboard.press("Escape")
    expect(page.locator("#inbox-compose")).to_be_hidden()
    expect(long_btn).to_be_focused()

    pick_btn = page.get_by_role("button", name="Review actions: Pick a route")
    pick_li = rows.locator("> li", has=pick_btn)
    pick_btn.click()
    expect(pick_li.locator("#inbox-compose")).to_be_visible()
    # M3 + W-card + m4: decision card shows title once (in row), options (default marked), recommendation, why literally.
    expect(page.locator("#inbox-compose-title")).to_be_hidden()
    expect(page.locator("#inbox-compose-title")).to_have_text("Pick a route")
    question = page.locator("#inbox-question")
    expect(question).to_be_visible()
    order = question.evaluate(
        """el => [...el.querySelectorAll('.question-options, .question-recommendation, .question-why')].map(n => n.className)"""
    )
    assert order == ["question-options", "question-recommendation", "question-why"], f"card order wrong: {order!r}"
    option_items = question.locator(".question-options li")
    expect(option_items).to_have_count(2)
    expect(option_items.nth(0)).to_have_text(_OPTIONS[0])
    expect(option_items.nth(0).locator(".question-default")).to_have_count(0)
    expect(option_items.nth(1)).to_have_attribute("data-default", "true")
    expect(option_items.nth(1)).to_have_text(f"{_OPTIONS[1]} Default")
    expect(option_items.nth(1).locator(".question-default")).to_have_text("Default")
    expect(question.locator(".question-recommendation")).to_have_text(_RECOMMENDATION)
    expect(question.locator(".question-why")).to_have_text(_WHY)
    expect(question.locator("b, i, script")).to_have_count(0)
    assert page.evaluate("window.__pwn === undefined")
    expect(page.locator("#inbox-write-status")).to_have_text("")
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_hidden()
    # Minor 8: Message kind and title are hidden for Reply and close.
    expect(page.locator("#inbox-kind")).to_be_hidden()
    expect(page.locator("#inbox-title")).to_be_hidden()
    expect(page.locator("#inbox-write-sender")).to_have_text("Sending as Approval owner")
    assert not _HEX32.search(page.locator("#inbox-write-sender").inner_text())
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
    expect(page.locator("#inbox-compose-title")).to_be_hidden()
    expect(page.locator("#inbox-compose-title")).to_have_text("Read this FYI")
    expect(page.locator("#inbox-question .entry-label").first).to_have_text("Details")
    expect(page.locator("#inbox-write-status")).to_have_text("")
    expect(page.locator("#inbox-correlation")).to_contain_text("closes this FYI when delivered")
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_visible()
    # B1: New project message right after an FYI Review form must not keep Dismiss or FYI help.
    page.get_by_role("button", name="New project message").click()
    expect(page.locator("#inbox-question")).to_be_hidden()
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_hidden()
    expect(page.locator("#inbox-write-help")).not_to_contain_text("FYI")
    expect(page.locator("#inbox-write-sender")).to_have_text("Sending as Approval owner")
    assert not _HEX32.search(page.locator("#inbox-write-sender").inner_text())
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
    # m5 + m4: Done items get a read view with kind, status, and body (no duplicate title, no reply text).
    done_view_btn = page.get_by_role("button", name="View: Pick a route")
    done_view_btn.click()
    done_detail = page.locator("#inbox-detail")
    expect(done_detail).to_be_visible()
    expect(done_detail.locator(".question-why")).to_have_text(_WHY)
    expect(done_detail.locator("h4")).to_have_count(0)
    expect(done_detail.locator(".meta")).to_contain_text("Decision")
    expect(done_detail.locator(".question-reply")).to_have_count(0)
    done_why_style = done_detail.locator(".question-why").evaluate(
        "el => ({overflowY: getComputedStyle(el).overflowY, maxHeight: getComputedStyle(el).maxHeight})"
    )
    assert done_why_style["maxHeight"] == "none" and done_why_style["overflowY"] == "visible", (
        f"m4: Done read view should flow without an inner scroller: {done_why_style!r}"
    )
    done_detail.get_by_role("button", name="Close", exact=True).click()
    expect(done_detail).to_be_hidden()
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
    expect(page2_item.locator("#inbox-compose")).to_be_visible()
    page.get_by_role("button", name="Dismiss", exact=True).click()
    expect(page.locator("#inbox-feedback")).to_have_text(f"Dismissed {page2_title}")
    assert not _HEX32.search(page.locator("#inbox-feedback").inner_text())
    # m-2: confirmation stays inside the visible viewport after acting on a lower row.
    fb_vis = page.evaluate("""() => {
      const fb = document.getElementById('inbox-feedback');
      const cat = document.getElementById('catalog');
      if (!fb || !cat) return null;
      const r = fb.getBoundingClientRect();
      const c = cat.getBoundingClientRect();
      const top = Math.max(0, c.top);
      const bottom = Math.min(window.innerHeight, c.bottom);
      return {top: Math.round(r.top), bottom: Math.round(r.bottom), clipTop: Math.round(top), clipBottom: Math.round(bottom),
              inView: r.height > 0 && r.top >= top - 1 && r.bottom <= bottom + 1};
    }""")
    assert fb_vis and fb_vis["inView"], f"m-2: #inbox-feedback out of viewport after dismiss: {fb_vis!r}"
    expect(rows.locator("> li")).to_have_count(21)
    expect(page.locator("#inbox-status")).to_have_text("21 shown")
    expect(rows.locator("> li").nth(20).locator("button")).to_be_focused()
    # The FYI view lists the auto-acknowledged note like the TUI FYI panel: labeled noted, read only.
    noted = rows.locator("> li", has_text="Auto noted FYI")
    expect(noted.locator(".meta").first).to_contain_text("FYI · noted")
    expect(noted.get_by_role("button", name="Review actions: Auto noted FYI")).to_have_count(0)
    noted.get_by_role("button", name="View: Auto noted FYI").click()
    expect(noted.locator("#inbox-detail")).to_be_visible()
    expect(noted.locator("#inbox-detail .meta")).to_contain_text("noted")
    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_have_count(0)
    noted.get_by_role("button", name="Close", exact=True).click()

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
    retired = rows.locator("> li", has_text="Stranded question")
    expect(retired.get_by_text("retired: Synthetic gone root", exact=True)).to_be_visible()
    page.screenshot(path=artifacts / "07-project-inbox-light.png")

    # B1: owner opens New project message twice and sends both with no pageerror.
    for idx in (1, 2):
        page.get_by_role("button", name="New project message").click()
        expect(page.locator("#inbox-write-status")).to_have_text("")
        expect(page.locator("#inbox-write-sender")).to_have_text("Sending as Approval owner")
        assert not _HEX32.search(page.locator("#inbox-write-sender").inner_text())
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
    # an observer sees that a message was retired, never the operator's free-text reason
    observer_retired = observer.locator("#inbox-rows > li", has_text="Stranded question")
    expect(observer_retired.get_by_text("retired", exact=True)).to_be_visible()
    expect(observer_retired).not_to_contain_text("Synthetic gone root")
    observer.get_by_role("button", name="Read message: Re: Waiting for reply", exact=True).click()
    expect(observer.locator("#inbox-detail")).to_have_text("Message bodies require controller access.")
    observer.get_by_role("button", name="New project message").click()
    expect(observer.get_by_role("button", name="Send message", exact=True)).to_be_disabled()
    expect(observer.locator("#inbox-body")).to_be_disabled()
    expect(observer.locator("#inbox-body")).not_to_be_focused()
    expect(observer.locator("#inbox-write-help")).to_contain_text("Observers")
    observer.get_by_label("View", exact=True).select_option("fyi")
    obs_btn = observer.locator("#inbox-rows > li button").first
    expect(obs_btn).to_have_text("View")
    obs_btn.click()
    expect(observer.locator("#inbox-question")).to_have_text("Question details require controller access.")
    expect(observer.locator("#inbox-body")).to_be_disabled()
    expect(observer.locator("#inbox-body")).not_to_be_focused()


def check_missing_card_feature(context, base, tokens, project):
    legacy = context.new_page()

    def strip_card(client):
        upstream = client.connect_to_server()

        def request(raw):
            frame = json.loads(raw)
            if frame.get("method") == "hello":
                params = frame.get("params", {})
                params["features"] = [f for f in params.get("features", []) if f != "attention_card_v1"]
                upstream.send(json.dumps(frame))
                return
            upstream.send(raw)

        client.on_message(request)
        upstream.on_message(client.send)

    legacy.route_web_socket("**/web/socket", strip_card)
    login(legacy, base, tokens)
    inbox(legacy, project, "fyi")
    legacy.locator("#inbox-rows > li button").first.click()
    expect(legacy.locator("#inbox-question")).to_have_text(
        "This server cannot show the question; open it in the zeta TUI."
    )
    legacy.close()


def check_card_switch_no_detail_rpc(context, base, tokens, project):
    card_page = context.new_page()
    methods = []

    def track(client):
        upstream = client.connect_to_server()

        def request(raw):
            frame = json.loads(raw)
            if "method" in frame:
                methods.append(frame["method"])
            upstream.send(raw)

        client.on_message(request)
        upstream.on_message(client.send)

    card_page.route_web_socket("**/web/socket", track)
    login(card_page, base, tokens)
    inbox(card_page, project, "action")
    expect(card_page.get_by_role("button", name="Review actions: Pick a route")).to_be_visible()
    before_clicks = len(methods)
    card_page.get_by_role("button", name="Review actions: Pick a route").click()
    expect(card_page.locator("#inbox-question .question-why")).to_have_text(_WHY)
    expect(card_page.locator("#inbox-question .question-options li[data-default='true'] .question-default")).to_have_text("Default")
    card_page.get_by_role("button", name="Review actions: Waiting for reply").click()
    expect(card_page.locator("#inbox-question .question-why")).to_have_text("Synthetic queue detail")
    assert "state_attention_detail" not in methods, f"unexpected detail RPC: {methods!r}"
    assert methods[before_clicks:] == [], f"opening card rows must not send extra RPCs: {methods[before_clicks:]!r}"
    card_page.close()


def check_unknown_session_fallback(context, base, tokens, project):
    unknown_sid = "abcdef0123456789abcdef0123456789"
    page = context.new_page()

    def rewrite_session(client):
        upstream = client.connect_to_server()
        att_ids = set()

        def request(raw):
            frame = json.loads(raw)
            if frame.get("method") == "state_attention":
                att_ids.add(frame["id"])
            upstream.send(raw)

        def response(raw):
            frame = json.loads(raw)
            if frame.get("id") in att_ids and "result" in frame:
                att_ids.discard(frame["id"])
                items = frame["result"].get("items") or []
                if items:
                    items[0]["session_id"] = unknown_sid
                client.send(json.dumps(frame))
                return
            client.send(raw)

        client.on_message(request)
        upstream.on_message(response)

    page.route_web_socket("**/web/socket", rewrite_session)
    login(page, base, tokens)
    rows = inbox(page, project, "action")
    first_meta = rows.locator("> li .meta").first
    expect(first_meta).to_be_visible()
    meta_text = first_meta.inner_text()
    assert unknown_sid not in meta_text and not _HEX32.search(meta_text), f"raw id leaked in row meta: {meta_text!r}"
    page.close()


def _wait_discovery(path: Path, server: subprocess.Popen) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"bg serve exited before discovery (status {server.returncode})")
        if path.is_file():
            return json.loads(path.read_text())
        time.sleep(0.05)
    raise TimeoutError("bg serve did not publish discovery")


@contextmanager
def _bg_model():
    child_started = Event()
    release_child = Event()

    class BgModel(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            body = b'{"models":[{"name":"fixture:1"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/api/show":
                body = b'{"model_info": {"llama.context_length": 200000}, "capabilities": ["completion", "tools"]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path != "/api/chat":
                self.send_error(404)
                return
            req = json.loads(raw)
            msgs = req.get("messages", [])
            tools = [t["function"]["name"] for t in req.get("tools", [])]
            last = msgs[-1] if msgs else {}
            users = [
                m for m in msgs
                if m.get("role") == "user" and not (m.get("content") or "").startswith("[harness-injected")
            ]
            utext = (users[-1].get("content") or "") if users else ""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            try:
                last_user_idx = max((i for i, m in enumerate(msgs) if m in users), default=-1)
                is_injected = (
                    last.get("role") == "user"
                    and (last.get("content") or "").startswith("[harness-injected")
                    and any(m.get("role") == "assistant" for m in msgs[last_user_idx + 1:])
                )
                if "BGCHILD" in utext and not is_injected:
                    child_started.set()
                    self.wfile.write(b'{"message":{"content":"Working"},"done":false}\n')
                    self.wfile.flush()
                    release_child.wait(30)
                    self.wfile.write(b'{"message":{"content":" done."},"done":true,"done_reason":"stop"}\n')
                    return
                if "TOOLCALL BGAGENT" in utext and last.get("role") != "tool" and not is_injected and "agent" in tools:
                    call = {
                        "function": {
                            "name": "agent",
                            "arguments": {"prompt": "BGCHILD", "description": "bg child", "background": True},
                        }
                    }
                    payload = {"message": {"content": "", "tool_calls": [call]}, "done": True, "done_reason": "stop"}
                    self.wfile.write((json.dumps(payload) + "\n").encode())
                    return
                self.wfile.write(b'{"message":{"content":"Background started."},"done":true,"done_reason":"stop"}\n')
            except (BrokenPipeError, ConnectionResetError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), BgModel) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", child_started, release_child
        finally:
            release_child.set()
            server.shutdown()
            thread.join(timeout=5)


def _seed_bg(home: Path):
    from zeta.attention_records import AttentionStore
    from zeta.core.session import SessionManager
    from zeta.storage_format import WRITER_EPOCH

    manager = SessionManager(home / "zeta", user_home=home)
    project = manager.project_registry.create_project("Background fixture", "BG work queue", str(home.resolve()))
    for name in ("Background owner", "Background fallback"):
        session = manager.create(
            provider="ollama", model="fixture:1", cwd=home, auto_project=False,
            project_id=project.project_id, name=name,
        )
        try:
            if name != "Background owner":
                continue
            owner_id = session.store.session_id
            store = AttentionStore(session.store.session_dir, writer_epoch=WRITER_EPOCH)
            store.request(
                session_id=owner_id, project_id=project.project_id, entry_id=None, entry_seq=None,
                title="Background decision", why="Wait for child before replying.", kind="decision",
            )
            _open_note(
                store, session_id=owner_id, project_id=project.project_id, entry_id=None, entry_seq=None,
                title="Background FYI", why="FYI while child runs.",
            )
        finally:
            session.store.close()
    return project.project_id


def check_background_work(browser):
    with TemporaryDirectory(prefix="zeta-web-bg-") as raw_home, _bg_model() as (endpoint, child_started, release_child):
        home = Path(raw_home)
        (home / "zeta").mkdir(mode=0o700, parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=1) as executor:
            project = executor.submit(_seed_bg, home).result(timeout=15)
        server_path = Path(sys.executable).with_name("zeta")
        env = {
            "HOME": str(home), "ZETA_HOME": str(home / "zeta"),
            "PATH": f"{server_path.parent}:/usr/bin:/bin",
            "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(home / "cache"),
            "OLLAMA_HOST": endpoint,
        }
        with (home / "serve.log").open("w") as log, subprocess.Popen(
            [str(server_path), "serve", "--web", "--provider", "ollama", "--model", "fixture:1",
             "--no-auto-memory", "--cwd", str(home)],
            cwd=home, env=env, stdout=log, stderr=log,
        ) as server:
            try:
                tokens = _wait_discovery(home / "zeta/run/serve.ws.json", server)
                base = f"http://127.0.0.1:{tokens['port']}/"
                with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
                    page = ctx.new_page()
                    login(page, base, tokens)
                    page.get_by_role("button", name="Background owner", exact=True).click()
                    expect(page.locator("#access")).to_have_text("Stored · read-only")
                    page.get_by_role("button", name="Resume session").click(timeout=5000)
                    expect(page.locator("#access")).to_have_text("Live · owner")
                    draft = page.get_by_role("textbox", name="Message", exact=True)
                    draft.fill("TOOLCALL BGAGENT start child")
                    expect(page.locator("#send")).to_be_enabled()
                    draft.press("Control+Enter")
                    assert child_started.wait(15), "background child did not start"
                    expect(page.locator("#session-status")).to_have_text(
                        "Ready · 1 background task running", timeout=10000
                    )
                    inbox(page, project, "action")
                    page.get_by_role("button", name="Review actions: Background decision").click()
                    expect(page.get_by_role("button", name="Reply and close")).to_be_disabled()
                    expect(page.locator("#inbox-write-help")).to_have_text(
                        "Background work is running; you can reply when it ends, or use Send correlated message."
                    )
                    page.get_by_label("View", exact=True).select_option("fyi")
                    page.get_by_role("button", name="Review actions: Background FYI").click()
                    expect(page.get_by_role("button", name="Reply and close")).to_be_disabled()
                    expect(page.get_by_role("button", name="Dismiss", exact=True)).to_be_disabled()
                    expect(page.locator("#inbox-write-help")).to_have_text(
                        "Background work is running; you can reply when it ends, or use Send correlated message."
                    )
                    page.get_by_label("View", exact=True).select_option("action")
                    page.get_by_role("button", name="Review actions: Background decision").click()
                    expect(page.get_by_role("button", name="Reply and close")).to_be_disabled()
                    release_child.set()
                    expect(page.locator("#session-status")).to_have_text("Ready", timeout=20000)
                    expect(page.get_by_role("button", name="Reply and close")).to_be_enabled(timeout=20000)
                    expect(page.locator("#inbox-write-help")).to_have_text("", timeout=10000)
                    expect(page.locator("#inbox-write-status")).to_have_text("")
                    page.get_by_label("Message body").fill("bg child finished")
                    page.get_by_role("button", name="Reply and close").click()
                    expect(page.locator("#inbox-feedback")).to_have_text("Replied to Background decision")
                    page.close()

                    # Part C: closing inbox while backgroundWork > 0 fails open, and background work ending
                    # without a parent wake turn re-enables the gate through the poll.
                    poll_page = ctx.new_page()
                    poll_state = {"fake_running": True, "agent_polls": 0, "wake_events": []}

                    def route_bg_poll(client):
                        upstream = client.connect_to_server()
                        agent_ids = set()

                        def req(raw):
                            frame = json.loads(raw)
                            if frame.get("method") == "state_agents":
                                agent_ids.add(frame["id"])
                            upstream.send(raw)

                        def resp(raw):
                            frame = json.loads(raw)
                            if frame.get("method") == "event":
                                ev = frame.get("params", {}).get("event")
                                if ev in {"agent_start", "turn_start", "served_turn_end"}:
                                    poll_state["wake_events"].append(ev)
                            if frame.get("id") in agent_ids and "result" in frame:
                                agent_ids.discard(frame["id"])
                                poll_state["agent_polls"] += 1
                                if poll_state["fake_running"]:
                                    frame["result"]["items"] = [{"run_id": "synthetic-bg-1", "status": "running"}]
                                client.send(json.dumps(frame))
                                return
                            client.send(raw)

                        client.on_message(req)
                        upstream.on_message(resp)

                    poll_page.route_web_socket("**/web/socket", route_bg_poll)
                    login(poll_page, base, tokens)
                    poll_page.get_by_role("button", name="Background owner", exact=True).click()
                    # A new tab never owned the session: it reads, and taking it back is an explicit choice.
                    expect(poll_page.locator("#acquire")).to_have_text("Join live work", timeout=15000)
                    poll_page.locator("#acquire").click()
                    expect(poll_page.locator("#acquire")).to_have_text("Reclaim session", timeout=15000)
                    poll_page.locator("#acquire").click()
                    expect(poll_page.locator("#access")).to_have_text("Live · owner", timeout=15000)
                    expect(poll_page.locator("#session-status")).to_have_text(
                        "Ready · 1 background task running", timeout=10000
                    )
                    inbox(poll_page, project, "fyi")
                    poll_page.get_by_role("button", name="Review actions: Background FYI").click()
                    expect(poll_page.get_by_role("button", name="Reply and close")).to_be_disabled()
                    # Closing the inbox while backgroundWork > 0 fails open and drops the status count.
                    poll_page.locator("#project-inbox summary").click()
                    expect(poll_page.locator("#session-status")).to_have_text("Ready", timeout=5000)
                    # Reopening re-queries live state, disables the gate, then poll re-enables with no wake turn.
                    poll_page.locator("#project-inbox summary").click()
                    expect(poll_page.locator("#session-status")).to_have_text(
                        "Ready · 1 background task running", timeout=10000
                    )
                    expect(poll_page.get_by_role("button", name="Reply and close")).to_be_disabled()
                    polls_before = poll_state["agent_polls"]
                    poll_state["wake_events"].clear()
                    poll_state["fake_running"] = False
                    expect(poll_page.locator("#session-status")).to_have_text("Ready", timeout=20000)
                    expect(poll_page.get_by_role("button", name="Reply and close")).to_be_enabled(timeout=20000)
                    expect(poll_page.locator("#inbox-write-help")).to_have_text("", timeout=10000)
                    assert poll_state["agent_polls"] > polls_before, "C: expected background poll to run"
                    assert not poll_state["wake_events"], f"C: unexpected parent wake turn: {poll_state['wake_events']!r}"
                    poll_page.close()

                    # Fallback when state_agents/state_background_tasks are unavailable:
                    # keep existing behavior + -32004 refusal text, and keep focus on the clicked button (m5).
                    child_started.clear()
                    release_child.clear()
                    fallback = ctx.new_page()

                    def strip_bg_reads(client):
                        upstream = client.connect_to_server()
                        hello_id = None

                        def req(raw):
                            nonlocal hello_id
                            frame = json.loads(raw)
                            if frame.get("method") == "hello":
                                hello_id = frame["id"]
                            upstream.send(raw)

                        def resp(raw):
                            frame = json.loads(raw)
                            if hello_id is not None and frame.get("id") == hello_id and "result" in frame:
                                caps = frame["result"].get("capabilities", {})
                                caps["requests"] = [
                                    m for m in caps.get("requests", [])
                                    if m not in {"state_agents", "state_background_tasks"}
                                ]
                                client.send(json.dumps(frame))
                                return
                            client.send(raw)

                        client.on_message(req)
                        upstream.on_message(resp)

                    fallback.route_web_socket("**/web/socket", strip_bg_reads)
                    login(fallback, base, tokens)
                    fallback.get_by_role("button", name="Background fallback", exact=True).click()
                    fallback.get_by_role("button", name="Resume session").click(timeout=5000)
                    expect(fallback.locator("#access")).to_have_text("Live · owner")
                    fb_draft = fallback.get_by_role("textbox", name="Message", exact=True)
                    fb_draft.fill("TOOLCALL BGAGENT start child")
                    expect(fallback.locator("#send")).to_be_enabled()
                    fb_draft.press("Control+Enter")
                    assert child_started.wait(15), "fallback background child did not start"
                    expect(fallback.locator("#session-status")).to_have_text("Ready", timeout=10000)
                    inbox(fallback, project, "fyi")
                    fallback.get_by_role("button", name="Review actions: Background FYI").click()
                    reply_btn = fallback.get_by_role("button", name="Reply and close")
                    expect(reply_btn).to_be_enabled()
                    fallback.get_by_label("Message body").fill("refused while bg runs")
                    reply_btn.click()
                    expect(fallback.locator("#inbox-write-status")).to_contain_text("running background work")
                    expect(reply_btn).to_be_focused()
                    release_child.set()
                    fallback.close()
                log_text = (home / "serve.log").read_text()
                if any(tokens[key] in log_text for key in ("controller_token", "observer_token")):
                    raise AssertionError("bg serve printed a credential")
            finally:
                release_child.set()
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)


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
        # M2: no fabricated approval time on the card; raw id stays in details, skip link jumps from draft to Approve.
        request_id = cards.locator(".approval-id code").inner_text()
        expect(cards.locator(".meta time")).to_have_count(0)
        expect(cards.locator(".meta")).to_have_count(0)
        assert request_id not in cards.locator("strong").inner_text()
        expect(owner.locator("#approval-jump")).to_be_hidden()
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
        observer_attention_rows = []

        def track_observer(client):
            upstream = client.connect_to_server()
            att_ids = set()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == "state_attention":
                    att_ids.add(frame["id"])
                upstream.send(raw)

            def resp(raw):
                frame = json.loads(raw)
                if frame.get("id") in att_ids and "result" in frame:
                    att_ids.discard(frame["id"])
                    observer_attention_rows.extend(frame["result"].get("items") or [])
                client.send(raw)

            client.on_message(req)
            upstream.on_message(resp)

        observer.route_web_socket("**/web/socket", track_observer)
        login(observer, base, tokens, observer=True)
        check_card_switch_no_detail_rpc(context, base, tokens, project)
        check_unknown_session_fallback(context, base, tokens, project)
        check_queue(owner, observer, project, root, owner_id, ids, writes, home, artifacts, page_errors)
        assert observer_attention_rows, "expected observer to load at least one state_attention row"
        for obs_row in observer_attention_rows:
            assert not ({"options", "default", "recommendation", "why"} & set(obs_row)), (
                f"observer received card fields: {obs_row!r}"
            )
        check_missing_card_feature(context, base, tokens, project)
        # A detached control retained across selection must not send to the old
        # root or to a newly opened one, regardless of its disabled DOM state.
        draft.fill("Fixture approval")
        expect(owner.locator("#send")).to_be_enabled()
        draft.press("Control+Enter")
        expect(cards).to_have_count(1)
        # m-4: read-only observer sees observer-specific approval text and no "tap Approvals to review" CTA.
        observer.set_viewport_size({"width": 390, "height": 844})
        observer.get_by_role("button", name="Approval owner", exact=True).click()
        expect(observer.locator("#session-status")).to_contain_text("1 approval waiting", timeout=15000)
        expect(observer.locator("#session-status")).not_to_contain_text("tap Approvals to review")
        observer.locator("#open-approvals").click()
        expect(observer.locator("#approval-help")).to_have_text("Read-only observer. A controller must decide.")
        expect(observer.locator("#approval-help")).not_to_contain_text("Join live work")
        observer.locator("#close-approvals").click()
        observer.set_viewport_size({"width": 1280, "height": 900})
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
    check_background_work(browser)
    print("attention smoke: literal approval and inbox text, reload, decision race, root switch, action/FYI/done, background work and correlated write passed")
