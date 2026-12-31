"""Smoke checks for N1 operator notifications (ZETA-637)."""

from __future__ import annotations

import json
from pathlib import Path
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


def _install_notification_mock(page) -> None:
    page.add_init_script("""(() => {
      window.__notifyState = {
        permission: "default",
        requestCount: 0,
        calls: [],
        instances: [],
        focusCalls: 0,
      };
      const origFocus = window.focus.bind(window);
      window.focus = () => {
        window.__notifyState.focusCalls += 1;
        try { origFocus(); } catch {}
      };
      class MockNotification {
        static get permission() { return window.__notifyState.permission; }
        static async requestPermission() {
          window.__notifyState.requestCount += 1;
          window.__notifyState.permission = "granted";
          return "granted";
        }
        constructor(title, options = {}) {
          this.title = title;
          this.options = options;
          this.onclick = null;
          this.closed = false;
          window.__notifyState.calls.push({title, options: {...options}});
          window.__notifyState.instances.push(this);
        }
        close() { this.closed = true; }
      }
      window.Notification = MockNotification;
    })();""")


def _set_visibility(page, hidden: bool) -> None:
    page.evaluate("""(isHidden) => {
      Object.defineProperty(document, "visibilityState", {
        value: isHidden ? "hidden" : "visible",
        configurable: true,
      });
      Object.defineProperty(document, "hidden", {
        value: isHidden,
        configurable: true,
      });
      document.dispatchEvent(new Event("visibilitychange"));
    }""", hidden)


def _intercept_sockets(page) -> dict:
    """Track negotiated features and capture the active session WebSocket client."""
    state: dict = {
        "requested_features": [],
        "accepted_features": [],
        "session_client": None,
        "hello_ids": {},
    }

    def route(client):
        upstream = client.connect_to_server()
        hello_ids: set = set()
        join_ids: set = set()

        def from_client(raw):
            frame = json.loads(raw)
            method = frame.get("method")
            if method == "hello":
                hello_ids.add(frame.get("id"))
                state["requested_features"].append(list(frame.get("params", {}).get("features", [])))
            elif method in {"session_history_and_subscribe", "session_interaction_join"}:
                join_ids.add(frame.get("id"))
            upstream.send(raw)

        def from_upstream(raw):
            frame = json.loads(raw)
            fid = frame.get("id")
            if fid in hello_ids:
                hello_ids.discard(fid)
                features = frame.get("result", {}).get("capabilities", {}).get("features", [])
                state["accepted_features"].append(list(features))
            elif fid in join_ids:
                join_ids.discard(fid)
                if "result" in frame:
                    state["session_client"] = client
            client.send(raw)

        client.on_message(from_client)
        upstream.on_message(from_upstream)

    page.route_web_socket("**/web/socket", route)
    return state


def check_notifications(browser, base: str, tokens: dict, artifacts: Path, *, live_sid: str) -> None:
    """N1 notifications: feature negotiation, hidden title count, Notification API, no seq gap, fallback."""
    from playwright.sync_api import expect

    page_errors: list[str] = []

    # 1. Main N1 flow: negotiation, permission only on click, hidden title count (3) -> focus clears,
    #    one Notification call per kind with fixed text + session title + tag=session_id,
    #    transient in-page rows, replay after notice with no gap error, and click-to-open session.
    with browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        _install_notification_mock(page)
        sock = _intercept_sockets(page)

        _connect(page, base, tokens["controller_token"])

        assert any("operator_notification_v1" in f for f in sock["requested_features"]), sock["requested_features"]
        assert any("operator_notification_v1" in f for f in sock["accepted_features"]), sock["accepted_features"]

        # Permission must NEVER be asked on load or connect.
        assert page.evaluate("window.__notifyState.requestCount") == 0
        enable_btn = page.locator("#enable-alerts")
        expect(enable_btn).to_be_visible()
        expect(enable_btn).to_be_enabled()
        expect(enable_btn).to_have_text("Enable alerts")
        expect(page.locator("#live-notices")).to_be_hidden()

        # Reclaim the reused resident session explicitly (ownership rule: fresh tab needs Join -> Reclaim).
        page.locator(f'.session-select[data-session="{live_sid}"]').click()
        acquire = page.locator("#acquire")
        expect(acquire).to_have_text("Join live work", timeout=15000)
        acquire.click()
        expect(acquire).to_have_text("Reclaim session", timeout=15000)
        acquire.click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#session-meta")).to_contain_text(live_sid, timeout=15000)
        session_title = page.locator("#session-title").inner_text().strip()
        assert session_title, "expected non-empty session title"
        assert sock["session_client"] is not None, "expected captured session WebSocket"

        # Enable alerts asks permission only on click.
        enable_btn.click()
        expect(enable_btn).to_have_text("Alerts enabled")
        expect(enable_btn).to_be_disabled()
        assert page.evaluate("window.__notifyState.requestCount") == 1

        # Hide tab and deliver three operator_notification frames (no seq, no stream_id).
        _set_visibility(page, True)
        for kind in ("completion", "error", "approval"):
            sock["session_client"].send(json.dumps({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "event": "operator_notification",
                    "session_id": live_sid,
                    "data": {"kind": kind},
                },
            }))

        expect(page).to_have_title("(3) Sessions · zeta", timeout=10000)

        # Verify Notification mock received one call per kind with fixed text, session title, and tag=session_id.
        calls = page.evaluate("window.__notifyState.calls")
        assert calls == [
            {"title": "Turn finished", "options": {"body": session_title, "tag": live_sid}},
            {"title": "Turn failed", "options": {"body": session_title, "tag": live_sid}},
            {"title": "Approval needed", "options": {"body": session_title, "tag": live_sid}},
        ], f"unexpected Notification calls: {calls!r}"

        # Verify transient in-page rows in the attention area (newest first) and not stored in localStorage.
        expect(page.locator("#live-notices")).to_be_visible()
        notice_rows = page.locator("#live-notices-rows > li")
        expect(notice_rows).to_have_count(3)
        expect(notice_rows.nth(0)).to_contain_text("Approval needed")
        expect(notice_rows.nth(0)).to_contain_text(session_title)
        expect(notice_rows.nth(1)).to_contain_text("Turn failed")
        expect(notice_rows.nth(2)).to_contain_text("Turn finished")
        assert page.evaluate("localStorage.length") == 0

        page.screenshot(path=artifacts / "12-n1-notices-light.png")

        # Focus clears the title count.
        _set_visibility(page, False)
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page).to_have_title("Sessions · zeta", timeout=10000)

        # Real replay after notices must show no gap error (and a real server turn produces completion cleanly).
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("FOLLOWUP live prompt check")
        draft.press("Control+Enter")
        expect(page.locator("#entries")).to_contain_text("Follow-up received: FOLLOWUP live prompt check", timeout=15000)
        expect(page.locator("#access")).to_have_text("Live · owner")
        status_text = page.locator("#session-status").inner_text()
        assert "Live stream ended" not in status_text and "gap" not in status_text.lower(), status_text

        # Direct replay.js check: operator_notification (no seq/stream_id) between seq 5 and seq 6 causes no gap.
        replay_ok = page.evaluate("""async () => {
          const {projection, replay} = await import("/web/replay.js");
          const session = {session_id: "0123456789abcdef0123456789abcdef", transcript: projection()};
          const invalidations = [];
          const updates = [];
          const feed = replay(session, (reason) => invalidations.push(reason ?? "gap"), (frame) => updates.push(frame.event));
          feed.install({
            replay: {stream_id: "s1", history_seq: 5},
            status: {state: "idle", pending_approvals: []},
            messages: [],
          });
          feed.receive({event: "operator_notification", session_id: session.session_id, data: {kind: "completion"}});
          feed.receive({event: "operator_notification", session_id: session.session_id, stream_id: "s1", data: {kind: "error"}});
          feed.receive({event: "user_message", session_id: session.session_id, stream_id: "s1", seq: 6, text: "after notice"});
          return {invalidations, updates, entries: [...session.transcript.entries.values()].map((e) => e.text)};
        }""")
        assert replay_ok["invalidations"] == [], f"unexpected replay invalidation: {replay_ok!r}"
        assert replay_ok["updates"] == ["user_message"], f"unexpected replay updates: {replay_ok!r}"
        assert replay_ok["entries"] == ["after notice"], f"unexpected replay entries: {replay_ok!r}"

        # Clicking an alert focuses the window and opens the session via the history/deep-link route.
        stored_btn = page.locator("#rows > li", has_text="Stored").filter(has_not_text="Outside scope").first.locator(".session-select")
        stored_sid = stored_btn.get_attribute("data-session")
        assert stored_sid and stored_sid != live_sid
        stored_btn.click()
        expect(page.locator("#session-meta")).to_contain_text(stored_sid, timeout=15000)

        before_focus = page.evaluate("window.__notifyState.focusCalls")
        page.evaluate("""() => {
          const inst = window.__notifyState.instances.at(-1);
          inst.onclick();
        }""")
        assert page.evaluate("window.__notifyState.focusCalls") == before_focus + 1
        expect(page.locator("#session-meta")).to_contain_text(live_sid, timeout=15000)
        assert _hash_params(page.url).get("session") == [live_sid], page.url

        # Dismiss one transient row and clear the rest.
        count_before = page.locator("#live-notices-rows > li").count()
        assert count_before >= 1
        page.locator("#live-notices-rows > li").first.get_by_role("button", name="Dismiss notice").click()
        expect(page.locator("#live-notices-rows > li")).to_have_count(count_before - 1)
        page.locator("#clear-notices").click()
        expect(page.locator("#live-notices")).to_be_hidden()

    # 2. Unavailable Notification (no secure context): explain why near button, keep title count,
    #    and verify fresh tab opens resident session as reader (ownership rule: never auto-takeover).
    with browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="dark") as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.add_init_script("""(() => {
          Object.defineProperty(window, "isSecureContext", {value: false, configurable: true});
        })();""")
        sock = _intercept_sockets(page)
        _connect(page, base, tokens["controller_token"])

        enable_btn = page.locator("#enable-alerts")
        expect(enable_btn).to_be_visible()
        expect(enable_btn).to_be_disabled()
        expect(page.locator("#alerts-status")).to_contain_text("secure context")
        expect(page.locator("#alerts-status")).to_contain_text("title count")

        # Select live_sid in fresh tab: opens as reader (never auto-takeover), still receives sideband notices.
        page.locator(f'.session-select[data-session="{live_sid}"]').click()
        expect(page.locator("#access")).to_have_text("Live · read-only", timeout=15000)
        expect(page.locator("#acquire")).to_have_text("Join live work", timeout=15000)
        assert sock["session_client"] is not None

        _set_visibility(page, True)
        sock["session_client"].send(json.dumps({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "event": "operator_notification",
                "session_id": live_sid,
                "data": {"kind": "completion"},
            },
        }))
        expect(page).to_have_title("(1) Sessions · zeta", timeout=10000)
        expect(page.locator("#live-notices-rows > li")).to_have_count(1)
        page.screenshot(path=artifacts / "13-n1-insecure-dark.png")

        _set_visibility(page, False)
        expect(page).to_have_title("Sessions · zeta", timeout=10000)

    assert not page_errors, f"N1 notify smoke page errors: {page_errors!r}"
    print("N1 notify smoke: negotiation, hidden title count, Notification API, no seq gap, click-open, and insecure fallback passed")
