"""CI only: drive the installed zeta wheel in Chromium with a synthetic home."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread


def discovery(path: Path, server: subprocess.Popen) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"serve exited before discovery (status {server.returncode})")
        if path.is_file():
            return json.loads(path.read_text())
        time.sleep(0.05)
    raise TimeoutError("serve did not publish discovery")


@contextmanager
def offline_model():
    release = Event()

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/api/show":
                body = b'{"model_info": {}, "capabilities": ["completion", "tools"]}'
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
                latest = next((row for row in reversed(msgs) if row.get("role") == "tool" or
                               "Fixture approval" in (row.get("content") or "")), {})
                if latest.get("role") == "user":
                    content = latest.get("content") or ""
                    if "long" in content:
                        cmd = "printf '%s' '" + ("x" * 3000) + '\n\tsecond "quoted" line\''
                        call = {"function": {"name": "bash", "arguments": {"command": cmd, "timeout": 15}}}
                    else:
                        call = {"function": {"name": "bash", "arguments": {"command": "printf '%s' '<b>literal approval</b>'"}}}
                    self.wfile.write(json.dumps({"message": {"tool_calls": [call]}, "done": True, "done_reason": "tool_calls"}).encode() + b"\n")
                    return
                if "TOOLCALL" in utext and last.get("role") != "tool":
                    name = "bash" if "bash" in tools else tools[0]
                    args = {"command": "echo line1 && sleep 30"} if name == "bash" else {}
                    self.wfile.write(b'{"message":{"content":"Running a tool. "},"done":false}\n')
                    self.wfile.flush()
                    payload = {
                        "message": {"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
                        "done": True, "done_reason": "stop",
                    }
                    self.wfile.write((json.dumps(payload) + "\n").encode())
                    return
                self.wfile.write(b'{"message":{"content":"Fixture reply: "},"done":false}\n')
                self.wfile.flush()
                release.wait(15)
                self.wfile.write(b'{"message":{"content":"complete"},"done":true,"done_reason":"stop"}\n')
            except (BrokenPipeError, ConnectionResetError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", release
        finally:
            release.set()
            server.shutdown()
            thread.join(timeout=5)


def check_replay(browser, base, tokens, release, artifacts):
    from playwright.sync_api import expect

    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as context:
        page = context.new_page()
        sends = []
        hellos = []
        held = False

        def route(client):
            nonlocal held
            upstream = client.connect_to_server()
            send_id = None
            root = None

            def request(raw):
                nonlocal send_id, root
                frame = json.loads(raw)
                if frame["method"] == "hello":
                    hellos.append(frame["params"].get("session_id"))
                if frame["method"] == "send":
                    sends.append(frame["params"]["delivery_id"])
                    root = frame["params"]["session_id"]
                    send_id = frame["id"]
                upstream.send(raw)

            def response(raw):
                nonlocal held
                frame = json.loads(raw)
                if root and not held and frame.get("method") == "event" and (
                    frame["params"]["event"] == "user_message"
                ):
                    return  # the tab must use a receipt, not the echo
                if root and not held and frame.get("id") == send_id:
                    assert frame.get("result", {}).get("session_id") == root
                    held = True
                    upstream.close()
                    client.close()
                    return
                client.send(raw)

            client.on_message(request)
            upstream.on_message(response)

        page.route_web_socket("**/web/socket", route)
        page.goto(base)
        token = page.get_by_label("Serve token")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root = page.locator("#session-meta").inner_text().split(" · ")[0]
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Synthetic replay")
        draft.press("Enter")
        draft.press("End")
        draft.press_sequentially("exactly once")
        draft.press("Control+Enter")
        expect(page.locator("#delivery-status")).to_have_text("Message accepted.", timeout=15000)
        expect(draft).to_have_value("")
        expect(page.get_by_text("Synthetic replay\nexactly once", exact=True)).to_have_count(1)
        assert held and len(sends) == 1 and hellos[-1] == root
        expect(page.get_by_text("Fixture reply:", exact=True)).to_be_visible()
        release.set()
        expect(page.get_by_text("Fixture reply: complete", exact=True)).to_have_count(1)
        expect(page.locator("#session-status")).to_have_text("Ready")
        expect(page.locator("#list-status")).to_contain_text("Showing", timeout=15000)
        header_text = page.locator("#session-head").inner_text()
        assert "[object" not in header_text, f"N1: session header must not contain '[object': {header_text!r}"
        expect(page.locator("#session-meta")).to_contain_text("ollama / fixture:1", timeout=15000)
        assert page.locator("#entries .entry-text").all_text_contents() == ["Synthetic replay\nexactly once", "Fixture reply: complete"]
        release.clear()
        draft.fill("Second turn")
        page.get_by_role("button", name="Send").click()
        expect(page.get_by_text("Second turn", exact=True)).to_have_count(1)
        expect(draft).to_be_focused(timeout=15000)
        expect(page.get_by_text("Fixture reply:", exact=True)).to_be_visible()
        draft.fill("Steer me")
        page.get_by_role("button", name="Steer").click()
        expect(page.get_by_text("Steer me", exact=True)).to_have_count(1)
        expect(draft).to_be_focused(timeout=15000)
        release.set()
        expect(page.get_by_text("Fixture reply: complete", exact=True)).to_have_count(3, timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        expect(page.locator("#delivery-status")).to_have_text("", timeout=15000)
        # B1: live transcript order after steer must match durable history order.
        assert page.locator("#entries .entry-text").all_text_contents() == [
            "Synthetic replay\nexactly once",
            "Fixture reply: complete",
            "Second turn",
            "Fixture reply: complete",
            "Steer me",
            "Fixture reply: complete",
        ], "B1: live transcript order after steer must match durable history"
        draft_after_steer = draft.input_value()
        draft.fill("Local draft")
        expect(page.locator("#send")).to_be_enabled()
        expect(page.locator("#delivery-status")).not_to_contain_text("queued", ignore_case=True)
        assert draft_after_steer == ""
        check_participant_steer(browser, page, base, tokens, root, release)
        page.screenshot(path=artifacts / "04-live-light.png")
        page.set_viewport_size({"width": 390, "height": 820})
        page.emulate_media(color_scheme="dark")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.screenshot(path=artifacts / "05-live-narrow-dark.png")


def check_participant_steer(browser, owner_page, base, tokens, root, release):
    from playwright.sync_api import expect

    release.clear()
    owner_draft = owner_page.get_by_role("textbox", name="Message")
    owner_draft.fill("Participant base turn")
    owner_page.get_by_role("button", name="Send").click()
    expect(owner_page.get_by_text("Participant base turn", exact=True)).to_have_count(1)
    expect(owner_page.get_by_text("Fixture reply:", exact=True)).to_be_visible()

    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as context:
        peer = context.new_page()
        dropped_steer = False

        def peer_route(client):
            nonlocal dropped_steer
            upstream = client.connect_to_server()
            steer_id = None

            def request(raw):
                nonlocal steer_id
                frame = json.loads(raw)
                if frame["method"] == "steer" and not dropped_steer:
                    steer_id = frame["id"]
                upstream.send(raw)

            def response(raw):
                nonlocal dropped_steer
                frame = json.loads(raw)
                if steer_id is not None and not dropped_steer and frame.get("method") == "event" and (
                    frame["params"]["event"] == "user_message"
                ):
                    return  # participant misses the live steer echo
                if steer_id is not None and not dropped_steer and frame.get("id") == steer_id:
                    dropped_steer = True
                    upstream.close()
                    client.close()
                    return
                client.send(raw)

            client.on_message(request)
            upstream.on_message(response)

        peer.route_web_socket("**/web/socket", peer_route)
        peer.goto(base)
        token = peer.get_by_label("Serve token")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        peer.locator(f'.session-select[data-session="{root}"]').click()
        peer.get_by_role("button", name="Join live work").click()
        expect(peer.locator("#access")).to_have_text("Live · participant", timeout=15000)
        expect(peer.locator("#session-status")).to_have_text("Turn running", timeout=15000)
        expect(peer.get_by_role("textbox", name="Message")).to_be_focused()

        peer.evaluate("""() => {
          window.__deliveryHistory = [];
          const el = document.getElementById("delivery-status");
          const record = () => window.__deliveryHistory.push(el.textContent);
          record();
          new MutationObserver(record).observe(el, {childList: true, characterData: true, subtree: true});
        }""")

        peer_draft = peer.get_by_role("textbox", name="Message")
        peer_draft.fill("Participant steer")
        peer.get_by_role("button", name="Steer").click()
        expect(peer.get_by_role("button", name="Join live work")).to_be_visible(timeout=15000)
        assert dropped_steer

        peer.get_by_role("button", name="Join live work").click()
        expect(peer.locator("#access")).to_have_text("Live · participant", timeout=15000)
        expect(peer.locator("#session-status")).to_have_text("Turn running", timeout=15000)
        expect(peer.get_by_role("textbox", name="Message")).to_be_focused()
        unresolved_notice = peer.locator("#delivery-status").inner_text()
        unresolved_draft = peer_draft.input_value()
        steer_unlocked = peer.locator("#steer").is_enabled()

        release.set()
        expect(peer.get_by_text("Fixture reply: complete", exact=True)).to_have_count(5, timeout=15000)
        expect(peer.locator("#session-status")).to_have_text("Ready", timeout=15000)
        history = peer.evaluate("window.__deliveryHistory")
        assert not any("resend" in item.lower() or "delivery not confirmed." in item.lower() for item in history), history
        expect(peer.get_by_text("Participant steer", exact=True)).to_have_count(1, timeout=15000)
        expect(peer.locator("#delivery-status")).to_have_text("Steer delivered.", timeout=15000)
        expect(peer.locator("#delivery-status")).not_to_contain_text("not confirmed", ignore_case=True)
        expect(peer_draft).to_have_value("")
        assert unresolved_notice == "Delivery not confirmed yet; it will show in the transcript if it was delivered."
        assert unresolved_draft == "Participant steer"
        assert steer_unlocked


def check_ux_regressions(browser, base, tokens, release):
    from playwright.sync_api import expect

    release.set()
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as context:
        page = context.new_page()
        page.goto(base)
        token = page.get_by_label("Serve token")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)

        # M3 (stored Older/Newer focus) + M2 (live older history paging).
        page.get_by_role("button", name="Catalog fixture 21").click()
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        older = page.locator("#older")
        newer = page.locator("#newer")
        older.focus()
        older.press("Enter")
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(older).to_be_focused()
        newer.focus()
        newer.press("Enter")
        expect(page.locator("#history-position")).to_have_text("Newest page", timeout=15000)
        expect(newer).to_be_focused()

        page.get_by_role("button", name="Resume session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#history-position")).not_to_contain_text("reload", ignore_case=True)
        expect(older).to_have_attribute("aria-disabled", "false", timeout=15000)
        expect(page.locator("#list-status")).to_contain_text("Showing", timeout=15000)
        resumed_header = page.locator("#session-head").inner_text()
        assert "[object" not in resumed_header, f"N1: session header must not contain '[object': {resumed_header!r}"
        expect(page.locator("#entries > li")).to_have_count(256, timeout=15000)
        window_first = page.locator("#entries > li .entry-text").first.inner_text()
        window_last = page.locator("#entries > li .entry-text").last.inner_text()
        assert window_first == "stored question 072", f"unexpected live window start: {window_first!r}"
        older.focus()
        older.press("Enter")
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(older).to_be_focused()
        expect(page.locator("#entries > li .entry-text").last).not_to_have_text(window_last, timeout=15000)
        page1_last = page.locator("#entries > li .entry-text").last.inner_text()
        assert page1_last == "stored answer 071", (
            f"N2: first live Older page must end directly before {window_first!r}, got {page1_last!r}"
        )
        for step in range(2, 6):
            if page.get_by_text("stored question 000", exact=True).count():
                break
            older.focus()
            older.press("Enter")
            label = f"History · {step} pages back"
            expect(page.locator("#history-position")).to_have_text(label, timeout=15000)
            expect(older).to_be_focused()
        expect(page.get_by_text("stored question 000", exact=True)).to_be_visible(timeout=15000)

        reload_btn = page.locator("#reload-history")
        reload_btn.focus()
        reload_btn.press("Enter")
        expect(page.locator("#history-position")).not_to_contain_text("History ·", timeout=15000)
        expect(reload_btn).to_be_focused()

        # B2 + M3 + N4 (unusable controls not tab stops; Stop mid-tool settles and keeps focus).
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        assert page.evaluate(
            "['older','newer','stop'].every((i)=>{const e=document.getElementById(i);return e.disabled || e.tabIndex < 0;})"
        ), "N4: unusable Older/Newer/Stop must not be tab stops"
        root = page.locator("#session-meta").inner_text().split(" · ")[0]
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("TOOLCALL bash stop")
        page.get_by_role("button", name="Send").click()
        expect(page.locator("#session-status")).to_have_text("Tool running", timeout=15000)
        expect(page.locator("details.tool summary span").last).to_have_text("Running", timeout=15000)
        stop_btn = page.locator("#stop")
        stop_btn.focus()
        stop_btn.press("Enter")
        expect(page.locator("#session-status")).to_have_text("Turn stopped.", timeout=15000)
        expect(stop_btn).to_be_focused()
        expect(page.locator("details.tool summary span").last).to_have_text("Stopped", timeout=15000)

        # N6 + N5: same-tab switch-back, second-tab Join, and tab-reload reclaim.
        def start_reclaim_observer(target):
            target.evaluate("""() => {
              window.__reclaimLog = [];
              const snap = () => {
                const acq = document.getElementById("acquire");
                const item = {
                  access: document.getElementById("access").textContent,
                  acquire: acq.hidden ? "" : acq.textContent,
                  status: document.getElementById("session-status").textContent,
                };
                const prev = window.__reclaimLog.at(-1);
                if (!prev || prev.access !== item.access || prev.acquire !== item.acquire || prev.status !== item.status) {
                  window.__reclaimLog.push(item);
                }
              };
              const obs = new MutationObserver(snap);
              for (const id of ["access", "acquire", "session-status"]) {
                obs.observe(document.getElementById(id), {
                  childList: true, characterData: true, subtree: true, attributes: true, attributeFilter: ["hidden"],
                });
              }
              window.__stopReclaimObserver = () => { snap(); obs.disconnect(); return window.__reclaimLog; };
            }""")

        def assert_direct_reclaim(target, session_id, label):
            start_reclaim_observer(target)
            target.locator(f'.session-select[data-session="{session_id}"]').click()
            target.wait_for_function(
                "() => {"
                "  const access = document.getElementById('access').textContent;"
                "  const acquire = document.getElementById('acquire');"
                "  return access === 'Live · owner' || ("
                "    !acquire.hidden && !acquire.disabled && acquire.getAttribute('aria-disabled') !== 'true'"
                "  );"
                "}",
                timeout=15000,
            )
            seq = target.evaluate("window.__stopReclaimObserver()")
            access = target.locator("#access").inner_text()
            acquire_visible = target.locator("#acquire").is_visible()
            acquire_text = target.locator("#acquire").inner_text() if acquire_visible else ""
            assert access == "Live · owner" and not acquire_visible, (
                f"{label}: expected direct reclaim to 'Live · owner' without acquire action, "
                f"got access={access!r} acquire={acquire_text!r} seq={seq!r}"
            )
            expect(target.locator("#composer")).to_be_visible(timeout=15000)
            expect(target.locator("#acquire")).to_be_hidden(timeout=15000)
            expect(target.locator("#session-status")).to_have_text("Ready", timeout=15000)
            bad = [
                step for step in seq
                if step["access"] == "Owner disconnected"
                or "read-only" in step["access"].lower()
                or step["acquire"] in ("Join live work", "Reclaim session")
                or "no connected owner" in step["status"].lower()
                or "could not" in step["status"].lower()
                or "error" in step["status"].lower()
            ]
            assert not bad, f"{label}: unexpected fallback/error step during reclaim: {bad!r} (seq={seq!r})"

        # Same-tab switch away to another session and back must reclaim directly without failing first.
        page.get_by_role("button", name="Catalog fixture 20").click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        expect(page.locator("#acquire")).to_have_text("Resume session", timeout=15000)
        assert_direct_reclaim(page, root, "N6 switch-back")

        # Second tab while the first tab owns the session must still offer Join live work with no error.
        with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as second_ctx:
            tab2 = second_ctx.new_page()
            tab2_hellos = []

            def tab2_route(client):
                upstream = client.connect_to_server()

                def request(raw):
                    frame = json.loads(raw)
                    if frame.get("method") == "hello":
                        tab2_hellos.append(frame["params"].get("session_id"))
                    upstream.send(raw)

                client.on_message(request)
                upstream.on_message(client.send)

            tab2.route_web_socket("**/web/socket", tab2_route)
            tab2.goto(base)
            tab2_token = tab2.get_by_label("Serve token")
            tab2_token.fill(tokens["controller_token"])
            tab2_token.press("Enter")
            expect(tab2.locator("#connection")).to_have_text("Connected", timeout=15000)
            tab2.locator(f'.session-select[data-session="{root}"]').click()
            expect(tab2.locator("#acquire")).to_have_text("Join live work", timeout=15000)
            expect(tab2.locator("#access")).to_have_text("Live · read-only", timeout=15000)
            expect(tab2.locator("#session-status")).to_have_text("Ready", timeout=15000)
            assert tab2_hellos.count(root) == 1, f"expected one exact-id reclaim probe on selection, got {tab2_hellos!r}"

        # Observer-role connection must never try exact-id reclaim on a resident row.
        with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as obs_ctx:
            obs = obs_ctx.new_page()
            obs_hellos = []

            def obs_route(client):
                upstream = client.connect_to_server()

                def request(raw):
                    frame = json.loads(raw)
                    if frame.get("method") == "hello":
                        obs_hellos.append(frame["params"].get("session_id"))
                    upstream.send(raw)

                client.on_message(request)
                upstream.on_message(client.send)

            obs.route_web_socket("**/web/socket", obs_route)
            obs.goto(base)
            obs.get_by_label("Connect as").select_option("observer")
            obs_token = obs.get_by_label("Serve token")
            obs_token.fill(tokens["observer_token"])
            obs_token.press("Enter")
            expect(obs.locator("#connection")).to_have_text("Connected", timeout=15000)
            obs.locator(f'.session-select[data-session="{root}"]').click()
            expect(obs.locator("#access")).to_have_text("Live · read-only", timeout=15000)
            expect(obs.locator("#acquire")).to_be_hidden(timeout=15000)
            assert all(sid is None for sid in obs_hellos), f"observer must never send session_id in hello: {obs_hellos!r}"

        # Tab reload must reclaim directly on selection without offering Join or showing Owner disconnected.
        reload_hellos = []
        drop_send_reply = False

        def reload_route(client):
            nonlocal drop_send_reply
            upstream = client.connect_to_server()
            send_id = None

            def request(raw):
                nonlocal send_id
                frame = json.loads(raw)
                if frame.get("method") == "hello":
                    reload_hellos.append(frame["params"].get("session_id"))
                if frame.get("method") == "send" and drop_send_reply:
                    send_id = frame["id"]
                upstream.send(raw)

            def response(raw):
                nonlocal drop_send_reply
                frame = json.loads(raw)
                if drop_send_reply and send_id is not None and frame.get("id") == send_id:
                    drop_send_reply = False
                    upstream.close()
                    client.close()
                    return
                client.send(raw)

            client.on_message(request)
            upstream.on_message(response)

        page.route_web_socket("**/web/socket", reload_route)
        page.reload()
        token = page.get_by_label("Serve token")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        assert_direct_reclaim(page, root, "N5 tab-reload")
        assert reload_hellos.count(root) == 1, f"expected one exact-id reclaim on reload selection, got {reload_hellos!r}"
        # N8: focus returns to draft even when the socket drops while Send is in flight.
        drop_send_reply = True
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("After reload reclaim")
        page.get_by_role("button", name="Send").click()
        expect(page.get_by_text("After reload reclaim", exact=True)).to_have_count(1, timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        expect(draft).to_be_focused(timeout=15000)
        assert not drop_send_reply, "N8: expected mid-submission drop to trigger"


def check_approval_reclaim_and_rejoin(browser, base, tokens):
    from playwright.sync_api import expect

    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as context:
        page = context.new_page()
        approves = []
        state = {
            "drop_on_approve": False,
            "hold_steer": False,
            "hold_delivery_status": False,
            "held_delivery_status": None,
            "fail_next_join": False,
            "hold_approve_for_rejoin": False,
            "held_approve": None,
            "hold_next_join": False,
            "held_join": None,
        }

        def route(client):
            upstream = client.connect_to_server()
            steer_id = None
            delivery_status_id = None
            join_id = None

            def request(raw):
                nonlocal steer_id, delivery_status_id, join_id
                frame = json.loads(raw)
                method = frame["method"]
                if method == "steer" and state["hold_steer"]:
                    steer_id = frame["id"]
                    upstream.send(raw)
                    return
                if method == "approve":
                    approves.append(frame["params"])
                    if state["drop_on_approve"]:
                        state["drop_on_approve"] = False
                        state["hold_steer"] = False
                        state["hold_delivery_status"] = True
                        upstream.close()
                        client.close()
                        return
                    if state["hold_approve_for_rejoin"]:
                        state["hold_approve_for_rejoin"] = False
                        state["held_approve"] = (client, frame["id"])
                        return
                if method == "delivery_status" and state["hold_delivery_status"]:
                    delivery_status_id = frame["id"]
                if method == "session_history_and_subscribe":
                    if state["fail_next_join"]:
                        state["fail_next_join"] = False
                        client.send(json.dumps({
                            "jsonrpc": "2.0", "id": frame["id"],
                            "error": {"code": -32005, "message": "injected join failure"},
                        }))
                        return
                    if state["hold_next_join"]:
                        join_id = frame["id"]
                upstream.send(raw)

            def response(raw):
                nonlocal delivery_status_id, join_id
                frame = json.loads(raw)
                if steer_id is not None and state["hold_steer"] and (
                    frame.get("id") == steer_id or (
                        frame.get("method") == "event" and frame["params"]["event"] == "user_message"
                    )
                ):
                    return
                if delivery_status_id is not None and frame.get("id") == delivery_status_id:
                    delivery_status_id = None
                    state["hold_delivery_status"] = False
                    state["held_delivery_status"] = (client, raw)
                    return
                if join_id is not None and frame.get("id") == join_id:
                    join_id = None
                    state["hold_next_join"] = False
                    state["held_join"] = (client, raw)
                    if state["held_approve"] is not None:
                        approve_client, approve_id = state["held_approve"]
                        state["held_approve"] = None
                        approve_client.send(json.dumps({
                            "jsonrpc": "2.0", "id": approve_id,
                            "error": {"code": -32006, "message": "already resolved"},
                        }))
                    return
                client.send(raw)

            client.on_message(request)
            upstream.on_message(response)

        page.route_web_socket("**/web/socket", route)
        page.goto(base)
        token = page.get_by_label("Serve token")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)

        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Fixture approval")
        draft.press("Control+Enter")
        cards = page.locator("#approval-cards > li")
        expect(cards).to_have_count(1, timeout=15000)

        # Scenario A: socket drop mid-steer + mid-approve triggers reclaim; approval
        # card must stay disabled (and not labeled read-only) while reclaim holds
        # the lock, and stale "Recording decision…" must not survive the new socket.
        state["hold_steer"] = True
        state["drop_on_approve"] = True
        draft.fill("Steer during approval")
        page.get_by_role("button", name="Steer").click()
        approve_btn = cards.get_by_role("button", name="Approve once")
        approve_btn.click()

        expect(cards).to_have_count(1, timeout=15000)
        expect(approve_btn).to_be_disabled()
        expect(page.locator("#approval-help")).not_to_contain_text("Read-only")
        expect(page.locator("#approval-status")).not_to_contain_text("Recording decision")
        before = len(approves)
        approve_btn.evaluate("button => button.onclick()")
        assert len(approves) == before
        deadline = time.monotonic() + 10
        while state["held_delivery_status"] is None and time.monotonic() < deadline:
            page.wait_for_timeout(50)
        assert state["held_delivery_status"] is not None
        expect(cards).to_have_count(1, timeout=15000)
        expect(approve_btn).to_be_disabled()
        expect(page.locator("#approval-help")).not_to_contain_text("Read-only")
        expect(page.locator("#approval-status")).to_have_text("Decision not confirmed.")
        held_client, held_raw = state["held_delivery_status"]
        state["held_delivery_status"] = None
        held_client.send(held_raw)
        expect(approve_btn).to_be_enabled(timeout=15000)
        expect(page.locator("#approval-status")).to_have_text("Decision not confirmed.")
        assert len(approves) == before
        expect(page.locator("#delivery-status")).to_have_text("Steer accepted.", timeout=15000)

        # Scenario B: a failed Reload transcript rejoin must not leave a stale
        # approval card actionable on a broken replay stream.
        state["fail_next_join"] = True
        page.get_by_role("button", name="Reload transcript").click()
        expect(cards).to_have_count(0, timeout=15000)
        expect(page.locator("#access")).not_to_have_text("Live · owner")
        page.get_by_role("button", name="Reload transcript").click()
        expect(cards).to_have_count(1, timeout=15000)
        expect(approve_btn).to_be_enabled(timeout=15000)

        # Scenario C: an approval reconcile triggered while a rejoin holds the lock
        # must wait for the rejoin instead of returning early on stale state.
        state["hold_approve_for_rejoin"] = True
        state["hold_next_join"] = True
        approve_btn.click()
        page.get_by_role("button", name="Reload transcript").click()
        expect(page.locator("#approval-status")).to_contain_text(
            "Request already resolved or expired", timeout=15000
        )
        expect(page.locator("#approval-status")).to_have_text(
            "Request already resolved or expired. Checking live state…"
        )
        assert state["held_join"] is not None
        join_client, join_raw = state["held_join"]
        state["held_join"] = None
        join_client.send(join_raw)
        expect(page.locator("#approval-status")).to_have_text(
            "Request already resolved or expired.", timeout=15000
        )
        expect(approve_btn).to_be_enabled(timeout=15000)

        approve_btn.click()
        expect(page.locator("#approval-status")).to_have_text("Approval recorded.", timeout=15000)
        expect(cards).to_have_count(0, timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)


def _seed_sessions(zeta_home: Path, user_home: Path) -> None:
    from zeta.core.session import SessionManager
    from zeta.project_registry import ProjectRegistry
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        with_message_origin,
    )

    project = ProjectRegistry(zeta_home / "projects").create_project("smoke", "smoke")
    manager = SessionManager(zeta_home, user_home=user_home)
    for number in range(21):
        long_fixture = number == 20
        opened = manager.create(
            provider="ollama" if long_fixture else "codex",
            model="fixture:1" if long_fixture else "offline",
            cwd=user_home, auto_project=False,
            project_id=project.project_id if number == 0 else None,
            name=f"Catalog fixture {number + 1:02d}",
        )
        if long_fixture:
            for i in range(200):
                opened.store.append_message(
                    with_message_origin(
                        Message(MessageRole.USER, [TextContent(f"stored question {i:03d}")]),
                        MessageOrigin.USER,
                    )
                )
                opened.store.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent(f"stored answer {i:03d}")])
                )
        opened.store.close()


def seed(zeta_home: Path, user_home: Path) -> None:
    # Sync Playwright owns a running asyncio loop on this thread; run storage setup off-loop.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(_seed_sessions, zeta_home, user_home).result()


def check_browser(base: str, tokens: dict, home: Path, artifacts: Path, release: Event) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as playwright, playwright.chromium.launch() as browser:
        page = browser.new_page(viewport={"width": 1100, "height": 760}, color_scheme="light")
        page_errors = []
        page.on("pageerror", lambda _error: page_errors.append("uncaught page exception"))
        response = page.goto(base)
        assert response is not None and response.ok
        expect(page.get_by_role("heading", name="Sessions")).to_be_visible()
        expect(page.locator("#list-status")).to_have_text("Connect to load sessions.")
        page.keyboard.press("Tab")
        expect(page.get_by_role("link", name="Skip to sessions")).to_be_focused()
        page.keyboard.press("Tab")
        expect(page.get_by_label("Serve token")).to_be_focused()
        page.screenshot(path=artifacts / "01-before-connect.png")

        token = page.get_by_label("Serve token")
        token.fill("invalid-token")
        token.press("Enter")
        expect(page.get_by_role("alert")).to_contain_text("Could not connect")
        expect(token).to_have_value("")
        token.fill(tokens["observer_token"])
        token.press("Enter")
        expect(page.get_by_role("alert")).to_contain_text("observer-only")
        page.get_by_label("Connect as").select_option("observer")
        token.fill(tokens["observer_token"])
        token.press("Enter")
        expect(page.locator("#role")).to_have_text("Observer · read-only")
        expect(page.locator("#list-status")).to_have_text(
            "No sessions on this server yet. Start a session in the zeta TUI; it appears here after Refresh."
        )
        page.get_by_role("button", name="Disconnect").click()
        expect(token).to_be_focused()

        seed(home / "zeta", home)
        page.get_by_label("Connect as").select_option("controller")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected")
        expect(page.locator("#role")).to_have_text("Controller")
        expect(page.get_by_role("listitem")).to_have_count(20)
        expect(page.get_by_text("Stored", exact=True)).to_have_count(20)
        page.screenshot(path=artifacts / "02-after-connect.png")
        page.get_by_role("button", name="Next", exact=True).press("Enter")
        expect(page.get_by_role("listitem")).to_have_count(1)
        expect(page.locator("#list-status")).to_have_text("Showing 21–21")
        page.set_viewport_size({"width": 360, "height": 780})
        page.emulate_media(color_scheme="dark")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.screenshot(path=artifacts / "03-narrow-dark.png", full_page=True)
        page.get_by_role("button", name="Previous").press("Enter")
        expect(page.get_by_role("listitem")).to_have_count(20)
        project = page.locator("#project")
        project.focus()
        project.select_option(label="smoke")
        expect(page.get_by_role("listitem")).to_have_count(1)
        expect(project).to_be_focused()
        expect(token).to_have_value("")
        assert page.url == base
        assert not page.evaluate("localStorage.length + sessionStorage.length")
        assert not page.context.cookies()
        assert not page_errors
        page.reload()
        expect(page.locator("#connection")).to_have_text("Offline")
        expect(token).to_have_value("")
        page.close()
        check_replay(browser, base, tokens, release, artifacts)
        check_ux_regressions(browser, base, tokens, release)
        check_approval_reclaim_and_rejoin(browser, base, tokens)
        attention = runpy.run_path(str(Path(__file__).with_name("smoke_web_attention.py")))
        attention["check_attention"](browser, base, tokens, home, artifacts)


def main(artifacts: Path) -> None:
    import zeta

    assert Path(sys.prefix) in Path(zeta.__file__).resolve().parents, "zeta must come from the installed wheel"
    artifacts.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="zeta-web-") as raw_home, offline_model() as (endpoint, release):
        home = Path(raw_home)
        zeta_home = home / "zeta"
        zeta_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        settings = zeta_home / "settings.toml"
        settings.write_text('enforce_approvals = true\n\n[approval]\nallow = ["bash(echo line1)", "bash(sleep 30)"]\n')
        settings.chmod(0o600)
        server_path = Path(sys.executable).with_name("zeta")
        env = {
            "HOME": str(home), "ZETA_HOME": str(home / "zeta"),
            "PATH": f"{server_path.parent}:/usr/bin:/bin",
            "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(home / "cache"),
        }
        env["OLLAMA_HOST"] = endpoint
        os.environ.update(env)
        with (home / "serve.log").open("w") as log, subprocess.Popen(
            [str(server_path), "serve", "--web", "--provider", "ollama", "--model", "fixture:1", "--cwd", str(home), "--tools", "bash"],
            cwd=home, env=env, stdout=log, stderr=log,
        ) as server:
            try:
                tokens = discovery(home / "zeta/run/serve.ws.json", server)
                check_browser(f"http://127.0.0.1:{tokens['port']}/", tokens, home, artifacts, release)
                log_text = (home / "serve.log").read_text()
                if any(tokens[key] in log_text for key in ("controller_token", "observer_token")):
                    raise AssertionError("serve printed a credential")
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
    print("installed-wheel Chromium smoke passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
