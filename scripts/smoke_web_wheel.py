"""CI only: drive the installed zeta wheel in Chromium with a synthetic home."""

from __future__ import annotations

import json
import os
import re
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


DELTA_PAINT = runpy.run_path(str(Path(__file__).with_name("smoke_web_delta_paint.py")))
_DIFF_BIG_PAD = "pad_line_0123456789\n" * 410


@contextmanager
def offline_model():
    release = Event()
    child_release = Event()
    nested_release = Event()
    outer_resume_release = Event()
    gamma_release = Event()
    beta_release = Event()

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def frame(self, message, done):
            self.wfile.write(json.dumps({"message": message, "done": done, "done_reason": "stop"}).encode() + b"\n")
            self.wfile.flush()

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
            newest_inputs = []
            for item in reversed(msgs):
                if item.get("role") in {"assistant", "tool"}:
                    break
                if item.get("role") == "user":
                    newest_inputs.append(item.get("content") or "")
            child_prompt = next((marker for marker in (
                "Start child fixture", "First child fixture", "Nested child fixture",
                "SPAWN2 nested refresh", "ALPHA_GRANDCHILD_WORK", "GAMMA_GRANDCHILD_WAIT",
                "BETA_KEEP_RUNNING", "SPAWNFAIL terminal error", "CHILD_FAILHARD please",
                "CHILD_FINISH_OK please", "CHILD_DIFF_FIXTURE",
            ) if any(marker in text.splitlines() for text in newest_inputs)), None)
            child_followup = any("Synthetic follow-up" in text for text in newest_inputs)
            live_followup = any("FOLLOWUP live prompt check" in text for text in newest_inputs)
            ran_nested = any(
                call["function"]["arguments"].get("description") == "Nested child fixture"
                for message in msgs for call in message.get("tool_calls", [])
            )
            ran_gamma = any(
                call["function"]["arguments"].get("description") == "Gamma grandchild"
                for message in msgs for call in message.get("tool_calls", [])
            )
            ran_child_bash = any(
                call["function"]["name"] == "bash"
                and "child-ok" in str(call["function"]["arguments"].get("command", ""))
                for message in msgs for call in message.get("tool_calls", [])
            )
            ran_nested_bash = any(
                call["function"]["name"] == "bash"
                and "echo line1" in str(call["function"]["arguments"].get("command", ""))
                for message in msgs for call in message.get("tool_calls", [])
            ) and any(
                "Nested child fixture" in (m.get("content") or "")
                for m in msgs if m.get("role") == "user"
            )
            if child_prompt == "CHILD_FAILHARD please":
                body = b'{"error":"synthetic model failure"}'
                self.send_response(400)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            try:
                if child_prompt == "SPAWN2 nested refresh":
                    self.frame({"tool_calls": [
                        {"function": {"name": "agent", "arguments": {
                            "prompt": "ALPHA_GRANDCHILD_WORK", "description": "Alpha worker", "background": True,
                        }}},
                        {"function": {"name": "agent", "arguments": {
                            "prompt": "BETA_KEEP_RUNNING", "description": "Beta worker", "background": True,
                        }}},
                    ]}, True)
                    return
                if child_prompt == "ALPHA_GRANDCHILD_WORK":
                    self.frame({"tool_calls": [{"function": {"name": "agent", "arguments": {
                        "prompt": "GAMMA_GRANDCHILD_WAIT", "description": "Gamma grandchild", "background": False,
                    }}}]}, True)
                    return
                if child_prompt == "GAMMA_GRANDCHILD_WAIT":
                    gamma_release.wait(40)
                    self.frame({"content": "Gamma grandchild done"}, True)
                    return
                if child_prompt == "BETA_KEEP_RUNNING":
                    self.frame({"content": "Beta worker streaming"}, False)
                    beta_release.wait(40)
                    self.frame({"content": " done"}, True)
                    return
                if live_followup:
                    self.frame({"content": "Follow-up received: FOLLOWUP live prompt check"}, True)
                    return
                if child_prompt == "SPAWNFAIL terminal error":
                    self.frame({"tool_calls": [
                        {"function": {"name": "agent", "arguments": {
                            "prompt": "CHILD_FAILHARD please", "description": "Failing child", "background": True,
                        }}},
                        {"function": {"name": "agent", "arguments": {
                            "prompt": "CHILD_FINISH_OK please", "description": "Finishing child", "background": True,
                        }}},
                    ]}, True)
                    return
                if child_prompt == "CHILD_FINISH_OK please":
                    self.frame({"content": "Finishing child done"}, True)
                    return
                if "CHILD_DIFF_FIXTURE" in utext:
                    child_tools = sum(1 for item in msgs if item.get("role") == "tool")
                    if child_tools == 0:
                        self.frame({"tool_calls": [{"function": {"name": "edit", "arguments": {
                            "path": "diff_demo.py",
                            "old_string": "fresh_b = 2\n",
                            "new_string": "fresh_b = 22\nfresh_b2 = 23\n",
                        }}}]}, True)
                    else:
                        self.frame({"content": "Child diff done"}, True)
                    return
                if "DIFF_LIVE_FIXTURE" in utext:
                    last_diff_idx = max(
                        i for i, item in enumerate(msgs)
                        if item.get("role") == "user" and "DIFF_LIVE_FIXTURE" in (item.get("content") or "")
                    )
                    after_diff = msgs[last_diff_idx + 1 :]
                    if any("big_diff.txt" in (item.get("content") or "") for item in after_diff if item.get("role") == "tool"):
                        self.frame({"content": "Diff live fixture complete"}, True)
                        return
                    diff_tools = sum(1 for item in after_diff if item.get("role") == "tool")
                    diff_calls = [
                        {"function": {"name": "write", "arguments": {
                            "path": "diff_demo.py",
                            "content": (
                                "line 1\nline 2\nline 3\nline 4\nline 5\n"
                                "alpha_old = 1\nbeta_old = 2\n<b>literal</b>\nline 9\nline 10\n"
                            ),
                        }}},
                        {"function": {"name": "edit", "arguments": {
                            "path": "diff_demo.py",
                            "old_string": "alpha_old = 1\nbeta_old = 2\n",
                            "new_string": "alpha_new = 10\nbeta_new = 20\n<script>alert(1)</script>\n",
                        }}},
                        {"function": {"name": "edit", "arguments": {
                            "path": "diff_demo.py",
                            "edits": [
                                {"old_string": "line 1\n", "new_string": "line 1 updated\n"},
                                {"old_string": "line 10\n", "new_string": "line 10 updated\nline 11 added\n"},
                            ],
                        }}},
                        {"function": {"name": "write", "arguments": {
                            "path": "diff_demo.py",
                            "content": "fresh_a = 1\nfresh_b = 2\nfresh_c = 3\nfresh_d = 4\n",
                        }}},
                        {"function": {"name": "edit", "arguments": {
                            "path": "big_diff.txt",
                            "old_string": "header_old\n" + _DIFF_BIG_PAD,
                            "new_string": "header_new\n" + _DIFF_BIG_PAD,
                        }}},
                    ]
                    if diff_tools < len(diff_calls):
                        self.frame({"tool_calls": [diff_calls[diff_tools]]}, True)
                    else:
                        self.frame({"content": "Diff live fixture complete"}, True)
                    return
                if "DIFF_EXPAND_FIXTURE" in utext:
                    last_exp_idx = max(
                        i for i, item in enumerate(msgs)
                        if item.get("role") == "user" and "DIFF_EXPAND_FIXTURE" in (item.get("content") or "")
                    )
                    after_exp = msgs[last_exp_idx + 1 :]
                    exp_tools = sum(1 for item in after_exp if item.get("role") == "tool")
                    write_128 = "\n".join(
                        f"line_{i:03d} = {'x' * 260 if i == 5 else '<img onerror=1>' if i == 128 else f'val_{i}'}"
                        for i in range(1, 129)
                    ) + "\n"
                    pure_ins_old = "def helper_1():\n    return 1\n\ndef a(x):\n    return x + 1\n"
                    pure_ins_new = (
                        "def helper_1():\n    return 1\n\n"
                        + "\n".join(f"def b_{i}(x): return x + {i}" for i in range(1, 24))
                        + "\ndef a(x):\n    return x + 1\n"
                    )
                    exp_calls = [
                        {"function": {"name": "write", "arguments": {
                            "path": "expand_demo.py",
                            "content": write_128,
                        }}},
                        {"function": {"name": "edit", "arguments": {
                            "path": "pure_ins.py",
                            "old_string": pure_ins_old,
                            "new_string": pure_ins_new,
                        }}},
                    ]
                    if exp_tools < len(exp_calls):
                        self.frame({"tool_calls": [exp_calls[exp_tools]]}, True)
                    else:
                        self.frame({"content": "Diff expand fixture complete"}, True)
                    return
                if "SPAWN_CHILD_DIFF" in utext:
                    last_spawn_idx = max(
                        i for i, item in enumerate(msgs)
                        if item.get("role") == "user" and "SPAWN_CHILD_DIFF" in (item.get("content") or "")
                    )
                    spawn_tools = sum(1 for item in msgs[last_spawn_idx + 1 :] if item.get("role") == "tool")
                    if spawn_tools == 0:
                        self.frame({"tool_calls": [{"function": {"name": "agent", "arguments": {
                            "prompt": "CHILD_DIFF_FIXTURE", "description": "Child diff worker", "background": False,
                        }}}]}, True)
                    else:
                        self.frame({"content": "Child diff parent done"}, True)
                    return
                if "NO_FIDELITY_EDIT" in utext:
                    last_nf_idx = max(
                        i for i, item in enumerate(msgs)
                        if item.get("role") == "user" and "NO_FIDELITY_EDIT" in (item.get("content") or "")
                    )
                    nf_tools = sum(1 for item in msgs[last_nf_idx + 1 :] if item.get("role") == "tool")
                    if nf_tools == 0:
                        self.frame({"tool_calls": [{"function": {"name": "edit", "arguments": {
                            "path": "diff_demo.py",
                            "old_string": "fresh_c = 3\n",
                            "new_string": "fresh_c = 33\n",
                        }}}]}, True)
                    else:
                        self.frame({"content": "No fidelity edit done"}, True)
                    return
                if ran_gamma:
                    self.frame({"content": "Alpha worker done"}, True)
                    return
                if child_prompt in {"Start child fixture", "First child fixture"}:
                    task = "First child fixture" if child_prompt == "Start child fixture" else "Nested child fixture"
                    self.frame({"tool_calls": [{"function": {"name": "agent", "arguments": {
                        "prompt": task, "description": task, "background": child_prompt == "Start child fixture",
                    }}}]}, True)
                    return
                if child_prompt == "Nested child fixture":
                    nested_release.wait(40)
                    self.frame({"tool_calls": [{"function": {"name": "bash", "arguments": {
                        "command": "echo line1",
                    }}}]}, True)
                    return
                if ran_nested_bash:
                    self.frame({"content": "Nested child transcript fixture"}, True)
                    return
                if child_followup:
                    self.frame({"tool_calls": [{"function": {"name": "bash", "arguments": {
                        "command": "printf '%s' 'child-ok'",
                    }}}]}, True)
                    return
                if ran_child_bash:
                    self.frame({"content": "Child follow-up done"}, True)
                    return
                if ran_nested:
                    outer_resume_release.wait(40)
                    self.frame({"content": "First child transcript fixture"}, False)
                    child_release.wait(40)
                    self.frame({"content": " done"}, True)
                    return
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
                if DELTA_PAINT["DELTA_BURST_PROMPT"] in utext:
                    DELTA_PAINT["delta_burst_reply"](self.frame)
                    return
                if "ABORT_MULTI_CHUNK" in utext:
                    self.frame({"content": "Fixture reply"}, False)
                    for idx in range(8):
                        self.frame({"content": f" word{idx}"}, False)
                    release.wait(15)
                    self.frame({"content": " tail"}, True)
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
            yield (
                f"http://127.0.0.1:{server.server_port}",
                release, child_release, nested_release, outer_resume_release, gamma_release, beta_release,
            )
        finally:
            release.set()
            child_release.set()
            nested_release.set()
            outer_resume_release.set()
            gamma_release.set()
            beta_release.set()
            server.shutdown()
            thread.join(timeout=5)


def take_explicitly(page):
    """A tab that never owned a resident session reads it; Join live work, then Reclaim session takes it."""
    from playwright.sync_api import expect

    acquire = page.locator("#acquire")
    expect(acquire).to_have_text("Join live work", timeout=15000)
    acquire.click()
    expect(acquire).to_have_text("Reclaim session", timeout=15000)
    acquire.click()


def retire_resident_sessions(
    base: str,
    tokens: dict,
    *,
    keep_ids: tuple[str, ...] = (),
    keep_names: tuple[str, ...] = (),
) -> None:
    """Retire idle resident sessions by swapping through them on one non-parking controller socket.

    Serve keeps closed tabs' sessions resident for the 90 s reconnect grace, capped at 20.
    Swapping across resident sessions without ``session_park`` retires each outgoing session
    immediately, leaving only the kept session(s) (or one keeper) resident.
    """
    from urllib.parse import urlsplit

    from websockets.sync.client import connect as ws_connect

    parsed = urlsplit(base)
    ws_url = f"ws://{parsed.netloc}/web/socket"
    origin = f"http://{parsed.netloc}"
    req_id = 0

    def call(ws, method: str, params: dict) -> dict:
        nonlocal req_id
        req_id += 1
        cid = req_id
        ws.send(json.dumps({"jsonrpc": "2.0", "id": cid, "method": method, "params": params}))
        while True:
            frame = json.loads(ws.recv(timeout=15))
            if frame.get("id") == cid:
                return frame

    with ws_connect(
        ws_url,
        subprotocols=["zeta.v1", f"zeta.bearer.{tokens['controller_token']}"],
        origin=origin,
        open_timeout=15,
        close_timeout=10,
    ) as ws:
        hello = call(ws, "hello", {
            "protocol_version": "1.1",
            "role": "controller",
            "features": ["multi_controller", "list_sessions_paging", "resume_attach"],
        })
        if "error" in hello:
            raise AssertionError(f"retire hello failed: {hello!r}")

        resident: list[dict] = []
        offset = 0
        while True:
            page = call(ws, "list_sessions", {"offset": offset, "limit": 50})
            if "error" in page:
                raise AssertionError(f"retire list_sessions failed: {page!r}")
            result = page.get("result") or {}
            for row in result.get("sessions") or []:
                if row.get("resident"):
                    resident.append(row)
            nxt = result.get("next_offset")
            if nxt is None:
                break
            offset = nxt

        if len(resident) <= 1:
            return

        keep_id_set = set(keep_ids)
        keep_name_set = set(keep_names)
        kept = [
            row["session_id"] for row in resident
            if row["session_id"] in keep_id_set or row.get("name") in keep_name_set
        ]
        kept_set = set(kept)
        to_retire = [row["session_id"] for row in resident if row["session_id"] not in kept_set]
        if not to_retire:
            return
        if not kept:
            kept = [to_retire.pop()]
        for sid in [*to_retire, kept[0]]:
            # Chromium closes a closed context's sockets after Playwright returns, so the
            # tab can still be sid's live controller until serve reads that close (ZETA-655).
            # Only serve's answer shows the release: retry session_controlled until it lands.
            deadline = time.monotonic() + 10
            while "error" in (resp := call(ws, "resume", {"session_id": sid})):
                code = (resp["error"].get("data") or {}).get("code")
                if code != "session_controlled" or time.monotonic() > deadline:
                    raise AssertionError(f"retire resume({sid}) failed: {resp!r}")
                time.sleep(0.05)


def check_replay(browser, base, tokens, release, artifacts):
    from playwright.sync_api import expect

    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as context:
        page = context.new_page()
        sends = []
        hellos = []
        held = False
        opened = False
        late_list_keys = set()
        late_lists = []

        def route(client):
            nonlocal held
            upstream = client.connect_to_server()
            send_id = None
            root = None

            def request(raw):
                nonlocal send_id, root, opened
                frame = json.loads(raw)
                opened = opened or frame["method"] == "new_session"
                if opened and not held and frame["method"] == "list_sessions":
                    late_list_keys.add((client, frame["id"]))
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
                if (
                    not held
                    and (client, frame.get("id")) in late_list_keys
                    and "sessions" in (frame.get("result") or {})
                ):
                    late_lists.append((client, raw))  # post-new_session catalog pages land during reclaim
                    return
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
        page.clock.install()
        page.goto(base)
        token = page.get_by_label("Serve token")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        expect(page.locator("#list-status")).to_contain_text("Showing", timeout=15000)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root = page.locator("#session-meta").inner_text().split(" · ")[0]
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Synthetic replay")
        draft.press("Enter")
        draft.press("End")
        draft.press_sequentially("exactly once")
        deadline = time.monotonic() + 15
        while not late_lists and time.monotonic() < deadline:
            page.wait_for_timeout(20)
        # Freeze page timers so the owner reclaim stays scheduled while catalog pages land.
        page.clock.pause_at(page.evaluate("Date.now()") + 1)
        draft.press("Control+Enter")
        expect(page.locator("#access")).to_have_text("Interrupted")
        assert len(late_lists) >= 1
        for catalog_client, catalog_raw in late_lists:
            catalog_client.send(catalog_raw)
        late_lists.clear()
        expect(page.locator("#refresh")).to_have_attribute("aria-disabled", "false")
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.locator("#list-status")).to_contain_text("Showing")
        page.clock.resume()
        expect(page.locator("#delivery-status")).to_have_text("Message accepted.", timeout=15000)
        expect(page.locator("#access")).to_have_text("Live · owner")
        expect(draft).to_have_value("")
        expect(page.locator("#entries").get_by_text("Synthetic replay\nexactly once", exact=True)).to_have_count(1)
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
        expect(draft).to_be_focused()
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
            assert root not in tab2_hellos, f"a tab that never owned the session must not reclaim it: {tab2_hellos!r}"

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
        expect(page.locator("#list-status")).to_contain_text("Showing", timeout=15000)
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


# The root stays Ready while its background children run; the status then adds the running count.
ROOT_READY = re.compile(r"^Ready( · \d+ background tasks? running)?$")


def check_children(
    browser, base, tokens, release, child_release, nested_release,
    outer_resume_release, gamma_release, beta_release, artifacts,
):
    from playwright.sync_api import expect

    release.set()
    with browser.new_context(viewport={"width": 1160, "height": 760}, color_scheme="light") as context:
        root_joins = []
        child_sends = []
        observer_hellos = []
        page_errors = []
        listed_spawn2 = {}
        outer_history_syncs = []

        def run_sort_key(run_id):
            tail = run_id.rsplit(":", 1)[-1] if isinstance(run_id, str) else ""
            return (int(tail) if tail.isdecimal() and not tail.startswith("0") else float("inf"), str(run_id))

        def tab_to(page, locator, *, backward=False, limit=12):
            key = "Shift+Tab" if backward else "Tab"
            for _ in range(limit):
                page.keyboard.press(key)
                if locator.evaluate("el => el === document.activeElement"):
                    return
            active = page.evaluate("() => document.activeElement?.outerHTML?.slice(0, 120) ?? ''")
            raise AssertionError(f"could not reach target with {key}; active={active!r}")

        def connect(role="controller", observe_owner=False):
            page = context.new_page()
            if observe_owner:
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                def route(client):
                    upstream = client.connect_to_server()
                    pending_list_ids = set()
                    pending_history_ids = {}

                    def request(raw):
                        frame = json.loads(raw)
                        method = frame.get("method")
                        params = frame.get("params") or {}
                        req_id = frame.get("id")
                        if method == "session_history_and_subscribe":
                            root_joins.append(params.get("session_id"))
                        elif method == "child_run_send":
                            child_sends.append(params)
                        elif method == "hello" and params.get("role") == "observer":
                            observer_hellos.append(params)
                        elif method == "child_run_list" and req_id is not None:
                            pending_list_ids.add(req_id)
                        elif method == "child_run_history" and req_id is not None:
                            pending_history_ids[req_id] = params.get("run_id")
                        upstream.send(raw)

                    def response(raw):
                        frame = json.loads(raw)
                        req_id = frame.get("id")
                        if req_id in pending_list_ids:
                            pending_list_ids.discard(req_id)
                            runs = (frame.get("result") or {}).get("runs")
                            if isinstance(runs, list):
                                by_desc = {row.get("description"): row for row in runs}
                                if "Alpha worker" in by_desc and "Beta worker" in by_desc:
                                    listed_spawn2.clear()
                                    for row in runs:
                                        listed_spawn2[row["run_id"]] = dict(row)
                                    # Invert started_at vs run_number and return in started_at order
                                    # so any started_at-first sort fails deterministically.
                                    ordered = sorted(runs, key=lambda r: run_sort_key(r["run_id"]))
                                    rewritten = []
                                    for idx, row in enumerate(ordered):
                                        copy = dict(row)
                                        copy["started_at"] = f"2026-01-01T00:00:{20 - idx:02d}Z"
                                        rewritten.append(copy)
                                    rewritten.reverse()
                                    frame["result"]["runs"] = rewritten
                                    client.send(json.dumps(frame))
                                    return
                        if req_id in pending_history_ids:
                            run_id = pending_history_ids.pop(req_id)
                            if "result" in frame:
                                outer_history_syncs.append(run_id)
                        client.send(raw)

                    client.on_message(request)
                    upstream.on_message(response)

                page.route_web_socket("**/web/socket", route)
            page.goto(base)
            page.get_by_label("Connect as").select_option(role)
            field = page.get_by_label("Serve token")
            field.fill(tokens[f"{role}_token"])
            field.press("Enter")
            expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
            return page

        owner = connect(observe_owner=True)
        # A stored parent is read from stored data (smoke_web_child_stored.py covers a tree).
        owner.get_by_role("button", name="Catalog fixture 20").click()
        expect(owner.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        owner.get_by_role("button", name="Child agents").click()
        expect(owner.locator("#child-list-status")).to_have_text("No child runs under this parent.", timeout=15000)
        owner.get_by_role("button", name="Parent transcript").click()

        owner.get_by_role("button", name="New session").click()
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root = owner.locator("#session-meta").inner_text().split(" · ")[0]
        root_draft = owner.get_by_role("textbox", name="Message")
        root_draft.fill("Start child fixture")
        owner.get_by_role("button", name="Send", exact=True).click()
        expect(owner.get_by_text("Fixture reply: complete", exact=True)).to_have_count(1, timeout=15000)
        expect(owner.locator("#session-status")).to_have_text(ROOT_READY, timeout=15000)

        # Keep an unsent root draft and snapshot root transcript + join count before entering child view.
        root_draft.fill("Unsent root draft")
        entries_before = owner.locator("#entries .entry-text").all_text_contents()
        joins_before = len(root_joins)

        # Keyboard alone opens Child agents, selects the outer child, toggles, and opens the nested child.
        open_children = owner.get_by_role("button", name="Child agents")
        open_children.focus()
        open_children.press("Enter")
        expect(owner.locator("#children-title")).to_be_focused()
        outer = owner.get_by_role("button", name="First child fixture", exact=True)
        try:
            expect(outer).to_be_visible(timeout=15000)
        except AssertionError as error:
            raise AssertionError(owner.locator("#entries").text_content()) from error
        tab_to(owner, outer)
        outer.press("Enter")
        expect(owner.locator("#child-title")).to_be_focused()
        nested = owner.get_by_role("button", name="Nested child fixture", exact=True)
        try:
            expect(nested).to_be_visible(timeout=15000)
        except AssertionError as error:
            raise AssertionError(owner.locator("#child-entries").text_content()) from error
        # m3: detail state line must not leak raw JSON tool arguments.
        expect(owner.locator("#child-state")).not_to_contain_text('{"')
        # Open the outer child's agent tool details and verify syncHistory preserves open state.
        outer_run_id = outer.get_attribute("data-run")
        outer_tool = owner.locator("#child-entries details.tool").first
        expect(outer_tool).to_be_visible(timeout=15000)
        outer_tool.locator("summary").click()
        expect(outer_tool).to_have_attribute("open", "")
        syncs_before = outer_history_syncs.count(outer_run_id)
        # Code review 4(b): release nested child's own bash tool while outer child is live,
        # wait for nested child to finish before outer resumes, and verify no nested bash card leaked.
        owner.evaluate("""() => {
          window.__outerSeenTools = [];
          const el = document.getElementById("child-entries");
          const record = () => {
            for (const node of el.querySelectorAll("details.tool summary strong")) {
              window.__outerSeenTools.push(node.textContent);
            }
          };
          record();
          const obs = new MutationObserver(record);
          obs.observe(el, {childList: true, subtree: true, characterData: true});
          window.__stopOuterToolObserver = () => { record(); obs.disconnect(); return window.__outerSeenTools; };
        }""")
        nested_status = owner.locator("#child-tree .child-row", has=nested).locator(".tag").first
        nested_release.set()
        expect(nested_status).to_have_text("completed", timeout=15000)
        owner.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        seen_outer_tools = owner.evaluate("window.__stopOuterToolObserver()")
        assert "bash" not in seen_outer_tools, f"4(b): nested-child bash tool leaked into outer #child-entries: {seen_outer_tools!r}"
        expect(owner.locator("#child-entries details.tool summary strong", has_text="bash")).to_have_count(0)
        outer_resume_release.set()
        expect(owner.locator("#child-entries")).to_contain_text("First child transcript fixture", timeout=15000)
        expect(outer_tool.locator("summary span")).to_have_text("Done", timeout=15000)
        deadline = time.monotonic() + 10
        while outer_history_syncs.count(outer_run_id) <= syncs_before and time.monotonic() < deadline:
            owner.wait_for_timeout(50)
        assert outer_history_syncs.count(outer_run_id) > syncs_before, "expected child_run_history sync after resume"
        owner.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        assert outer_tool.evaluate("el => el.open"), "open tool <details> must survive syncHistory"
        owner.locator("#child-title").focus()
        assert owner.locator("#child-tree .child-row button bdi").count() >= 2
        toggle = owner.get_by_role("button", name="Nested runs under First child fixture")
        assert nested.evaluate("el => Boolean(el.closest('li').parentElement.closest('li'))"), owner.locator("#child-tree").inner_text()
        # N4: one tab stop for the tree; arrow keys move, close, and open branches.
        assert toggle.get_attribute("tabindex") == "-1", "the toggle must not be a tab stop"
        tab_to(owner, outer, backward=True)
        assert owner.locator("#child-tree button[data-select][tabindex='0']").count() == 1
        owner.keyboard.press("ArrowLeft")
        expect(nested).to_be_hidden()
        expect(toggle).to_have_attribute("aria-expanded", "false")
        expect(outer).to_be_focused()
        owner.keyboard.press("ArrowRight")
        expect(nested).to_be_visible()
        owner.keyboard.press("ArrowRight")
        expect(nested).to_be_focused()
        owner.keyboard.press("ArrowLeft")
        expect(outer).to_be_focused()
        owner.keyboard.press("ArrowDown")
        expect(nested).to_be_focused()
        owner.keyboard.press("Enter")
        expect(owner.locator("#child-title")).to_be_focused()
        expect(owner.locator("#child-entries")).to_contain_text("Nested child transcript fixture")
        expect(owner.locator("#child-state")).to_contain_text("1 tool")
        expect(owner.locator("#child-state")).not_to_contain_text("1 tools")
        expect(owner.locator("#child-entries")).not_to_contain_text("Start child fixture")
        expect(owner.get_by_role("button", name="Send follow-up")).to_be_hidden()
        owner.screenshot(path=artifacts / "08-child-tree-light.png")

        # Send one owner follow-up to the outer child; verify single send and focus return to #child-draft.
        outer.click()
        draft = owner.get_by_role("textbox", name="Follow-up to this child")
        expect(owner.locator("#child-send-scope")).to_have_text("Queues at the child’s next safe point.")
        draft.fill("Synthetic follow-up")
        owner.get_by_role("button", name="Send follow-up").click()
        expect(owner.locator("#child-send-status")).to_have_text("Follow-up queued for this child.")
        expect(draft).to_have_value("")
        expect(draft).to_be_focused()
        assert len(child_sends) == 1 and child_sends[0]["text"] == "Synthetic follow-up", child_sends

        # Returning to parent transcript keeps root transcript and composer intact with no extra root rejoin.
        owner.get_by_role("button", name="Parent transcript").click()
        expect(open_children).to_be_focused()
        expect(owner.locator("#access")).to_have_text("Live · owner")
        expect(root_draft).to_have_value("Unsent root draft")
        assert owner.locator("#entries .entry-text").all_text_contents() == entries_before
        assert len(root_joins) == joins_before, f"unexpected root rejoin: {root_joins!r}"
        assert observer_hellos and all(h.get("session_id") is None for h in observer_hellos), observer_hellos

        participant = connect()
        participant.locator(f'.session-select[data-session="{root}"]').click()
        participant.get_by_role("button", name="Join live work").click()
        expect(participant.locator("#access")).to_have_text("Live · participant", timeout=15000)
        participant.get_by_role("button", name="Child agents").click()
        participant.get_by_role("button", name="First child fixture", exact=True).click()
        expect(participant.locator("#child-send-scope")).to_contain_text("Participant · read-only")
        expect(participant.get_by_role("button", name="Send follow-up")).to_be_hidden()
        participant.get_by_role("button", name="Parent transcript").click()
        expect(participant.locator("#access")).to_have_text("Live · participant")
        expect(participant.get_by_role("button", name="Child agents")).to_be_focused()
        message = participant.get_by_role("textbox", name="Message")
        message.fill("Participant retained root writes")
        participant.get_by_role("button", name="Send", exact=True).click()
        expect(participant.locator("#entries")).to_contain_text("Participant retained root writes", timeout=15000)
        participant.close()

        observer = connect("observer")
        observer.locator(f'.session-select[data-session="{root}"]').click()
        observer.get_by_role("button", name="Child agents").click()
        observer.get_by_role("button", name="First child fixture", exact=True).click()
        observer.get_by_role("button", name="Nested child fixture", exact=True).click()
        expect(observer.locator("#child-send-scope")).to_contain_text("Observer · read-only")
        expect(observer.locator("#child-entries")).to_contain_text("Nested child transcript fixture")
        observer.close()

        # Re-open child view, release the outer child so its follow-up hits a bash tool approval:
        # child tool card says "Waiting for approval", and root #approval-panel stays the single place to decide.
        open_children.click()
        expect(outer).to_be_visible(timeout=15000)
        child_release.set()
        expect(owner.locator("#child-entries details.tool summary span").last).to_have_text(
            "Waiting for approval", timeout=15000
        )
        # m3: delegated approval cues on child row and Parent transcript button.
        expect(owner.locator("#child-tree .child-row", has=outer).locator(".tag").first).to_have_text(
            "waiting for approval", timeout=15000
        )
        expect(owner.locator("#child-back-root")).to_contain_text("Approvals (1)", timeout=15000)
        # M2: follow-up text appears live in #child-entries as a Child prompt, exactly once.
        expect(
            owner.locator("#child-entries li[data-kind='user'] .entry-text", has_text="Synthetic follow-up")
        ).to_have_count(1, timeout=15000)
        expect(owner.locator("#children").get_by_role("button", name="Approve once")).to_have_count(0)
        expect(owner.locator("#children").get_by_role("button", name="Deny")).to_have_count(0)
        owner.get_by_role("button", name="Parent transcript").click()
        cards = owner.locator("#approval-cards > li")
        expect(cards).to_have_count(1, timeout=15000)
        # The card shows no request time (serve sends none); delegated cards say so.
        expect(cards.locator(".meta")).to_have_text("Delegated")
        # Code review 4(a): root transcript #entries must not show the child's delegated bash tool card.
        expect(owner.locator("#entries details.tool summary strong", has_text="bash")).to_have_count(0)
        cards.get_by_role("button", name="Approve once").click()
        expect(owner.locator("#approval-status")).to_have_text("Approval recorded.", timeout=15000)
        expect(cards).to_have_count(0, timeout=15000)
        expect(owner.locator("#entries details.tool summary strong", has_text="bash")).to_have_count(0)
        open_children.click()
        expect(owner.locator("#child-back-root")).to_have_text("Parent transcript", timeout=15000)
        expect(owner.locator("#child-state")).to_contain_text("completed", timeout=15000)
        expect(owner.locator("#child-entries")).to_contain_text("Child follow-up done", timeout=15000)
        assert len(child_sends) == 1, f"child follow-up must be sent once, got {child_sends!r}"

        owner.set_viewport_size({"width": 390, "height": 820})
        owner.emulate_media(color_scheme="dark")
        # UX n2: reopening Child agents at 390 px starts on the tree with the last selected child marked.
        expect(owner.locator("#child-detail")).to_be_hidden()
        expect(outer).to_be_visible()
        expect(outer).to_have_attribute("aria-current", "true")
        outer.click()
        expect(owner.locator("#child-detail")).to_be_visible()
        assert owner.evaluate("document.documentElement.scrollWidth === innerWidth")
        owner.screenshot(path=artifacts / "09-child-detail-narrow-dark.png")
        # Leaving from detail and reopening at 390 px returns to the tree with the selection marked.
        owner.get_by_role("button", name="Parent transcript").click()
        open_children.click()
        expect(owner.locator("#child-detail")).to_be_hidden()
        expect(outer).to_be_visible(timeout=15000)
        expect(outer).to_have_attribute("aria-current", "true")
        outer.click()
        expect(owner.locator("#child-detail")).to_be_visible()
        owner.get_by_role("button", name="Child tree", exact=True).press("Enter")
        expect(outer).to_be_focused()
        expect(owner.locator("#child-detail")).to_be_hidden()

        # M1 + M2 (live text follow-up without leaving child view): grandchild finishes while another child is selected.
        owner.set_viewport_size({"width": 1160, "height": 760})
        owner.emulate_media(color_scheme="light")
        owner.get_by_role("button", name="Parent transcript").click()
        owner.get_by_role("button", name="New session").click()
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root_draft = owner.get_by_role("textbox", name="Message")
        root_draft.fill("SPAWN2 nested refresh")
        owner.get_by_role("button", name="Send", exact=True).click()
        expect(owner.get_by_text("Fixture reply: complete", exact=True)).to_have_count(1, timeout=15000)
        expect(owner.locator("#session-status")).to_have_text(ROOT_READY, timeout=15000)
        open_children.click()
        alpha = owner.get_by_role("button", name="Alpha worker", exact=True)
        beta = owner.get_by_role("button", name="Beta worker", exact=True)
        expect(alpha).to_be_visible(timeout=15000)
        expect(beta).to_be_visible(timeout=15000)
        # m4: parent running a nested agent shows a branch toggle before it is opened.
        expect(owner.locator("#child-tree .child-row", has=alpha).locator("button[data-toggle]")).to_be_visible(timeout=15000)
        # UX N3: the branch toggle must not make Alpha's row button narrower than its sibling Beta.
        alpha_box = alpha.bounding_box()
        beta_box = beta.bounding_box()
        assert alpha_box and beta_box and abs(alpha_box["width"] - beta_box["width"]) <= 1.0, (
            f"N3: has-children tag narrowed row button: alpha={alpha_box!r}, beta={beta_box!r}"
        )
        # Siblings are ordered deterministically by run number then run_id (ignoring started_at).
        rendered = owner.locator("#child-tree > li > .child-row button[data-select]").evaluate_all(
            "els => els.map(el => [el.dataset.run, el.textContent])"
        )
        expected_ids = sorted(listed_spawn2, key=run_sort_key)
        expected = [[rid, listed_spawn2[rid]["description"]] for rid in expected_ids]
        assert len(expected) == 2 and rendered == expected, (
            f"sibling order must follow run number (ignoring started_at): rendered={rendered!r}, expected={expected!r}"
        )
        alpha.click()
        gamma = owner.get_by_role("button", name="Gamma grandchild", exact=True)
        expect(gamma).to_be_visible(timeout=15000)
        gamma_status = owner.locator("#child-tree .child-row", has=gamma).locator(".tag").first
        expect(gamma_status).to_have_text("running", timeout=15000)
        beta.click()
        expect(owner.locator("#child-title")).to_have_text("Beta worker", timeout=15000)
        gamma_release.set()
        owner.get_by_role("button", name="Refresh child agents").click()
        expect(gamma_status).to_have_text("completed", timeout=15000)
        gamma.click()
        expect(owner.locator("#child-state")).to_contain_text("completed", timeout=15000)
        expect(owner.locator("#child-state")).to_contain_text("1 turn", timeout=15000)
        expect(owner.locator("#child-state")).not_to_contain_text("1 turns")
        expect(owner.locator("#child-state")).to_contain_text("Finished", timeout=15000)
        expect(owner.locator("#child-state")).not_to_contain_text("thinking")
        expect(owner.locator("#child-result")).to_contain_text("Gamma grandchild done", timeout=15000)
        expect(owner.locator("#child-replay-status")).to_have_text("Child finished · transcript complete", timeout=15000)
        beta.click()
        expect(owner.locator("#child-title")).to_have_text("Beta worker", timeout=15000)

        # M2 (pure live follow-up without leaving child view) + m5 (finished notice & hidden composer).
        beta_draft = owner.get_by_role("textbox", name="Follow-up to this child")
        beta_draft.fill("FOLLOWUP live prompt check")
        owner.get_by_role("button", name="Send follow-up").click()
        expect(owner.locator("#child-send-status")).to_have_text("Follow-up queued for this child.", timeout=15000)
        beta_release.set()
        expect(owner.locator("#child-entries")).to_contain_text(
            "Follow-up received: FOLLOWUP live prompt check", timeout=15000
        )
        expect(
            owner.locator("#child-entries li[data-kind='user'] .entry-text", has_text="FOLLOWUP live prompt check")
        ).to_have_count(1, timeout=15000)
        expect(owner.locator("#child-state")).to_contain_text("completed", timeout=15000)
        expect(owner.locator("#child-send-status")).to_have_text("Follow-up delivered.", timeout=15000)
        expect(owner.locator("#child-send-scope")).to_have_text("", timeout=15000)
        expect(owner.locator("#child-compose")).to_be_hidden(timeout=15000)
        expect(owner.locator("#child-replay-status")).to_have_text("Child finished · transcript complete", timeout=15000)

        # M3: failed child displays terminal_error.message and drops current_step for terminal runs.
        owner.get_by_role("button", name="Parent transcript").click()
        owner.get_by_role("button", name="New session").click()
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root_draft = owner.get_by_role("textbox", name="Message")
        root_draft.fill("SPAWNFAIL terminal error")
        owner.get_by_role("button", name="Send", exact=True).click()
        expect(owner.locator("#entries")).to_contain_text("Fixture reply: complete", timeout=15000)
        expect(owner.locator("#session-status")).to_have_text(ROOT_READY, timeout=15000)
        open_children.click()
        failing = owner.get_by_role("button", name="Failing child", exact=True)
        expect(failing).to_be_visible(timeout=15000)
        failing_tag = owner.locator("#child-tree .child-row", has=failing).locator(".tag").first
        expect(failing_tag).to_have_text("failed", timeout=15000)
        expect(failing_tag).to_have_class("tag child-failed")
        failing.click()
        expect(owner.locator("#child-detail header")).to_contain_text("backend_error", timeout=15000)
        expect(owner.locator("#child-error")).to_be_visible()
        # UX N4: failed status tag uses the danger token tone.
        fail_color = failing_tag.evaluate("el => getComputedStyle(el).color")
        err_color = owner.locator("#child-error").evaluate("el => getComputedStyle(el).color")
        assert fail_color == err_color, f"N4: failed tag color {fail_color!r} != error danger color {err_color!r}"
        expect(owner.locator("#child-state")).not_to_contain_text("thinking")
        expect(owner.locator("#child-replay-status")).to_have_text("Child finished · transcript complete", timeout=15000)
        finishing = owner.get_by_role("button", name="Finishing child", exact=True)
        expect(finishing).to_be_visible(timeout=15000)
        finishing_tag = owner.locator("#child-tree .child-row", has=finishing).locator(".tag").first
        assert finishing_tag.evaluate("el => getComputedStyle(el).color") != fail_color
        finishing.click()
        expect(owner.locator("#child-state")).to_contain_text("completed", timeout=15000)
        expect(owner.locator("#child-state")).to_contain_text("1 turn", timeout=15000)
        expect(owner.locator("#child-state")).to_contain_text("Finished", timeout=15000)
        expect(owner.locator("#child-state")).not_to_contain_text("thinking")
        expect(owner.locator("#child-entries")).to_contain_text("Finishing child done", timeout=15000)
        expect(owner.locator("#child-replay-status")).to_have_text("Child finished · transcript complete", timeout=15000)

        assert not page_errors, f"unexpected pageerror in children view: {page_errors!r}"
    print("children smoke: nested tree, keyboard navigation, root isolation, single follow-up, delegated approval and narrow dark passed")


def _seed_followup_sessions(zeta_home: Path, user_home: Path) -> str:
    from zeta.core.session import SessionManager
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        ToolCall,
        ToolResult,
        ToolUseContent,
        with_message_origin,
    )

    manager = SessionManager(zeta_home, user_home=user_home)
    followup_project = manager.project_registry.create_project(
        "Followup project", "Preselect inbox project fixture",
    )

    # B2: partial group right at the 256-entry eviction boundary.
    partial = manager.create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="Partial group fixture",
    )
    for i in range(10):
        partial.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent(f"pg user {i:03d}")]), MessageOrigin.USER))
        partial.store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"pg assistant {i:03d}")]))
    partial.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("pg user 010")]), MessageOrigin.USER))
    partial.store.append_message(Message(MessageRole.ASSISTANT, [
        TextContent("partial group part A"),
        ToolUseContent(ToolCall(id="pg_split_1", name="bash", arguments={"command": "true"})),
        TextContent("partial group part B"),
    ]))
    for i in range(11, 138):
        partial.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent(f"pg user {i:03d}")]), MessageOrigin.USER))
        partial.store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"pg assistant {i:03d}")]))
    partial.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("pg user 138")]), MessageOrigin.USER))
    partial.store.close()

    # B3 (M4/M5): tool_use on earlier stored page, tool_result on newest stored page (limit=48).
    split = manager.create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="Split tool fixture",
    )
    split.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("run split bash")]), MessageOrigin.USER))
    split.store.append_message(Message(MessageRole.ASSISTANT, [
        ToolUseContent(ToolCall(id="split_call_1", name="bash", arguments={"command": "echo split"})),
    ]))
    split.store.append_message(Message(
        MessageRole.TOOL_RESULT, [], tool_result=ToolResult(tool_call_id="split_call_1", content="split output", is_error=False),
    ))
    split.store.append_message(Message(MessageRole.ASSISTANT, [TextContent("after split tool")]))
    for i in range(23):
        split.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent(f"split u {i:02d}")]), MessageOrigin.USER))
        split.store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"split a {i:02d}")]))
    split.store.close()

    # M4/M5 live boundary: real 1 MiB session_history page split so tool_use is just before next_before
    # and tool_result is the first row of the newest live page.
    live_split = manager.create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="Live split tool fixture",
    )
    live_split.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("run live split bash")]), MessageOrigin.USER))
    live_split.store.append_message(Message(MessageRole.ASSISTANT, [
        TextContent("call prefix A " + ("x" * 7900)),
        TextContent("call prefix B " + ("x" * 7900)),
        TextContent("call prefix C " + ("x" * 7900)),
        ToolUseContent(ToolCall(id="live_split_1", name="bash", arguments={"command": "echo live-split"})),
    ]))
    live_split.store.append_message(Message(
        MessageRole.TOOL_RESULT, [], tool_result=ToolResult(tool_call_id="live_split_1", content="live split output", is_error=False),
    ))
    live_split.store.append_message(Message(MessageRole.ASSISTANT, [TextContent("after live split tool")]))
    pad = "p" * 7900
    for i in range(64):
        live_split.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent(f"ls u {i:02d} {pad}")]), MessageOrigin.USER))
        live_split.store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"ls a {i:02d} {pad}")]))
    live_split.store.close()

    in_use_running = manager.create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="In-use running tool fixture",
    )
    in_use_running.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("run in-use bash")]), MessageOrigin.USER))
    in_use_running.store.append_message(Message(MessageRole.ASSISTANT, [
        ToolUseContent(ToolCall(id="in_use_call_1", name="bash", arguments={"command": "echo still-running"})),
    ]))
    in_use_running.store.close()

    decoy = manager.create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False,
        project_id=followup_project.project_id, name="Followup decoy",
    )
    decoy.store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("decoy msg")]), MessageOrigin.USER))
    decoy.store.close()
    return followup_project.project_id


def check_followups(browser, base, tokens, home, release, artifacts):
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    from playwright.sync_api import expect

    release.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        followup_project_id = pool.submit(_seed_followup_sessions, home / "zeta", home).result(timeout=15)

    top_entry_js = """() => {
      const sc = document.getElementById('transcript-scroll');
      const sr = sc.getBoundingClientRect();
      for (const li of document.querySelectorAll('#entries > li')) {
        if (li.getBoundingClientRect().bottom > sr.top + 2) return li.querySelector('.entry-text')?.textContent ?? '';
      }
      return '';
    }"""

    def expect_top(page, target, message, timeout=15000):
        # Bounded wait on the restored anchor; the failure names the entry that is at the top instead.
        try:
            page.wait_for_function(f"(t) => ({top_entry_js})() === t", arg=target, timeout=timeout)
        except PlaywrightTimeoutError:
            raise AssertionError(f"{message}: expected {target!r}, got {page.evaluate(top_entry_js)!r}") from None

    def connect(ctx):
        page = ctx.new_page()
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        return page

    # --- Part A: 390x844 phone layout, M1, M2, m1, m2, m4, m5, n6 ---
    with browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark") as ctx:
        page = connect(ctx)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        # n-D: new empty live session with no older/newer pages says "No messages yet."
        expect(page.locator("#transcript-empty")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript-empty")).to_have_text("No messages yet.", timeout=15000)
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Phone layout check")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.locator("#entries")).to_contain_text("Fixture reply: complete", timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "A: horizontal overflow at 390x844"

        scroll_box = page.locator("#transcript-scroll").bounding_box()
        composer_box = page.locator("#composer").bounding_box()
        assert scroll_box and scroll_box["height"] >= 844 * 0.55, (
            f"A: transcript scroll area must be >= 55% of 844px, got {scroll_box!r}"
        )
        assert composer_box and composer_box["y"] >= 0 and composer_box["y"] + composer_box["height"] <= 844.5, (
            f"A: composer must stay in view at 390x844, got {composer_box!r}"
        )
        draft_font = page.locator("#draft").evaluate("el => parseFloat(getComputedStyle(el).fontSize)")
        assert draft_font >= 16.0, f"A: #draft font size must be >= 16px, got {draft_font}"
        for sel in ("#back-sessions", "#head-toggle", "#open-approvals", "#open-inbox", "#open-children", "#send"):
            box = page.locator(sel).bounding_box()
            assert box and box["width"] >= 44 and box["height"] >= 44, f"A: {sel} target < 44x44: {box!r}"

        # m5: phone draft auto-grows up to its max-height and shrinks back when cleared.
        empty_draft_h = page.locator("#draft").bounding_box()["height"]
        draft.fill("\n".join(f"draft line {i}" for i in range(10)))
        grown_draft_h = page.locator("#draft").bounding_box()["height"]
        assert grown_draft_h > empty_draft_h + 20 and grown_draft_h <= 844 * 0.18 + 4, (
            f"m5: expected #draft to auto-grow up to 18dvh, empty={empty_draft_h}, grown={grown_draft_h}"
        )
        draft.fill("")
        shrunk_draft_h = page.locator("#draft").bounding_box()["height"]
        assert shrunk_draft_h <= empty_draft_h + 2, f"m5: #draft did not shrink back: {shrunk_draft_h} vs {empty_draft_h}"

        # m2: narrow approval status names the Approvals button, not "Pending approvals above".
        draft.fill("Fixture approval")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.locator("#open-approvals")).to_have_text("Approvals (1)", timeout=15000)
        expect(page.locator("#session-status")).to_contain_text("tap Approvals to review", timeout=15000)
        expect(page.locator("#session-status")).not_to_contain_text("Pending approvals above")
        # n-A: Child agents "Parent transcript · Approvals (1)" opens approvals panel directly with focus inside.
        page.locator("#open-children").click()
        expect(page.locator("#children")).to_be_visible(timeout=15000)
        child_back = page.locator("#child-back-root")
        expect(child_back).to_have_text("Parent transcript · Approvals (1)", timeout=15000)
        expect(child_back).to_have_attribute("data-pending", "true")
        child_back.click()
        expect(page.locator("#children")).to_be_hidden(timeout=15000)
        expect(page.locator("#approval-panel")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript-scroll")).to_be_hidden(timeout=15000)
        expect(page.locator("#approval-cards").get_by_role("button", name="Approve once")).to_be_focused(timeout=15000)
        page.locator("#close-approvals").click()
        expect(page.locator("#transcript-scroll")).to_be_visible(timeout=15000)
        expect(page.locator("#open-approvals")).to_be_focused(timeout=15000)
        page.locator("#open-approvals").click()
        expect(page.locator("#approval-panel")).to_be_visible()
        page.get_by_role("button", name="Deny", exact=True).click()
        expect(page.locator("#transcript-scroll")).to_be_visible(timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)

        # Approvals panel opens as a dedicated panel and returns focus to #open-approvals.
        open_approvals = page.locator("#open-approvals")
        open_approvals.click()
        expect(page.locator("#approval-panel")).to_be_visible()
        expect(page.locator("#transcript-scroll")).to_be_hidden()
        page.locator("#close-approvals").click()
        expect(page.locator("#transcript-scroll")).to_be_visible()
        expect(open_approvals).to_be_focused()

        # Inbox panel opens as a dedicated panel and returns focus to #open-inbox.
        open_inbox = page.locator("#open-inbox")
        open_inbox.click()
        expect(page.locator("#project-inbox")).to_be_visible()
        expect(page.locator("#transcript-scroll")).to_be_hidden()
        page.locator("#close-inbox").click()
        expect(page.locator("#transcript-scroll")).to_be_visible()
        expect(open_inbox).to_be_focused()

        # Child agents panel opens as a dedicated panel and returns focus to #open-children.
        open_children = page.locator("#open-children")
        open_children.click()
        expect(page.locator("#children")).to_be_visible()
        expect(page.locator("#transcript-scroll")).to_be_hidden()
        expect(page.locator("#child-back-root")).to_have_text("Parent transcript")
        expect(page.locator("#child-back-root")).to_have_attribute("data-pending", "false")
        page.locator("#child-back-root").click()
        expect(page.locator("#transcript-scroll")).to_be_visible()
        expect(page.locator("#approval-panel")).to_be_hidden()
        expect(open_children).to_be_focused()

        # Collapsible header details reveal session-meta and transcript-nav on demand, with no overflow (m1).
        expect(page.locator("#session-meta")).to_be_hidden()
        page.locator("#head-toggle").click()
        expect(page.locator("#session-meta")).to_be_visible()
        expect(page.locator("#transcript-nav")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "m1: horizontal overflow with More open at 390"
        children_clip = page.locator("#open-children").evaluate(
            "el => ({sw: el.scrollWidth, cw: el.clientWidth, right: el.getBoundingClientRect().right})"
        )
        assert children_clip["sw"] <= children_clip["cw"] + 1 and children_clip["right"] <= 390.5, (
            f"m1: Child agents clipped with More open at 390: {children_clip!r}"
        )
        page.screenshot(path=artifacts / "10b-phone-390-more-open-dark.png")
        page.locator("#head-toggle").click()
        expect(page.locator("#session-meta")).to_be_hidden()
        page.screenshot(path=artifacts / "10-phone-390-dark.png")

        # M2 + m1 on stored long transcript: Earlier messages visible at top without opening More, no overflow, pages Older.
        page.locator("#back-sessions").click()
        page.get_by_role("button", name="Partial group fixture").click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "m1: horizontal overflow on stored session at 390"
        stored_clip = page.locator("#open-children").evaluate(
            "el => ({sw: el.scrollWidth, cw: el.clientWidth, right: el.getBoundingClientRect().right})"
        )
        assert stored_clip["sw"] <= stored_clip["cw"] + 1 and stored_clip["right"] <= 390.5, (
            f"m1: Child agents clipped on stored session at 390: {stored_clip!r}"
        )
        expect(page.locator("#session-meta")).to_be_hidden()
        page.evaluate("document.getElementById('transcript-scroll').scrollTop = 0")
        page.wait_for_function("() => document.getElementById('transcript-scroll').scrollTop === 0", timeout=5000)
        earlier_btn = page.get_by_role("button", name="Earlier messages")
        expect(earlier_btn).to_be_visible(timeout=5000)
        earlier_box = earlier_btn.bounding_box()
        assert earlier_box and earlier_box["y"] >= 0 and earlier_box["height"] >= 44, (
            f"M2: Earlier messages control missing or <44px at top of long transcript: {earlier_box!r}"
        )
        page.screenshot(path=artifacts / "10c-phone-390-long-top-dark.png")
        # n-B: activating Earlier messages moves focus to #transcript-scroll (not left on off-screen button).
        earlier_btn.focus()
        earlier_btn.press("Enter")
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(earlier_btn).to_be_visible(timeout=5000)
        expect(page.locator("#transcript-scroll")).to_be_focused(timeout=5000)
        page.locator("#latest").click()
        expect(page.locator("#history-position")).to_have_text("Newest page", timeout=15000)

        # M1: phone reading position saved across <- Sessions -> another session -> back.
        phone_target = "pg user 125"
        expect(page.get_by_text(phone_target, exact=True)).to_be_visible(timeout=15000)
        page.evaluate("""(txt) => {
          const sc = document.getElementById('transcript-scroll');
          const el = [...document.querySelectorAll('#entries > li')].find(li => li.innerText.includes(txt));
          sc.scrollTop = el.offsetTop - sc.offsetTop;
        }""", phone_target)
        page.wait_for_function(f"(t) => ({top_entry_js})() === t", arg=phone_target, timeout=5000)
        page.locator("#back-sessions").click()
        page.get_by_role("button", name="Followup decoy").click()
        expect(page.locator("#session-title")).to_have_text("Followup decoy", timeout=15000)
        # m4: opening Inbox from a session in a project preselects that project.
        page.locator("#open-inbox").click()
        expect(page.locator("#inbox-project")).to_have_value(followup_project_id, timeout=15000)
        page.locator("#close-inbox").click()
        page.locator("#back-sessions").click()
        page.get_by_role("button", name="Partial group fixture").click()
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        expect_top(page, phone_target, "M1: phone reading position not restored across session switch")

        # n6: Disconnect and reconnect keeps reading position for the same session.
        page.locator("#back-sessions").click()
        page.get_by_role("button", name="Disconnect").click()
        expect(page.locator("#connection")).to_have_text("Offline", timeout=15000)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.get_by_role("button", name="Partial group fixture").click()
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        expect_top(page, phone_target, "n6: reading position not kept after Disconnect/reconnect")

        # BLOCKER (item 1): hiding Earlier messages at the start of history moves focus to #transcript-scroll, never BODY.
        page.locator("#back-sessions").click()
        page.get_by_role("button", name="Split tool fixture", exact=True).click()
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        page.evaluate("document.getElementById('transcript-scroll').scrollTop = 0")
        page.wait_for_function("() => document.getElementById('transcript-scroll').scrollTop === 0", timeout=5000)
        earlier_btn = page.get_by_role("button", name="Earlier messages")
        expect(earlier_btn).to_be_visible(timeout=5000)
        earlier_btn.focus()
        earlier_btn.press("Enter")
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(earlier_btn).to_be_hidden(timeout=5000)
        active_info = page.evaluate("() => ({id: document.activeElement?.id ?? '', tag: document.activeElement?.tagName ?? ''})")
        assert active_info["id"] == "transcript-scroll" and active_info["tag"] != "BODY", (
            f"item 1: activeElement after last Earlier page must be #transcript-scroll, not BODY: {active_info!r}"
        )
        expect(page.locator("#transcript-scroll")).to_be_focused(timeout=5000)
    retire_resident_sessions(base, tokens)

    # --- M3: landscape phone 844x390 with touch emulation + 844x200 keyboard ---
    with browser.new_context(
        viewport={"width": 844, "height": 390}, has_touch=True, is_mobile=True, color_scheme="dark",
    ) as ctx:
        page = connect(ctx)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        # n-D: new empty live session with no older/newer pages says "No messages yet."
        expect(page.locator("#transcript-empty")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript-empty")).to_have_text("No messages yet.", timeout=15000)
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Landscape phone layout check")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.locator("#entries")).to_contain_text("Fixture reply: complete", timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "M3: horizontal overflow at 844x390"
        land_scroll = page.locator("#transcript-scroll").bounding_box()
        land_composer = page.locator("#composer").bounding_box()
        land_send = page.locator("#send").bounding_box()
        assert land_scroll and land_scroll["height"] >= 390 * 0.50, (
            f"M3: landscape transcript must be >= 50% of 390px, got {land_scroll!r}"
        )
        assert land_composer and land_composer["y"] >= 0 and land_composer["y"] + land_composer["height"] <= 390.5, (
            f"M3: landscape composer off screen at 844x390: {land_composer!r}"
        )
        assert land_send and land_send["y"] >= 0 and land_send["y"] + land_send["height"] <= 390.5, (
            f"M3: landscape Send off screen at 844x390: {land_send!r}"
        )
        # n-C: More aligns with Approvals/Inbox/Child agents, and draft focus ring fits inside 390px height.
        more_box = page.locator("#head-toggle").bounding_box()
        assert more_box is not None, "n-C: #head-toggle missing bounding box at 844x390"
        for sel in ("#open-approvals", "#open-inbox", "#open-children"):
            btn_box = page.locator(sel).bounding_box()
            assert btn_box is not None and abs(more_box["y"] - btn_box["y"]) <= 0.5, (
                f"n-C: #head-toggle top {more_box['y']} misaligned with {sel} top {btn_box['y'] if btn_box else None}"
            )
        draft_box = page.locator("#draft").bounding_box()
        assert draft_box and draft_box["y"] + draft_box["height"] + 5.0 <= 390.0, (
            f"n-C: #draft focus ring clipped at 844x390: {draft_box!r}"
        )
        page.screenshot(path=artifacts / "11-landscape-844x390-dark.png")

        # Simulate on-screen keyboard in landscape (844x200) with focused draft.
        draft.focus()
        draft.fill("Typed with landscape keyboard")
        page.set_viewport_size({"width": 844, "height": 200})
        page.wait_for_function("() => innerHeight === 200", timeout=5000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "M3: horizontal overflow at 844x200"
        kbd_composer = page.locator("#composer").bounding_box()
        kbd_send = page.locator("#send").bounding_box()
        assert kbd_composer and kbd_composer["y"] >= 0 and kbd_composer["y"] + kbd_composer["height"] <= 200.5, (
            f"M3: composer off screen at 844x200: {kbd_composer!r}"
        )
        assert kbd_send and kbd_send["y"] >= 0 and kbd_send["y"] + kbd_send["height"] <= 200.5, (
            f"M3: Send off screen at 844x200: {kbd_send!r}"
        )
        page.screenshot(path=artifacts / "12-landscape-kbd-844x200-dark.png")
    retire_resident_sessions(base, tokens)

    # --- m-A: short desktop/fine-pointer window (844x390 without touch emulation) pins composer in view ---
    with browser.new_context(viewport={"width": 844, "height": 390}, color_scheme="dark") as ctx:
        page = connect(ctx)
        assert not page.evaluate("matchMedia('(pointer: coarse)').matches"), "m-A: expected fine pointer context"
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "m-A: horizontal overflow at 844x390 fine"
        fine_send = page.locator("#send").bounding_box()
        assert fine_send and fine_send["y"] >= 0 and fine_send["y"] + fine_send["height"] <= 390.5, (
            f"m-A: #send must be inside 844x390 viewport without touch emulation, got {fine_send!r}"
        )
        fine_composer = page.locator("#composer").bounding_box()
        assert fine_composer and fine_composer["y"] >= 0 and fine_composer["y"] + fine_composer["height"] <= 390.5, (
            f"m-A: #composer must be inside 844x390 viewport without touch emulation, got {fine_composer!r}"
        )
        fine_more = page.locator("#head-toggle").bounding_box()
        assert fine_more is not None, "m-A/n-C: #head-toggle missing at 844x390 fine"
        for sel in ("#open-approvals", "#open-inbox", "#open-children"):
            btn_box = page.locator(sel).bounding_box()
            assert btn_box is not None and abs(fine_more["y"] - btn_box["y"]) <= 0.5, (
                f"m-A/n-C: #head-toggle top {fine_more['y']} misaligned with {sel} top {btn_box['y'] if btn_box else None}"
            )
        fine_draft = page.locator("#draft").bounding_box()
        assert fine_draft and fine_draft["y"] + fine_draft["height"] + 5.0 <= 390.0, (
            f"m-A/n-C: #draft focus ring clipped at 844x390 fine: {fine_draft!r}"
        )
    retire_resident_sessions(base, tokens)

    # --- B1: settledWithoutResult cleared after turn end / eviction (bounded cap, no fixed sleeps) ---
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()
        b1_state = {"record": False, "turn2_started": False, "extra_history": []}

        def route_b1(client):
            upstream = client.connect_to_server()
            h_ids = set()

            def req(raw):
                frame = json.loads(raw)
                method = frame.get("method")
                if method == "send" and "Turn after stop" in str(frame.get("params", {}).get("text", "")):
                    b1_state["turn2_started"] = True
                if method == "session_history":
                    if b1_state["record"]:
                        b1_state["extra_history"].append(frame["params"])
                    h_ids.add(frame["id"])
                upstream.send(raw)

            def resp(raw):
                frame = json.loads(raw)
                if (
                    b1_state["turn2_started"]
                    and not b1_state["record"]
                    and frame.get("method") == "event"
                    and frame.get("params", {}).get("event") == "assistant_message"
                ):
                    b1_state["record"] = True
                if frame.get("id") in h_ids and "result" in frame:
                    h_ids.discard(frame["id"])
                    frame["result"]["messages"] = [m for m in frame["result"].get("messages", []) if not m.get("tool_result")]
                    client.send(json.dumps(frame))
                    return
                client.send(raw)

            client.on_message(req)
            upstream.on_message(resp)

        page.route_web_socket("**/web/socket", route_b1)
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        # n-D: new empty live session with no older/newer pages says "No messages yet."
        expect(page.locator("#transcript-empty")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript-empty")).to_have_text("No messages yet.", timeout=15000)
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("TOOLCALL stop b1")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.locator("#session-status")).to_have_text("Tool running", timeout=15000)
        page.locator("#stop").click()
        expect(page.locator("#session-status")).to_have_text("Turn stopped.", timeout=15000)
        draft.fill("Turn after stop")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_text("Fixture reply: complete", exact=True)).to_have_count(1, timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        # Flush the session WebSocket with a follow-up turn so any session_history sent on turn 2 end arrives before asserting.
        draft.fill("Turn 3 flush")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_text("Fixture reply: complete", exact=True)).to_have_count(2, timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        assert b1_state["record"], "B1: turn 2 assistant_message signal was never observed"
        assert len(b1_state["extra_history"]) == 0, (
            f"B1: extra session_history reads after stop turn end: {b1_state['extra_history']!r}"
        )
        # Verify settledWithoutResult stays at or under its 256-entry cap.
        cap_check = page.evaluate("""async () => {
          const {projection} = await import("/web/replay.js");
          const p = projection();
          for (let i = 0; i < 320; i++) {
            p.event({event: "tool_start", tool_call: {id: `cap_${i}`, name: "bash", arguments: {}}});
            p.event({event: "turn_aborted"});
          }
          const ids = p.unreconciledToolIds();
          const entriesSize = p.entries.size;
          p.reconcileTools([], {clearIds: ids});
          return {
            idsLen: ids.length,
            entriesSize,
            hasOldest: ids.includes("cap_0"),
            hasNewest: ids.includes("cap_319"),
            afterClear: p.unreconciledToolIds().length,
          };
        }""")
        assert cap_check["idsLen"] <= 256 and cap_check["entriesSize"] <= 256, f"B1 cap exceeded: {cap_check!r}"
        assert not cap_check["hasOldest"] and cap_check["hasNewest"] and cap_check["afterClear"] == 0, (
            f"B1 cap eviction/clear failed: {cap_check!r}"
        )
    retire_resident_sessions(base, tokens)

    # --- B2: first live Older page with partial group at 256-entry boundary (no gap, no duplicate) ---
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = connect(ctx)
        page.get_by_role("button", name="Partial group fixture").click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        page.get_by_role("button", name="Resume session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        newest_texts = page.locator("#entries > li .entry-text").all_text_contents()
        page.locator("#older").click()
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(page.get_by_text("partial group part A", exact=True)).to_be_visible(timeout=15000)
        older_texts = page.locator("#entries > li .entry-text").all_text_contents()
        combined = older_texts + newest_texts
        assert "partial group part A" in combined, f"B2: partial group part A skipped (older tail={older_texts[-3:]!r})"
        assert combined.count("partial group part B") == 1, f"B2: partial group part B duplicated: {combined.count('partial group part B')}"
        # Also verify first live Older still works after a live turn advances history_validator.end.
        page.locator("#latest").click()
        expect(page.locator("#history-position")).not_to_contain_text("History ·", timeout=15000)
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Live turn before Older")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.locator("#entries")).to_contain_text("Fixture reply: complete", timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        page.locator("#older").click()
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
    retire_resident_sessions(base, tokens, keep_names=("Partial group fixture",))

    # --- B3 (M4/M5): split tool resolves name on FIRST OPEN with real serve rows; older page never says Running ---
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()
        stored_reads = []
        mark_in_use = {"on": False}

        def route_b3(client):
            upstream = client.connect_to_server()
            list_ids = set()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == "session_history_read":
                    stored_reads.append(frame.get("params", {}))
                if frame.get("method") == "list_sessions":
                    list_ids.add(frame["id"])
                upstream.send(raw)

            def resp(raw):
                frame = json.loads(raw)
                if frame.get("id") in list_ids and "result" in frame:
                    list_ids.discard(frame["id"])
                    if mark_in_use["on"]:
                        for row in frame["result"].get("sessions", []):
                            if row.get("name") == "In-use running tool fixture":
                                row["in_use"] = True
                                row["owner_pid"] = 99999
                                row["resident"] = False
                        client.send(json.dumps(frame))
                        return
                client.send(raw)

            client.on_message(req)
            upstream.on_message(resp)

        page.route_web_socket("**/web/socket", route_b3)
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)

        # 7b: stored page with next_cursor != null and no leading unnamed tool makes no name read (workspace.js:371).
        reads_before = len(stored_reads)
        page.get_by_role("button", name="Live split tool fixture", exact=True).click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        expect(page.locator("#older")).to_be_enabled(timeout=15000)
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        plain_reads = stored_reads[reads_before:]
        assert len(plain_reads) == 1, (
            f"7b: stored page with no leading unnamed tool must make 1 page read and no name read, got {plain_reads!r}"
        )

        reads_before = len(stored_reads)
        page.get_by_role("button", name="Split tool fixture", exact=True).click()
        expect(page.locator("#entries details.tool")).to_have_count(1, timeout=15000)
        # M4: real serve stored rows carry no tool_name; first open still resolves "bash".
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash", timeout=15000)
        expect(page.locator("#entries details.tool summary span").first).to_have_text("Done")
        # The name costs one bounded read before the page start, once per page load and never per paint.
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        split_reads = stored_reads[reads_before:]
        assert len(split_reads) == 2 and split_reads[1].get("limit", 0) <= 48, (
            f"M4: expected the page read plus one bounded name read, got {split_reads!r}"
        )
        # M5: stored older page shows "Result on newer page", never "Running".
        page.locator("#older").click()
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        assert len(stored_reads) - reads_before == 3, (
            f"M4: Older page with no orphan result must not read again: {stored_reads[reads_before:]!r}"
        )
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash")
        expect(page.locator("#entries details.tool summary span").first).to_have_text("Result on newer page")
        page.locator("#newer").click()
        expect(page.locator("#history-position")).to_have_text("Newest page", timeout=15000)
        expect(page.get_by_text("after split tool", exact=True)).to_be_visible(timeout=15000)
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash")

        # 7a: stored snapshot of an in-use session (other process) keeps running tool card "Running", not "Done".
        mark_in_use["on"] = True
        page.get_by_role("button", name="Refresh", exact=True).click()
        in_use_row = page.locator("#rows .session", has_text="In-use running tool fixture")
        expect(in_use_row).to_contain_text("Other process", timeout=15000)
        page.get_by_role("button", name="In-use running tool fixture", exact=True).click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        expect(page.locator("#session-status")).to_contain_text("Owned by another process", timeout=15000)
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash", timeout=15000)
        expect(page.locator("#entries details.tool summary span").first).to_have_text("Running", timeout=15000)
        mark_in_use["on"] = False
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(in_use_row).to_contain_text("Stored", timeout=15000)
        expect(page.locator("#entries details.tool summary span").first).to_have_text("Done", timeout=15000)

    # M4/M5 on a live session (real 1 MiB session_history boundary, fresh context with empty toolNames cache).
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = connect(ctx)
        page.get_by_role("button", name="Live split tool fixture", exact=True).click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        page.get_by_role("button", name="Resume session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = connect(ctx)
        page.get_by_role("button", name="Live split tool fixture", exact=True).click()
        take_explicitly(page)
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#entries details.tool")).to_have_count(1, timeout=15000)
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash", timeout=15000)
        expect(page.locator("#entries details.tool summary span").first).to_have_text("Done")
        page.locator("#older").click()
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash")
        expect(page.locator("#entries details.tool summary span").first).to_have_text("Result on newer page")

    # --- B4: stable reading anchor key + drop saved position on close/catalog deletion ---
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()
        shift_live = {"on": False}
        drop_from_catalog = {"name": None}

        def route_b4(client):
            upstream = client.connect_to_server()
            join_ids = set()
            list_ids = set()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == "session_history_and_subscribe":
                    join_ids.add(frame["id"])
                if frame.get("method") == "list_sessions" and drop_from_catalog["name"]:
                    list_ids.add(frame["id"])
                upstream.send(raw)

            def resp(raw):
                frame = json.loads(raw)
                fid = frame.get("id")
                if fid in join_ids and "result" in frame and shift_live["on"]:
                    join_ids.discard(fid)
                    frame["result"]["messages"] = frame["result"]["messages"][4:]
                    client.send(json.dumps(frame))
                    return
                if fid in list_ids and "result" in frame and drop_from_catalog["name"]:
                    list_ids.discard(fid)
                    frame["result"]["sessions"] = [
                        row for row in frame["result"].get("sessions", [])
                        if row.get("name") != drop_from_catalog["name"]
                    ]
                    frame["result"]["next_offset"] = None
                    client.send(json.dumps(frame))
                    return
                client.send(raw)

            client.on_message(req)
            upstream.on_message(resp)

        page.route_web_socket("**/web/socket", route_b4)
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.get_by_role("button", name="Partial group fixture").click()
        expect(page.locator("#access")).to_have_text(
            re.compile(r"^(Live · owner|Live · read-only|Stored · read-only)$"), timeout=15000,
        )
        if page.locator("#access").inner_text() == "Stored · read-only":
            page.get_by_role("button", name="Resume session").click()
        elif page.locator("#access").inner_text() == "Live · read-only":
            take_explicitly(page)
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        target_text = "pg user 050"
        page.evaluate("""(txt) => {
          const sc = document.getElementById('transcript-scroll');
          const el = [...document.querySelectorAll('#entries > li')].find(li => li.innerText.includes(txt));
          sc.scrollTop = el.offsetTop - sc.offsetTop;
        }""", target_text)
        page.wait_for_function(f"(target) => ({top_entry_js})() === target", arg=target_text, timeout=5000)
        page.get_by_role("button", name="Followup decoy").click()
        expect(page.locator("#session-title")).to_have_text("Followup decoy", timeout=15000)
        shift_live["on"] = True
        page.get_by_role("button", name="Partial group fixture").click()
        expect(page.locator("#access")).to_have_text(
            re.compile(r"^(Live · owner|Live · read-only|Stored · read-only)$"), timeout=15000,
        )
        if page.locator("#access").inner_text() == "Stored · read-only":
            page.get_by_role("button", name="Resume session").click()
        elif page.locator("#access").inner_text() == "Live · read-only":
            take_explicitly(page)
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        # "Live · owner" can show before the rejoin draws the entries: wait for the restore, then assert.
        expect_top(page, target_text, "B4: stable anchor not kept after shifted rejoin")

        # Drop saved position when a session disappears from the complete catalog.
        shift_live["on"] = False
        page.get_by_role("button", name="Split tool fixture", exact=True).click()
        expect(page.get_by_text("after split tool", exact=True)).to_be_visible(timeout=15000)
        expect(page.locator("#older")).to_be_enabled(timeout=15000)
        page.evaluate("document.getElementById('transcript-scroll').scrollTop = 0")
        page.wait_for_function("() => document.getElementById('transcript-scroll').scrollTop === 0", timeout=5000)
        page.get_by_role("button", name="Followup decoy").click()
        expect(page.locator("#session-title")).to_have_text("Followup decoy", timeout=15000)
        expect(page.get_by_text("decoy msg", exact=True)).to_be_visible(timeout=15000)
        drop_from_catalog["name"] = "Split tool fixture"
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.locator("#list-status")).to_contain_text("Showing", timeout=15000)
        expect(page.get_by_role("button", name="Split tool fixture", exact=True)).to_have_count(0)
        drop_from_catalog["name"] = None
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.get_by_role("button", name="Split tool fixture", exact=True)).to_have_count(1, timeout=15000)
        page.get_by_role("button", name="Split tool fixture", exact=True).click()
        expect(page.get_by_text("after split tool", exact=True)).to_be_visible(timeout=15000)
        expect(page.locator("#older")).to_be_enabled(timeout=15000)
        page.wait_for_function("""() => {
          const sc = document.getElementById('transcript-scroll');
          return sc.scrollHeight > sc.clientHeight && sc.scrollHeight - sc.scrollTop - sc.clientHeight < 32;
        }""", timeout=5000)
    retire_resident_sessions(base, tokens, keep_names=("Live split tool fixture",))

    # --- B5: dropped steer without delivery_id shows notice without marking any row ---
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()
        inject_drop = {"on": False}

        def route_b5(client):
            upstream = client.connect_to_server()
            join_ids = set()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == "session_history_and_subscribe":
                    join_ids.add(frame["id"])
                upstream.send(raw)

            def resp(raw):
                frame = json.loads(raw)
                if frame.get("id") in join_ids and "result" in frame and inject_drop["on"]:
                    join_ids.discard(frame["id"])
                    frame["result"]["messages"].append({
                        "event": "delivery_status", "status": "dropped", "reason": "abort",
                        "content": [{"type": "text", "text": "Same steer text"}],
                    })
                    client.send(json.dumps(frame))
                    return
                client.send(raw)

            client.on_message(req)
            upstream.on_message(resp)

        page.route_web_socket("**/web/socket", route_b5)
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        # n-D: new empty live session with no older/newer pages says "No messages yet."
        expect(page.locator("#transcript-empty")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript-empty")).to_have_text("No messages yet.", timeout=15000)
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Same steer text")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.locator("#entries")).to_contain_text("Fixture reply: complete", timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        inject_drop["on"] = True
        page.get_by_role("button", name="Reload transcript").click()
        expect(page.locator("#entries")).to_contain_text("Steering dropped · abort", timeout=15000)
        expect(page.locator('#entries li[data-dropped="true"]')).to_have_count(0)
    retire_resident_sessions(base, tokens, keep_names=("Live split tool fixture",))

    # --- B6: refused Send and Steer return focus to #draft and never drop to <body> ---
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()
        refuse_next = {"method": "send"}

        def route_b6(client):
            upstream = client.connect_to_server()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == refuse_next["method"]:
                    refuse_next["method"] = None
                    time.sleep(0.1)
                    client.send(json.dumps({
                        "jsonrpc": "2.0", "id": frame["id"],
                        "error": {"code": -32004, "message": "busy"},
                    }))
                    return
                upstream.send(raw)

            client.on_message(req)
            upstream.on_message(client.send)

        page.route_web_socket("**/web/socket", route_b6)
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        # n-D: new empty live session with no older/newer pages says "No messages yet."
        expect(page.locator("#transcript-empty")).to_be_visible(timeout=15000)
        expect(page.locator("#transcript-empty")).to_have_text("No messages yet.", timeout=15000)
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("Refused send text")
        send_btn = page.locator("#send")
        send_btn.focus()
        page.evaluate("""() => {
          window.__sawBody = false;
          window.__timer = setInterval(() => { if (document.activeElement === document.body) window.__sawBody = true; }, 5);
        }""")
        send_btn.press("Enter")
        expect(page.locator("#delivery-status")).to_have_text("Turn state changed. Draft kept.", timeout=15000)
        saw_body_send = page.evaluate("() => { clearInterval(window.__timer); return window.__sawBody; }")
        expect(draft).to_be_focused(timeout=15000)
        assert not saw_body_send, "B6: refused Send dropped focus to <body>"

        # Now test refused Steer while a turn is running.
        release.clear()
        draft.fill("Base turn for refused steer")
        send_btn.click()
        expect(page.get_by_text("Fixture reply:", exact=True)).to_be_visible(timeout=15000)
        refuse_next["method"] = "steer"
        draft.fill("Refused steer text")
        steer_btn = page.locator("#steer")
        steer_btn.focus()
        page.evaluate("""() => {
          window.__sawBody = false;
          window.__timer = setInterval(() => { if (document.activeElement === document.body) window.__sawBody = true; }, 5);
        }""")
        steer_btn.press("Enter")
        expect(page.locator("#delivery-status")).to_have_text("Turn state changed. Draft kept.", timeout=15000)
        saw_body_steer = page.evaluate("() => { clearInterval(window.__timer); return window.__sawBody; }")
        expect(draft).to_be_focused(timeout=15000)
        assert not saw_body_steer, "B6: refused Steer dropped focus to <body>"
        release.set()
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
    retire_resident_sessions(base, tokens, keep_names=("Live split tool fixture",))

    print("followup smoke: 390px phone layout/panels and B1-B6 transcript invariants passed")


def check_diffs(browser, base, tokens, home, release, artifacts):
    from playwright.sync_api import expect

    from zeta.tui.cards.tool import (
        bounded_unified_diff,
        edit_argument_diff,
        render_diff,
    )

    release.set()
    (home / "big_diff.txt").write_text("header_old\n" + _DIFF_BIG_PAD, encoding="utf-8")
    (home / "pure_ins.py").write_text(
        "".join(f"# pad {i}\n" for i in range(1, 51))
        + "def helper_1():\n    return 1\n\ndef a(x):\n    return x + 1\n",
        encoding="utf-8",
    )

    def assert_five_diff_cards(page, phase):
        cards = page.locator("#entries details.tool")
        expect(cards).to_have_count(5, timeout=15000)
        for idx in range(5):
            card = cards.nth(idx)
            expect(card).to_have_attribute("data-diff", "true", timeout=15000)
            assert not card.evaluate("el => el.open"), f"{phase}: diff card {idx} must be collapsed by default"

        # 0: new-file write
        c0 = cards.nth(0)
        expect(c0.locator("summary strong")).to_have_text("write")
        expect(c0.locator("summary .diff-path")).to_have_text("diff_demo.py")
        expect(c0.locator("summary .diff-counts")).to_have_text("+10/-0")
        expect(c0.locator("summary .tool-state")).to_have_text("Done")
        c0.locator("summary").click()
        c0_lines = c0.locator(".diff-code").all_text_contents()
        assert c0_lines[:3] == ["--- /dev/null", "+++ diff_demo.py", "@@ -0,0 +1,10 @@"], f"{phase} c0: {c0_lines!r}"
        assert "+<b>literal</b>" in c0_lines, f"{phase} c0: {c0_lines!r}"
        expect(c0.locator(".diff-note")).to_contain_text("new file")
        c0.locator("summary").click()

        # 1: single edit with real start_line = 6
        c1 = cards.nth(1)
        expect(c1.locator("summary strong")).to_have_text("edit")
        expect(c1.locator("summary .diff-path")).to_have_text("diff_demo.py:6-8")
        expect(c1.locator("summary .diff-counts")).to_have_text("+3/-2")
        expect(c1.locator("summary .tool-state")).to_have_text("Done")
        c1.locator("summary").click()
        c1_lines = c1.locator(".diff-code").all_text_contents()
        assert c1_lines[0] == "@@ -6,2 +6,3 @@", f"{phase} c1 hunk header: {c1_lines!r}"
        assert "-alpha_old = 1" in c1_lines and "+alpha_new = 10" in c1_lines, f"{phase} c1: {c1_lines!r}"
        assert "+<script>alert(1)</script>" in c1_lines, f"{phase} c1: {c1_lines!r}"
        c1_nums = c1.locator(".diff-ln").all_text_contents()
        assert "6" in c1_nums and "8" in c1_nums, f"{phase} c1 line numbers: {c1_nums!r}"
        c1.locator("summary").click()

        # 2: multi-edit
        c2 = cards.nth(2)
        expect(c2.locator("summary strong")).to_have_text("edit")
        expect(c2.locator("summary .diff-path")).to_have_text("diff_demo.py")
        expect(c2.locator("summary .diff-counts")).to_have_text("+3/-2")
        c2.locator("summary").click()
        c2_lines = c2.locator(".diff-code").all_text_contents()
        assert "@@ replacement 1 @@" in c2_lines and "@@ replacement 2 @@" in c2_lines, f"{phase} c2: {c2_lines!r}"
        assert "+line 1 updated" in c2_lines and "+line 11 added" in c2_lines, f"{phase} c2: {c2_lines!r}"
        expect(c2.locator(".diff-note")).to_contain_text("2 replacements")
        c2.locator("summary").click()

        # 3: overwrite write (was_overwritten = True)
        c3 = cards.nth(3)
        expect(c3.locator("summary strong")).to_have_text("write")
        expect(c3.locator("summary .diff-path")).to_have_text("diff_demo.py")
        expect(c3.locator("summary .diff-counts")).to_have_text("+4/-0")
        c3.locator("summary").click()
        c3_lines = c3.locator(".diff-code").all_text_contents()
        assert c3_lines[0] == "+++ diff_demo.py", f"{phase} c3: {c3_lines!r}"
        assert "--- /dev/null" not in c3_lines, f"{phase} c3: {c3_lines!r}"
        expect(c3.locator(".diff-note")).to_have_text("overwritten · pre-image unavailable")
        c3.locator("summary").click()

        # 4: edit over 8000 bytes (arguments_truncated = True)
        c4 = cards.nth(4)
        expect(c4.locator("summary strong")).to_have_text("edit")
        expect(c4.locator("summary .diff-path")).to_have_text("big_diff.txt:1")
        expect(c4.locator("summary .diff-truncated")).to_have_text("truncated")
        c4.locator("summary").click()
        c4_lines = c4.locator(".diff-code").all_text_contents()
        assert "-header_old" in c4_lines and "+header_new" in c4_lines, f"{phase} c4: {c4_lines!r}"
        c4.locator("summary").click()

        # Text goes in via textContent only: no injected <script> or <b> nodes inside #entries.
        injected = page.evaluate("() => document.querySelectorAll('#entries script, #entries b').length")
        assert injected == 0, f"{phase}: unexpected injected HTML elements inside #entries: {injected}"

    # 1. Live diff cards, hello feature negotiation, screenshots (1440 light & 390 dark), reload, child pane, TUI parity.
    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()
        hello_requests = []

        def inspect_hello(client):
            upstream = client.connect_to_server()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == "hello":
                    hello_requests.append(list(frame.get("params", {}).get("features", [])))
                upstream.send(raw)

            client.on_message(req)
            upstream.on_message(client.send)

        page.route_web_socket("**/web/socket", inspect_hello)
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        assert hello_requests, "expected hello request"
        assert all("session_history_fidelity" in feats for feats in hello_requests), hello_requests
        assert all("content_read" not in feats for feats in hello_requests), hello_requests

        # TUI parity check: compare /web/diff.js output with Python zeta.tui.cards.tool.edit_argument_diff & bounded_unified_diff.
        tui_parity_cases = [
            {"old_string": "a\nb\nc\n", "new_string": "a\nB\nc\n"},
            {"old_string": "keep1\nkeep2\n", "new_string": "keep1\nadded\nkeep2\n"},
            {"old_string": "first\ndrop_me\nlast\n", "new_string": "first\nlast\n"},
            {
                "old_string": "\n".join(f"ctx {i}" for i in range(10)) + "\nold_mid\n" + "\n".join(f"tail {i}" for i in range(10)) + "\n",
                "new_string": "\n".join(f"ctx {i}" for i in range(10)) + "\nnew_mid\n" + "\n".join(f"tail {i}" for i in range(10)) + "\n",
            },
            {
                "old_string": "\n".join(f"old_{i}" for i in range(25)) + "\n",
                "new_string": "\n".join(f"new_{i}" for i in range(25)) + "\n",
            },
            {
                "old_string": ("x" * 250) + "OLD\n",
                "new_string": ("x" * 250) + "NEW\n",
            },
            {
                "edits": [
                    {"old_string": "one\n", "new_string": "ONE\n"},
                    {"old_string": "two\nthree\n", "new_string": "TWO\n<img onerror=1>\nthree\n"},
                ],
            },
            {
                "files": [
                    {"path": "src/a.py", "edits": [{"old_string": "x = 1\n", "new_string": "x = 2\n"}]},
                    {"path": "src/b\x1b[31m.py", "edits": [{"old_string": "y = 1\n", "new_string": "y = 2\nz = 3\n"}]},
                ],
            },
            {
                "files": [
                    {"path": f"src/f_{i}.py", "edits": [{"old_string": f"v = {i}\n", "new_string": f"v = {i + 100}\n"}]}
                    for i in range(18)
                ],
            },
            # Capped batches: generation stops at the card's row limit and counts the un-diffed edits.
            {"edits": [{"old_string": f"e{i}\n", "new_string": f"E{i}\n"} for i in range(12)]},
            {
                "files": [
                    {"path": "src/long.py", "edits": [{"old_string": "".join(f"r{i}\n" for i in range(14)), "new_string": "w\n"}]},
                    *({"path": f"src/g_{i}.py", "edits": [{"old_string": "a\n", "new_string": "b\n"}] * 2} for i in range(20)),
                ],
            },
        ]
        js_parity = page.evaluate(
            """async (cases) => {
              const mod = await import("/web/diff.js");
              return cases.map((arg) => ({
                edit: mod.editArgumentDiff(arg),
                omittedNote: (() => {
                  const diff = mod.buildToolDiff({
                    name: "edit", args: arg, structured: {},
                    hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
                  });
                  if (!diff) return null;
                  const details = document.createElement("details");
                  details.open = true;
                  document.body.append(details);
                  mod.renderToolCard(details, {name: "edit", state: "Done", diff, text: ""});
                  const note = details.querySelector(".diff-omitted")?.textContent ?? "";
                  details.remove();
                  return note;
                })(),
                bounded: typeof arg.old_string === "string" && typeof arg.new_string === "string"
                  ? mod.boundedUnifiedDiff(arg.old_string, arg.new_string)
                  : null,
              }));
            }""",
            tui_parity_cases,
        )
        for index, (arg, js_out) in enumerate(zip(tui_parity_cases, js_parity, strict=True)):
            py_edit = edit_argument_diff(arg)
            assert py_edit is not None
            assert js_out["edit"] == list(py_edit), (
                f"TUI parity mismatch on edit_argument_diff case {index}:\nJS={js_out['edit']!r}\nPY={py_edit!r}"
            )
            py_notes = [row for row in render_diff(*py_edit).plain.split("\n") if row.startswith("… +")]
            assert [js_out["omittedNote"]] == (py_notes or [""]), (
                f"TUI parity mismatch on omitted note case {index}:\nJS={js_out['omittedNote']!r}\nPY={py_notes!r}"
            )
            if "old_string" in arg and "new_string" in arg:
                py_bounded = bounded_unified_diff(arg["old_string"], arg["new_string"])
                assert js_out["bounded"] == [py_bounded[0], py_bounded[1]], (
                    f"TUI parity mismatch on bounded_unified_diff case {index}:\nJS={js_out['bounded']!r}\nPY={py_bounded!r}"
                )

        # Full-edit +N/-M counts (not clipped by the 15-line preview window) and summary focus retention.
        big_old = "\n".join(f"old_line_{i}" for i in range(100)) + "\n"
        big_new = "\n".join(f"new_line_{i}" for i in range(120)) + "\n"
        count_check = page.evaluate(
            """async ({bigOld, bigNew}) => {
              const mod = await import("/web/diff.js");
              const single = mod.buildToolDiff({
                name: "edit",
                args: {path: "big.py", old_string: bigOld, new_string: bigNew},
                structured: {start_line: 10},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const multi = mod.buildToolDiff({
                name: "edit",
                args: {
                  path: "big.py",
                  edits: [
                    {old_string: bigOld, new_string: bigNew},
                    {old_string: "tail_old\\n", new_string: "tail_new_1\\ntail_new_2\\n"},
                  ],
                },
                structured: {},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const sparse = mod.buildToolDiff({
                name: "edit",
                args: {path: "s.py", old_string: "a\\nb\\nc\\n", new_string: "x\\nb\\ny\\n"},
                structured: {},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const details = document.createElement("details");
              document.body.append(details);
              mod.renderToolCard(details, {name: "edit", state: "Done", diff: single, text: ""});
              const singlePath = details.querySelector("summary .diff-path")?.textContent ?? "";
              const singleCounts = details.querySelector("summary .diff-counts")?.textContent ?? "";
              const summary = details.firstChild;
              const summaryFirst = summary.firstChild;
              mod.renderToolCard(details, {name: "edit", state: "Done", diff: single, text: "updated output"});
              const keptSummaryChild = summary.firstChild === summaryFirst;
              mod.renderToolCard(details, {name: "edit", state: "Done", diff: multi, text: ""});
              const multiCounts = details.querySelector("summary .diff-counts")?.textContent ?? "";
              details.remove();
              return {
                singleLineRange: single?.lineRange ?? "",
                singleAdded: single?.added ?? -1,
                singleRemoved: single?.removed ?? -1,
                singlePath,
                singleCounts,
                multiAdded: multi?.added ?? -1,
                multiRemoved: multi?.removed ?? -1,
                multiCounts,
                keptSummaryChild,
                sparseCounts: [sparse?.added ?? -1, sparse?.removed ?? -1],
              };
            }""",
            {"bigOld": big_old, "bigNew": big_new},
        )
        assert (
            count_check["singleLineRange"] == ":10-129"
            and count_check["singleAdded"] == 120
            and count_check["singleRemoved"] == 100
            and count_check["singlePath"] == "big.py:10-129"
            and count_check["singleCounts"] == "+120/-100"
        ), f"full-edit single diff counts mismatch: {count_check!r}"
        assert (
            count_check["multiAdded"] == 122
            and count_check["multiRemoved"] == 101
            and count_check["multiCounts"] == "+122/-101"
        ), f"full-edit multi diff counts mismatch: {count_check!r}"
        # unchanged lines between two changed lines are not counted
        assert count_check["sparseCounts"] == [2, 2], f"sparse edit counts mismatch: {count_check!r}"
        assert count_check["keptSummaryChild"], (
            f"renderToolCard rebuilt unchanged summary: {count_check!r}"
        )

        # Full diff expansion unit checks: 128-line write, pure-insertion edit (n1), 5000-line cap, long-line-only edit.
        expand_unit = page.evaluate(
            """async () => {
              const mod = await import("/web/diff.js");
              const write128 = Array.from({length: 128}, (_, i) => {
                const n = i + 1;
                if (n === 5) return `line_005 = ${"x".repeat(260)}`;
                if (n === 128) return "line_128 = <img onerror=1>";
                return `line_${String(n).padStart(3, "0")} = val_${n}`;
              }).join("\\n") + "\\n";
              const wDiff = mod.buildToolDiff({
                name: "write",
                args: {path: "big_128.py", content: write128},
                structured: {was_overwritten: false},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const dWrite = document.createElement("details");
              dWrite.open = true;
              document.body.append(dWrite);
              mod.renderToolCard(dWrite, {name: "write", state: "Done", diff: wDiff, text: ""});
              const wPreviewCount = dWrite.querySelectorAll(".diff-line").length;
              const wPreviewBtn = dWrite.querySelector("button.diff-expand");
              const wPreviewLabel = wPreviewBtn?.textContent ?? "";
              wPreviewBtn.click();
              const wFullAdd = dWrite.querySelectorAll(".diff-line.diff-add").length;
              const wFullRem = dWrite.querySelectorAll(".diff-line.diff-remove").length;
              const wFullCodes = [...dWrite.querySelectorAll(".diff-code")].map((n) => n.textContent);
              const wFullNums = [...dWrite.querySelectorAll(".diff-ln")].map((n) => n.textContent);
              const wFullBtnLabel = dWrite.querySelector("button.diff-expand")?.textContent ?? "";
              const wInjected = dWrite.querySelectorAll("img, script").length;
              dWrite.querySelector("button.diff-expand").click();
              const wCollapsedBack = dWrite.querySelectorAll(".diff-line").length;
              dWrite.remove();

              const pureOld = "def helper_1():\\n    return 1\\n\\ndef a(x):\\n    return x + 1\\n";
              const pureNew = "def helper_1():\\n    return 1\\n\\n" +
                Array.from({length: 23}, (_, i) => `def b_${i + 1}(x): return x + ${i + 1}`).join("\\n") +
                "\\ndef a(x):\\n    return x + 1\\n";
              const eDiff = mod.buildToolDiff({
                name: "edit",
                args: {path: "child_runs.py", old_string: pureOld, new_string: pureNew},
                structured: {start_line: 602},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const dEdit = document.createElement("details");
              dEdit.open = true;
              document.body.append(dEdit);
              mod.renderToolCard(dEdit, {name: "edit", state: "Done", diff: eDiff, text: ""});
              const ePreviewHasArtifact = [...dEdit.querySelectorAll(".diff-line.diff-remove")].length > 0;
              dEdit.querySelector("button.diff-expand").click();
              const eFullAdd = dEdit.querySelectorAll(".diff-line.diff-add").length;
              const eFullRem = dEdit.querySelectorAll(".diff-line.diff-remove").length;
              const eFullCodes = [...dEdit.querySelectorAll(".diff-code")].map((n) => n.textContent);
              const eFullNums = [...dEdit.querySelectorAll(".diff-ln")].map((n) => n.textContent);
              dEdit.remove();

              const hugeWrite = Array.from({length: 5050}, (_, i) => `row_${i + 1}`).join("\\n") + "\\n";
              const hDiff = mod.buildToolDiff({
                name: "write",
                args: {path: "huge.txt", content: hugeWrite},
                structured: {was_overwritten: false},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const dHuge = document.createElement("details");
              dHuge.open = true;
              document.body.append(dHuge);
              mod.renderToolCard(dHuge, {name: "write", state: "Done", diff: hDiff, text: ""});
              dHuge.querySelector("button.diff-expand").click();
              const hFullLines = dHuge.querySelectorAll(".diff-line").length;
              const hCapNote = dHuge.querySelector(".diff-omitted")?.textContent ?? "";
              dHuge.remove();

              const longLine = "z".repeat(275);
              const lDiff = mod.buildToolDiff({
                name: "edit",
                args: {path: "long.txt", old_string: "a\\n" + longLine + "OLD\\n", new_string: "a\\n" + longLine + "NEW\\n"},
                structured: {start_line: 1},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const dLong = document.createElement("details");
              dLong.open = true;
              document.body.append(dLong);
              mod.renderToolCard(dLong, {name: "edit", state: "Done", diff: lDiff, text: ""});
              const lCanExpand = Boolean(dLong.querySelector("button.diff-expand"));
              dLong.querySelector("button.diff-expand").click();
              const lFullAdd = dLong.querySelectorAll(".diff-line.diff-add").length;
              const lFullRem = dLong.querySelectorAll(".diff-line.diff-remove").length;
              const lFullCodes = [...dLong.querySelectorAll(".diff-code")].map((n) => n.textContent);
              dLong.remove();

              // Change starting more than 3 lines into old_string (ctxStart > 0) with start_line set.
              const ctxPrefix = Array.from({length: 10}, (_, i) => `prefix_${i}`);
              const ctxSuffix = Array.from({length: 5}, (_, i) => `suffix_${i}`);
              const ctxDiff = mod.buildToolDiff({
                name: "edit",
                args: {
                  path: "offset.py",
                  old_string: [...ctxPrefix, "old_mid", ...ctxSuffix].join("\\n") + "\\n",
                  new_string: [...ctxPrefix, "new_mid_1", "new_mid_2", ...ctxSuffix].join("\\n") + "\\n",
                },
                structured: {start_line: 100},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const dCtx = document.createElement("details");
              dCtx.open = true;
              document.body.append(dCtx);
              mod.renderToolCard(dCtx, {name: "edit", state: "Done", diff: ctxDiff, text: ""});
              const ctxCanExpand = Boolean(dCtx.querySelector("button.diff-expand"));
              dCtx.querySelector("button.diff-expand").click();
              const ctxFullCodes = [...dCtx.querySelectorAll(".diff-code")].map((n) => n.textContent);
              const ctxFullNums = [...dCtx.querySelectorAll(".diff-ln")].map((n) => n.textContent);
              dCtx.remove();

              // Multi-file edit with >16 files: summary counts cover all files, matching the full view.
              const files18 = Array.from({length: 18}, (_, i) => ({
                path: `multi/file_${i}.py`,
                edits: [{old_string: `v = ${i}\\n`, new_string: `v = ${i + 100}\\n`}],
              }));
              const mfDiff = mod.buildToolDiff({
                name: "edit",
                args: {files: files18},
                structured: {},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const dMf = document.createElement("details");
              dMf.open = true;
              document.body.append(dMf);
              mod.renderToolCard(dMf, {name: "edit", state: "Done", diff: mfDiff, text: ""});
              const mfCanExpand = Boolean(dMf.querySelector("button.diff-expand"));
              dMf.querySelector("button.diff-expand").click();
              const mfFullAdd = dMf.querySelectorAll(".diff-line.diff-add").length;
              const mfFullRem = dMf.querySelectorAll(".diff-line.diff-remove").length;
              dMf.remove();

              // Autojunk parity: 250-line region of mostly blank and "}" lines matches CPython SequenceMatcher(autojunk=True).
              const ajOld = ["// head old"];
              const ajNew = ["// head new"];
              for (let i = 1; i < 249; i++) {
                ajOld.push(i % 3 === 0 ? "}" : "");
                ajNew.push(i % 3 === 0 ? "" : "}");
              }
              ajOld.push("// tail old");
              ajNew.push("// tail new");
              const ajDiff = mod.buildToolDiff({
                name: "edit",
                args: {path: "autojunk.js", old_string: ajOld.join("\\n") + "\\n", new_string: ajNew.join("\\n") + "\\n"},
                structured: {start_line: 1},
                hasResult: true, isError: false, isCanceled: false, state: "Done", argumentsTruncated: false,
              });
              const ajFull = ajDiff.buildFull();

              return {
                wPreviewCount, wPreviewLabel, wFullAdd, wFullRem,
                wLine5Len: wFullCodes.find((l) => l.startsWith("+line_005"))?.length ?? 0,
                wLastCode: wFullCodes.at(-1) ?? "",
                wLastNum: wFullNums.at(-1) ?? "",
                wFullBtnLabel, wInjected, wCollapsedBack,
                eCounts: [eDiff.added, eDiff.removed],
                ePreviewHasArtifact, eFullAdd, eFullRem,
                eHunk: eFullCodes[0] ?? "",
                eHasContextDefA: eFullCodes.includes(" def a(x):"),
                eLastNum: eFullNums.at(-1) ?? "",
                hFullLines, hCapNote,
                lCanExpand,
                lCounts: [lDiff.added, lDiff.removed],
                lFullAdd, lFullRem,
                lHasFullNew: lFullCodes.includes("+" + longLine + "NEW"),
                ctxCanExpand,
                ctxCounts: [ctxDiff.added, ctxDiff.removed],
                ctxHunk: ctxFullCodes[0] ?? "",
                ctxFirstNum: ctxFullNums[1] ?? "",
                ctxLastNum: ctxFullNums.at(-1) ?? "",
                mfCanExpand,
                mfCounts: [mfDiff.added, mfDiff.removed],
                mfFullAdd, mfFullRem,
                ajCounts: [ajDiff.added, ajDiff.removed],
                ajFullAdd: ajFull.lines.filter((l) => l.startsWith("+") && !l.startsWith("+++ ")).length,
                ajFullRem: ajFull.lines.filter((l) => l.startsWith("-") && !l.startsWith("--- ")).length,
              };
            }""",
        )
        assert (
            expand_unit["wPreviewCount"] == 15
            and expand_unit["wPreviewLabel"] == "Show full diff"
            and expand_unit["wFullAdd"] == 128
            and expand_unit["wFullRem"] == 0
            and expand_unit["wLine5Len"] > 260
            and expand_unit["wLastCode"] == "+line_128 = <img onerror=1>"
            and expand_unit["wLastNum"] == "128"
            and expand_unit["wFullBtnLabel"] == "Show preview"
            and expand_unit["wInjected"] == 0
            and expand_unit["wCollapsedBack"] == 15
        ), f"128-line write expand unit check failed: {expand_unit!r}"
        assert (
            expand_unit["eCounts"] == [23, 0]
            and expand_unit["ePreviewHasArtifact"]
            and expand_unit["eFullAdd"] == 23
            and expand_unit["eFullRem"] == 0
            and expand_unit["eHunk"] == "@@ -602,5 +602,28 @@"
            and expand_unit["eHasContextDefA"]
            and expand_unit["eLastNum"] == "629"
        ), f"pure-insertion edit expand unit check failed: {expand_unit!r}"
        assert (
            expand_unit["hFullLines"] == 5000
            and "5000-line display limit" in expand_unit["hCapNote"]
            and "53 more omitted" in expand_unit["hCapNote"]
        ), f"5000-line cap check failed: {expand_unit!r}"
        assert (
            expand_unit["lCanExpand"]
            and expand_unit["lCounts"] == [1, 1]
            and expand_unit["lFullAdd"] == 1
            and expand_unit["lFullRem"] == 1
            and expand_unit["lHasFullNew"]
        ), f"long-line-only expand check failed: {expand_unit!r}"
        assert (
            expand_unit["ctxCanExpand"]
            and expand_unit["ctxCounts"] == [2, 1]
            and expand_unit["ctxHunk"] == "@@ -107,7 +107,8 @@"
            and expand_unit["ctxFirstNum"] == "107"
            and expand_unit["ctxLastNum"] == "114"
        ), f"ctxStart > 0 hunk header offset check failed: {expand_unit!r}"
        assert (
            expand_unit["mfCanExpand"]
            and expand_unit["mfCounts"] == [18, 18]
            and expand_unit["mfFullAdd"] == 18
            and expand_unit["mfFullRem"] == 18
        ), f"multi-file >16 counts check failed: {expand_unit!r}"
        assert (
            expand_unit["ajCounts"] == [250, 250]
            and expand_unit["ajFullAdd"] == 250
            and expand_unit["ajFullRem"] == 250
        ), f"autojunk popular-element parity check failed: {expand_unit!r}"

        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root_id = page.locator("#session-meta").inner_text().split(" · ")[0]
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("DIFF_LIVE_FIXTURE")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_text("Diff live fixture complete", exact=True)).to_be_visible(timeout=20000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)

        assert_five_diff_cards(page, "live")

        # Screenshots of expanded diff cards at 1440 light and 390 dark.
        page.locator("#entries details.tool").nth(1).locator("summary").click()
        page.locator("#entries details.tool").nth(4).locator("summary").click()
        page.screenshot(path=artifacts / "11-diff-1440-light.png")

        page.set_viewport_size({"width": 390, "height": 844})
        page.emulate_media(color_scheme="dark")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "diff card overflowed 390px viewport"
        page.screenshot(path=artifacts / "12-diff-390-dark.png")

        # Reload and verify history replay path renders the same hunks and truncated label.
        page.set_viewport_size({"width": 1440, "height": 900})
        page.emulate_media(color_scheme="light")
        page.reload()
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.locator(f'.session-select[data-session="{root_id}"]').click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.get_by_text("Diff live fixture complete", exact=True)).to_be_visible(timeout=15000)
        assert_five_diff_cards(page, "reload")

        # Live 128-line write and pure-insertion edit full-diff expansion check (reusing the same session).
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("DIFF_EXPAND_FIXTURE")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_text("Diff expand fixture complete", exact=True)).to_be_visible(timeout=20000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        exp_cards = page.locator("#entries details.tool")
        expect(exp_cards).to_have_count(7, timeout=15000)

        w128 = exp_cards.nth(5)
        expect(w128.locator("summary .diff-path")).to_have_text("expand_demo.py")
        expect(w128.locator("summary .diff-counts")).to_have_text("+128/-0")
        w128.locator("summary").click()
        expect(w128.locator(".diff-omitted")).to_have_text("… +116 diff lines")
        w128.get_by_role("button", name="Show full diff").click()
        expect(w128.get_by_role("button", name="Show preview")).to_be_visible()
        expect(w128.locator(".diff-line.diff-add")).to_have_count(128)
        expect(w128.locator(".diff-line.diff-remove")).to_have_count(0)
        w128_codes = w128.locator(".diff-code").all_text_contents()
        assert w128_codes[-1] == "+line_128 = <img onerror=1>", f"128-line write tail: {w128_codes[-3:]!r}"
        assert any(code.startswith("+line_005 = ") and len(code) > 260 for code in w128_codes), "long line truncated in full view"

        pins = exp_cards.nth(6)
        expect(pins.locator("summary .diff-path")).to_have_text("pure_ins.py:54-76")
        expect(pins.locator("summary .diff-counts")).to_have_text("+23/-0")
        pins.locator("summary").click()
        pins.get_by_role("button", name="Show full diff").click()
        expect(pins.get_by_role("button", name="Show preview")).to_be_visible()
        expect(pins.locator(".diff-line.diff-add")).to_have_count(23)
        expect(pins.locator(".diff-line.diff-remove")).to_have_count(0)
        pins_codes = pins.locator(".diff-code").all_text_contents()
        assert pins_codes[0] == "@@ -51,5 +51,28 @@", f"pure-insertion hunk: {pins_codes[:5]!r}"
        assert " def a(x):" in pins_codes, f"pure-insertion missing trailing context: {pins_codes[-5:]!r}"
        assert page.evaluate("() => document.querySelectorAll('#entries img, #entries script').length") == 0

        # Verify no horizontal viewport overflow at 390px dark with full diffs expanded.
        page.set_viewport_size({"width": 390, "height": 844})
        page.emulate_media(color_scheme="dark")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "expanded full diff overflowed 390px viewport"
        page.set_viewport_size({"width": 1440, "height": 900})
        page.emulate_media(color_scheme="light")

        # Child pane inline diff check.
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("SPAWN_CHILD_DIFF")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_text("Child diff parent done", exact=True)).to_be_visible(timeout=20000)
        expect(page.locator("#session-status")).to_have_text("Ready", timeout=15000)
        page.locator("#open-children").click()
        expect(page.locator("#children")).to_be_visible(timeout=15000)
        page.locator("#child-tree").get_by_role("button", name=re.compile("Child diff worker")).click()
        child_card = page.locator("#child-entries details.tool").first
        expect(child_card).to_have_attribute("data-diff", "true", timeout=15000)
        assert not child_card.evaluate("el => el.open"), "child diff card must be collapsed by default"
        expect(child_card.locator("summary strong")).to_have_text("edit")
        expect(child_card.locator("summary .diff-path")).to_have_text("diff_demo.py:2-3")
        expect(child_card.locator("summary .diff-counts")).to_have_text("+2/-1")
        child_card.locator("summary").click()
        child_lines = child_card.locator(".diff-code").all_text_contents()
        assert child_lines[0] == "@@ -2 +2,2 @@", f"child diff hunk: {child_lines!r}"
        assert "-fresh_b = 2" in child_lines and "+fresh_b = 22" in child_lines and "+fresh_b2 = 23" in child_lines
        page.locator("#child-back-root").click()
        expect(page.locator("#children")).to_be_hidden(timeout=15000)

    # 2. Server without session_history_fidelity: both history AND live tool cards stay the exact old plain card.
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()

        def strip_fidelity(client):
            upstream = client.connect_to_server()
            hello_ids = set()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == "hello":
                    hello_ids.add(frame["id"])
                    feats = frame.get("params", {}).get("features")
                    if isinstance(feats, list):
                        frame["params"]["features"] = [f for f in feats if f != "session_history_fidelity"]
                    upstream.send(json.dumps(frame))
                    return
                upstream.send(raw)

            def resp(raw):
                frame = json.loads(raw)
                if frame.get("id") in hello_ids and "result" in frame:
                    hello_ids.discard(frame["id"])
                    caps = frame["result"].get("capabilities")
                    if isinstance(caps, dict) and isinstance(caps.get("features"), list):
                        caps["features"] = [f for f in caps["features"] if f != "session_history_fidelity"]
                    client.send(json.dumps(frame))
                    return
                client.send(raw)

            client.on_message(req)
            upstream.on_message(resp)

        page.route_web_socket("**/web/socket", strip_fidelity)
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.locator(f'.session-select[data-session="{root_id}"]').click()
        # A new context never owned the resident session: it reads, and takes it explicitly.
        take_explicitly(page)
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.get_by_text("Diff live fixture complete", exact=True)).to_be_visible(timeout=15000)
        expect(page.locator("#entries details.tool.tool-diff")).to_have_count(0)
        expect(page.locator("#entries .diff-lines")).to_have_count(0)
        first_old = page.locator("#entries details.tool").first
        expect(first_old.locator("summary strong")).to_have_text("write")
        expect(first_old.locator("summary span")).to_have_text("Done")
        first_old.locator("summary").click()
        expect(first_old.locator(".entry-label").first).to_have_text("Arguments")

        # Also verify a live edit without negotiated fidelity stays the old plain card.
        draft = page.get_by_role("textbox", name="Message")
        draft.fill("NO_FIDELITY_EDIT")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_text("No fidelity edit done", exact=True)).to_be_visible(timeout=15000)
        expect(page.locator("#entries details.tool.tool-diff")).to_have_count(0)
        expect(page.locator("#entries .diff-lines")).to_have_count(0)
        last_old = page.locator("#entries details.tool").last
        expect(last_old.locator("summary strong")).to_have_text("edit")
        expect(last_old.locator("summary span")).to_have_text("Done")

    print("diff smoke: live, reload, child, no-fidelity fallback, and TUI parity passed")


def _seed_aborted_stored_session(zeta_home: Path, user_home: Path) -> str:
    import asyncio

    from zeta.core.session import SessionManager
    from zeta.protocol.types import (
        ASSISTANT_RESPONSE_ABORTED,
        ASSISTANT_RESPONSE_STATE,
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        with_message_origin,
    )

    manager = SessionManager(zeta_home, user_home=user_home)
    opened = manager.create(
        provider="ollama",
        model="fixture:1",
        cwd=user_home,
        auto_project=False,
        name="Aborted stored fixture",
    )
    try:
        opened.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("Stored abort prompt")]),
                MessageOrigin.USER,
            )
        )
        opened.store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [
                    TextContent("Stored reply"),
                    TextContent(" part1"),
                    TextContent(" part2"),
                    TextContent(" part3"),
                ],
                metadata={ASSISTANT_RESPONSE_STATE: ASSISTANT_RESPONSE_ABORTED},
            )
        )
        asyncio.run(opened.store.append_turn_end_async("0" * 32, "user_stop"))
        return opened.metadata.session_id
    finally:
        opened.store.close()


def check_aborted_stream_replay(browser, base, tokens, home, release, artifacts):
    from playwright.sync_api import expect

    expected_live = "Fixture reply word0 word1 word2 word3 word4 word5 word6 word7"
    expected_stored = "Stored reply part1 part2 part3"
    with ThreadPoolExecutor(max_workers=1) as pool:
        stored_sid = pool.submit(_seed_aborted_stored_session, home / "zeta", home).result()

    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page_errors = []
        page.on("pageerror", lambda _error: page_errors.append("uncaught page exception"))
        page.goto(base)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)

        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root = page.locator("#session-meta").inner_text().split(" · ")[0]
        release.clear()
        try:
            draft = page.get_by_role("textbox", name="Message")
            draft.fill("ABORT_MULTI_CHUNK stop mid-stream")
            page.get_by_role("button", name="Send", exact=True).click()
            expect(page.locator('#entries li[data-kind="assistant"] .entry-text')).to_have_text(
                expected_live, timeout=15000
            )
            page.locator("#stop").click()
            expect(page.locator("#session-status")).to_have_text("Turn stopped.", timeout=15000)
            expect(page.locator('#entries li[data-kind="assistant"]')).to_have_count(1, timeout=15000)
            expect(page.locator('#entries li[data-kind="assistant"] .entry-text')).to_have_text(
                expected_live, timeout=15000
            )
            expect(page.locator('#entries li[data-kind="notice"] .entry-text')).to_have_text(
                "Stopped", timeout=15000
            )
        finally:
            release.set()

        # Reopen after switching to another session (live resident history).
        page.locator(f'.session-select[data-session="{stored_sid}"]').click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)

        page.locator(f'.session-select[data-session="{root}"]').click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        page.screenshot(path=artifacts / "m1-aborted-reopened.png")
        reopened_assistants = page.locator('#entries li[data-kind="assistant"] .entry-text').all_inner_texts()
        reopened_notices = page.locator('#entries li[data-kind="notice"] .entry-text').all_inner_texts()
        assert reopened_assistants == [expected_live], (
            f"M-1 reopen: expected 1 coalesced assistant entry, got {len(reopened_assistants)}: {reopened_assistants!r}"
        )
        assert reopened_notices == ["Stopped"], (
            f"M-1 reopen: expected Stopped notice in history, got {reopened_notices!r}"
        )

        # Reload browser, reconnect, and reopen the aborted session.
        page.reload()
        expect(page.locator("#connection")).to_have_text("Offline", timeout=15000)
        tok = page.get_by_label("Serve token")
        tok.fill(tokens["controller_token"])
        tok.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.locator(f'.session-select[data-session="{root}"]').click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        page.screenshot(path=artifacts / "m1-aborted-reloaded.png")
        reloaded_assistants = page.locator('#entries li[data-kind="assistant"] .entry-text').all_inner_texts()
        reloaded_notices = page.locator('#entries li[data-kind="notice"] .entry-text').all_inner_texts()
        assert reloaded_assistants == [expected_live], (
            f"M-1 reload: expected 1 coalesced assistant entry, got {len(reloaded_assistants)}: {reloaded_assistants!r}"
        )
        assert reloaded_notices == ["Stopped"], (
            f"M-1 reload: expected Stopped notice in history, got {reloaded_notices!r}"
        )

        # Stored (non-resident) session read via session_history_read.
        page.locator(f'.session-select[data-session="{stored_sid}"]').click()
        expect(page.locator("#access")).to_have_text("Stored · read-only", timeout=15000)
        expect(page.locator("#entries > li").first).to_be_visible(timeout=15000)
        page.screenshot(path=artifacts / "m1-aborted-stored.png")
        stored_assistants = page.locator('#entries li[data-kind="assistant"] .entry-text').all_inner_texts()
        stored_notices = page.locator('#entries li[data-kind="notice"] .entry-text').all_inner_texts()
        assert stored_assistants == [expected_stored], (
            f"M-1 stored: expected 1 coalesced assistant entry, got {len(stored_assistants)}: {stored_assistants!r}"
        )
        assert stored_notices == ["Stopped"], (
            f"M-1 stored: expected Stopped notice in history, got {stored_notices!r}"
        )
        # Direct replay.js check: coalesces adjacent text across thinking, splits at tool_use,
        # and emits Stopped only for user_stop (not completed).
        # Runs with and without session_history_fidelity, so diff-shaped tool rows split text too.
        replay_checks = page.evaluate("""async () => {
          const {projection} = await import("/web/replay.js");
          return [false, true].map((fidelity) => {
          const p = projection(null, {fidelity});
          p.message({
            id: "m-multi",
            role: "assistant",
            content: [
              {type: "text", text: "alpha"},
              {type: "thinking", text: "internal"},
              {type: "text", text: " beta"},
              {type: "tool_use", tool_call: {id: "t1", name: "edit", arguments: {path: "a.py", old_string: "x = 1", new_string: "x = 2"}}},
              {type: "text", text: "gamma"},
              {type: "text", text: " delta"},
            ],
          });
          p.message({id: "te-done", role: "system", event: "served_turn_end", data: {turn_id: "1", reason: "completed"}});
          p.message({id: "te-stop", role: "system", event: "served_turn_end", data: {turn_id: "2", reason: "user_stop"}});
          return [...p.entries.values()].map((r) => [r.kind, r.kind === "tool" ? r.name : r.text]);
          });
        }""")
        for fidelity, replay_check in zip((False, True), replay_checks):
            assert replay_check == [
                ["assistant", "alpha beta"],
                ["tool", "edit"],
                ["assistant", "gamma delta"],
                ["notice", "Stopped"],
            ], f"M-1 replay.js projection mismatch (fidelity={fidelity}): {replay_check!r}"
        assert not page_errors
    print("M-1 smoke: aborted multi-chunk reply coalesces and keeps Stopped marker across stored/reopen/reload")
    # The root is idle and its tab is closed: later checks reuse it instead of a new resident session.
    return root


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
        preview_fallback = number == 1
        cwd_fallback = number == 2
        session_cwd = user_home / "fallback-cwd" if cwd_fallback else user_home
        session_cwd.mkdir(parents=True, exist_ok=True)
        opened = manager.create(
            provider="ollama" if long_fixture else "codex",
            model="fixture:1" if long_fixture else "offline",
            cwd=session_cwd, auto_project=False,
            project_id=project.project_id if number == 0 else None,
            name="" if (preview_fallback or cwd_fallback) else f"Catalog fixture {number + 1:02d}",
        )
        if preview_fallback:
            opened.store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent("First line fallback\nsecond line trimmed")]),
                    MessageOrigin.USER,
                )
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


def check_browser(
    base: str, tokens: dict, home: Path, artifacts: Path,
    release: Event, child_release: Event, nested_release: Event,
    outer_resume_release: Event, gamma_release: Event, beta_release: Event,
) -> None:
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
        expect(page.get_by_role("button", name="First line fallback second line trimmed")).to_be_visible()
        expect(page.locator("#rows .session-select", has_text="fallback-cwd · ")).to_have_count(1)
        expect(page.get_by_role("button", name="Untitled session")).to_have_count(0)
        page.screenshot(path=artifacts / "02-after-connect.png")
        session_filter = page.locator("#session-filter")
        session_filter.fill("fallback-cwd")
        expect(page.get_by_role("listitem")).to_have_count(1)
        expect(page.locator("#list-status")).to_contain_text("Showing 1 of 20 loaded")
        session_filter.fill("")
        expect(page.get_by_role("listitem")).to_have_count(20)
        page.get_by_role("button", name="Next", exact=True).press("Enter")
        expect(page.get_by_role("listitem")).to_have_count(1)
        expect(page.locator("#list-status")).to_have_text("Showing 21–21")
        page.set_viewport_size({"width": 360, "height": 780})
        page.emulate_media(color_scheme="dark")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.screenshot(path=artifacts / "03-narrow-dark.png", full_page=True)
        page.get_by_role("button", name="Previous").press("Enter")
        expect(page.get_by_role("listitem")).to_have_count(20)
        page.get_by_role("button", name="First line fallback second line trimmed").click()
        expect(page.locator("#session-title")).to_have_text("First line fallback second line trimmed")
        page.get_by_role("button", name="← Sessions").click()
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
        runpy.run_path(str(Path(__file__).with_name("smoke_web_setup.py")))["check_setup"](browser, artifacts)
        check_replay(browser, base, tokens, release, artifacts)
        retire_resident_sessions(base, tokens)
        DELTA_PAINT["check_delta_paint"](browser, base, tokens)
        retire_resident_sessions(base, tokens)
        check_ux_regressions(browser, base, tokens, release)
        retire_resident_sessions(base, tokens)
        check_approval_reclaim_and_rejoin(browser, base, tokens)
        retire_resident_sessions(base, tokens)
        attention = runpy.run_path(str(Path(__file__).with_name("smoke_web_attention.py")))
        attention["check_attention"](browser, base, tokens, home, artifacts)
        retire_resident_sessions(base, tokens)
        check_children(
            browser, base, tokens, release, child_release, nested_release,
            outer_resume_release, gamma_release, beta_release, artifacts,
        )
        retire_resident_sessions(base, tokens)
        check_followups(browser, base, tokens, home, release, artifacts)
        retire_resident_sessions(base, tokens)
        child_stored = runpy.run_path(str(Path(__file__).with_name("smoke_web_child_stored.py")))
        child_stored["check_child_stored"](browser, base, tokens, home, artifacts)
        read_render = runpy.run_path(str(Path(__file__).with_name("smoke_web_read_render.py")))
        read_render["check_read_render"](browser, base, tokens, home)
        check_diffs(browser, base, tokens, home, release, artifacts)
        retire_resident_sessions(base, tokens)
        steer_attach = runpy.run_path(str(Path(__file__).with_name("smoke_web_steer_attach.py")))
        steer_attach["check_steer_attach"](browser, base, tokens, release, beta_release, gamma_release, artifacts)
        retire_resident_sessions(base, tokens)
        # Each closed tab keeps its session resident for the 90 s reconnect grace, near serve's
        # resident cap: nav-inbox reuses the M-1 root rather than starting another session.
        aborted_root = check_aborted_stream_replay(browser, base, tokens, home, release, artifacts)
        retire_resident_sessions(base, tokens, keep_ids=(aborted_root,))
        nav_inbox = runpy.run_path(str(Path(__file__).with_name("smoke_web_nav_inbox.py")))
        nav_inbox["check_nav_and_m1"](browser, base, tokens, release, live_sid=aborted_root)
        # N1 notify reclaims the same M-1 root, so keep it resident through nav-inbox.
        retire_resident_sessions(base, tokens, keep_ids=(aborted_root,))
        notify = runpy.run_path(str(Path(__file__).with_name("smoke_web_notify.py")))
        notify["check_notifications"](browser, base, tokens, artifacts, live_sid=aborted_root)
        runpy.run_path(str(Path(__file__).with_name("smoke_web_turn_error.py")))["check_turn_error"](browser, base, tokens, artifacts, live_sid=aborted_root)
        retire_resident_sessions(base, tokens)


def main(artifacts: Path) -> None:
    import zeta

    assert Path(sys.prefix) in Path(zeta.__file__).resolve().parents, "zeta must come from the installed wheel"
    artifacts.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="zeta-web-") as raw_home, offline_model() as (
        endpoint, release, child_release, nested_release, outer_resume_release, gamma_release, beta_release,
    ):
        home = Path(raw_home)
        zeta_home = home / "zeta"
        zeta_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        settings = zeta_home / "settings.toml"
        settings.write_text('enforce_approvals = true\n\n[approval]\nallow = ["bash(echo line1)", "bash(sleep 30)", "agent", "edit", "write"]\n')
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
            [str(server_path), "serve", "--web", "--provider", "ollama", "--model", "fixture:1", "--cwd", str(home), "--tools", "bash,agent,edit,write"],
            cwd=home, env=env, stdout=log, stderr=log,
        ) as server:
            try:
                tokens = discovery(home / "zeta/run/serve.ws.json", server)
                check_browser(
                    f"http://127.0.0.1:{tokens['port']}/", tokens, home, artifacts,
                    release, child_release, nested_release, outer_resume_release, gamma_release, beta_release,
                )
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
        resume_smoke = runpy.run_path(str(Path(__file__).with_name("smoke_web_resume.py")))
        resume_smoke["check_resume"](endpoint, artifacts)
    print("installed-wheel Chromium smoke passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
