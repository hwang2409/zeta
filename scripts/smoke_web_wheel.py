"""CI only: drive the installed zeta wheel in Chromium with a synthetic home."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from playwright.sync_api import expect, sync_playwright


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
    child_release = Event()

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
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
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            messages = request["messages"]
            newest_inputs = []
            for item in reversed(messages):
                if item["role"] in {"assistant", "tool"}:
                    break
                if item["role"] == "user":
                    newest_inputs.append(item.get("content", ""))
            prompt = next((marker for marker in (
                "Start child fixture", "First child fixture", "Nested child fixture",
            ) if any(marker in text.splitlines() for text in newest_inputs)), None)
            tools = {entry["function"]["name"] for entry in request.get("tools", [])}
            try:
                if prompt in {"Start child fixture", "First child fixture"}:
                    task = "First child fixture" if prompt == "Start child fixture" else "Nested child fixture"
                    self.frame({"tool_calls": [{"function": {"name": "agent", "arguments": {
                        "prompt": task, "description": task, "background": prompt == "Start child fixture",
                        "preset": "web-smoke" if prompt == "Start child fixture" else "general",
                    }}}]}, True)
                    return
                if prompt == "Nested child fixture":
                    self.frame({"content": "Nested child transcript fixture"}, True)
                    return
                if "finish" in tools:
                    self.frame({"content": "First child transcript fixture"}, False)
                    child_release.wait(50)
                    self.frame({"tool_calls": [{"function": {"name": "finish", "arguments": {
                        "status": "done", "summary": "Synthetic child finished",
                    }}}]}, True)
                    return
                self.wfile.write(b'{"message":{"content":"Fixture reply: "},"done":false}\n')
                self.wfile.flush()
                release.wait(15)
                self.wfile.write(b'{"message":{"content":"complete"},"done":true,"done_reason":"stop"}\n')
            except (BrokenPipeError, ConnectionResetError):
                pass


        def frame(self, message, done):
            self.wfile.write(json.dumps({"message": message, "done": done, "done_reason": "stop"}).encode() + b"\n")
            self.wfile.flush()

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", release, child_release
        finally:
            release.set()
            child_release.set()
            server.shutdown()
            thread.join(timeout=5)


def check_replay(browser, base, tokens, release, artifacts):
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
        assert page.locator("#entries .entry-text").all_text_contents() == ["Synthetic replay\nexactly once", "Fixture reply: complete"]
        draft.fill("Local draft")
        page.screenshot(path=artifacts / "04-live-light.png")
        page.set_viewport_size({"width": 390, "height": 820})
        page.emulate_media(color_scheme="dark")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.screenshot(path=artifacts / "05-live-narrow-dark.png")


def check_children(browser, base, tokens, child_release, artifacts):
    with browser.new_context(viewport={"width": 1160, "height": 760}, color_scheme="light") as context:
        def connect(role="controller"):
            page = context.new_page()
            page.goto(base)
            page.get_by_label("Connect as").select_option(role)
            field = page.get_by_label("Serve token")
            field.fill(tokens[f"{role}_token"])
            field.press("Enter")
            return page

        owner = connect()
        owner.get_by_role("button", name="New session").click()
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        root = owner.locator("#session-meta").inner_text().split(" · ")[0]
        owner.get_by_role("textbox", name="Message").fill("Start child fixture")
        owner.get_by_role("button", name="Send", exact=True).click()
        owner.get_by_role("button", name="Child agents").press("Enter")
        outer = owner.get_by_role("button", name="First child fixture", exact=True)
        try:
            expect(outer).to_be_visible(timeout=15000)
        except AssertionError as error:
            raise AssertionError(owner.locator("#entries").text_content()) from error
        nested = owner.get_by_role("button", name="Nested child fixture", exact=True)
        outer.click()
        try:
            expect(nested).to_be_visible(timeout=12000)
        except AssertionError as error:
            raise AssertionError(owner.locator("#child-entries").text_content()) from error
        toggle = owner.get_by_role("button", name="Nested runs under First child fixture")
        assert nested.evaluate("el => Boolean(el.closest('li').parentElement.closest('li'))"), owner.locator("#child-tree").inner_text()
        toggle.press("Space")
        expect(nested).to_be_hidden()
        toggle.press("Enter")
        expect(nested).to_be_visible()
        nested.press("Enter")
        expect(owner.locator("#child-title")).to_be_focused()
        expect(owner.locator("#child-entries")).to_contain_text("Nested child transcript fixture")
        expect(owner.locator("#child-entries")).not_to_contain_text("Start child fixture")
        expect(owner.get_by_role("button", name="Send follow-up")).to_be_hidden()
        owner.screenshot(path=artifacts / "06-child-tree-light.png")
        outer.click()
        draft = owner.get_by_role("textbox", name="Follow-up to this child")
        expect(owner.locator("#child-send-scope")).to_have_text("Queues at the child’s next safe point.")
        draft.fill("Synthetic follow-up")
        draft.press("Control+Enter")
        expect(owner.locator("#child-send-status")).to_have_text("Follow-up queued for this child.")
        expect(draft).to_have_value("")

        participant = connect()
        participant.locator("#rows li").filter(has_text=root).get_by_role("button").click()
        participant.get_by_role("button", name="Join live work").click()
        expect(participant.locator("#access")).to_have_text("Live · participant")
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
        expect(participant.locator("#entries")).to_contain_text("Participant retained root writes")
        participant.close()

        observer = connect("observer")
        observer.locator("#rows li").filter(has_text=root).get_by_role("button").click()
        observer.get_by_role("button", name="Child agents").click()
        observer.get_by_role("button", name="First child fixture", exact=True).click()
        observer.get_by_role("button", name="Nested child fixture", exact=True).click()
        expect(observer.locator("#child-send-scope")).to_contain_text("Observer · read-only")
        expect(observer.locator("#child-entries")).to_contain_text("Nested child transcript fixture")
        observer.close()
        child_release.set()
        expect(owner.locator("#child-state")).to_contain_text("completed", timeout=15000)
        owner.set_viewport_size({"width": 390, "height": 820})
        owner.emulate_media(color_scheme="dark")
        assert owner.evaluate("document.documentElement.scrollWidth === innerWidth")
        owner.screenshot(path=artifacts / "07-child-detail-narrow-dark.png")
        owner.get_by_role("button", name="Child tree", exact=True).press("Enter")
        expect(outer).to_be_focused()
        expect(owner.locator("#child-detail")).to_be_hidden()


def seed(zeta_home: Path, user_home: Path) -> None:
    from zeta.core.session import SessionManager

    manager = SessionManager(zeta_home, user_home=user_home)
    for number in range(21):
        opened = manager.create(
            provider="codex", model="offline", cwd=user_home, auto_project=False,
            name=f"Catalog fixture {number + 1:02d}",
        )
        opened.store.close()


def check_browser(base: str, tokens: dict, home: Path, artifacts: Path, release: Event, child_release: Event) -> None:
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
        expect(page.locator("#list-status")).to_have_text("No sessions on this server yet.")
        page.get_by_role("button", name="Disconnect").click()
        expect(token).to_be_focused()

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(seed, home / "zeta", home).result(timeout=15)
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
        check_children(browser, base, tokens, child_release, artifacts)


def main(artifacts: Path) -> None:
    import zeta

    assert Path(sys.prefix) in Path(zeta.__file__).resolve().parents, "zeta must come from the installed wheel"
    artifacts.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="zeta-web-") as raw_home, offline_model() as (endpoint, release, child_release):
        home = Path(raw_home)
        server_path = Path(sys.executable).with_name("zeta")
        env = {
            "HOME": str(home), "ZETA_HOME": str(home / "zeta"),
            "PATH": f"{server_path.parent}:/usr/bin:/bin",
            "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(home / "cache"),
        }
        profiles = home / "zeta" / "agents"
        profiles.mkdir(parents=True)
        (profiles / "web-smoke.md").write_text(
            "---\nname: web-smoke\ndescription: synthetic browser child\n"
            "accepts_follow_ups: true\nexplicit_finish: true\n---\nSynthetic browser child.\n"
        )
        env["OLLAMA_HOST"] = endpoint
        os.environ.update(env)
        with (home / "serve.log").open("w") as log, subprocess.Popen(
            [str(server_path), "serve", "--web", "--provider", "ollama", "--model", "fixture:1", "--cwd", str(home)],
            cwd=home, env=env, stdout=log, stderr=log,
        ) as server:
            try:
                tokens = discovery(home / "zeta/run/serve.ws.json", server)
                check_browser(f"http://127.0.0.1:{tokens['port']}/", tokens, home, artifacts, release, child_release)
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
