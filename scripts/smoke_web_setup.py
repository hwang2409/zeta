"""Smoke: New session on a home with no provider shows the server's setup recoveries, and a recovery starts a session."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

EMPTY_LIST = "No sessions on this server yet. Use New session to start one."
CLI_RECOVERIES = ("zeta login anthropic --account default", "zeta login codex --account default")


def _discovery(path: Path, server: subprocess.Popen) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"setup smoke serve exited before discovery (status {server.returncode})")
        if path.is_file():
            return json.loads(path.read_text())
        time.sleep(0.05)
    raise TimeoutError("setup smoke serve did not publish discovery")


def open_setup(page, base: str, shot: Path) -> None:
    """Open the app on an empty home, click New session, wait for the reply, take a screenshot."""
    from playwright.sync_api import expect

    page.goto(base)
    expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
    expect(page.locator("#masthead-signed-in")).to_have_text("This Mac")
    # A list load that lands after the card would hide it (a list with sessions replaces the card).
    expect(page.locator("#list-status")).not_to_have_text("Loading sessions…")
    expect(page.get_by_role("button", name="New session")).to_be_visible()
    page.get_by_role("button", name="New session").click()
    page.wait_for_function("() => document.getElementById('new-session').getAttribute('aria-disabled') !== 'true'")
    page.screenshot(path=shot, full_page=True)


def check_setup_page(page, base: str, shot: Path, *, empty: bool) -> None:
    from playwright.sync_api import expect

    open_setup(page, base, shot)
    card = page.get_by_role("region", name="Set up a provider to start a session")
    expect(card).to_be_visible()
    expect(card).to_contain_text("No provider is set up on this server.")
    commands = card.locator(".setup-command")
    expect(commands).to_have_text(list(CLI_RECOVERIES))
    for command in CLI_RECOVERIES:
        expect(card.get_by_role("button", name=f"Copy {command}")).to_be_visible()
    expect(card.get_by_role("button", name="Retry")).to_be_visible()
    expect(card.get_by_role("button", name="Start with ollama")).to_be_visible()
    # No phantom session view: the list stays, with no session header or access label.
    expect(page.locator("#session-head")).to_be_hidden()
    expect(page.locator("#access")).to_be_hidden()
    if empty:
        expect(page.locator("#list-status")).to_have_text(EMPTY_LIST)

    card.get_by_role("button", name=f"Copy {CLI_RECOVERIES[0]}").click()
    expect(card.get_by_role("status")).to_have_text("Command copied.")
    assert page.evaluate("() => navigator.clipboard.readText()") == CLI_RECOVERIES[0]

    # Retry without setup gets the same card back.
    card.get_by_role("button", name="Retry").click()
    page.wait_for_function("() => document.getElementById('new-session').getAttribute('aria-disabled') !== 'true'")
    expect(card).to_be_visible()
    expect(page.locator("#access")).to_be_hidden()

    card.get_by_role("button", name="Start with ollama").click()
    expect(page.locator("#access")).to_have_text("Live · owner")
    expect(card).to_be_hidden()
    expect(page.locator("#session-meta")).to_contain_text("ollama")
    page.screenshot(path=shot.with_name(shot.stem + "-started.png"), full_page=True)


def check_setup_guard(browser, base: str, shot: Path) -> None:
    """Server data can name only the `provider` parameter: a `serve` step for any other field is text, not a button."""
    from playwright.sync_api import expect

    injected = [[{"surface": "serve", "command": "new_session.cwd=/tmp"}]] + [
        [{"surface": "cli", "command": f"zeta login anthropic --account a{index}"}] for index in range(24)
    ]

    def route(client):
        upstream = client.connect_to_server()

        def response(raw):
            frame = json.loads(raw)
            data = (frame.get("error") or {}).get("data") or {}
            if data.get("code") == "setup_required":
                data.update(recoveries=injected, recoveries_truncated=False)
                raw = json.dumps(frame)
            client.send(raw)

        client.on_message(upstream.send)
        upstream.on_message(response)

    with browser.new_context(viewport={"width": 1440, "height": 900}) as context:
        page = context.new_page()
        page.route_web_socket("**/web/socket", route)
        open_setup(page, base, shot)
        card = page.get_by_role("region", name="Set up a provider to start a session")
        expect(card).to_be_visible()
        expect(card.get_by_role("button", name=re.compile("^Start with"))).to_have_count(0)
        expect(card.locator(".setup-command").first).to_have_text("new_session.cwd=/tmp")
        expect(card.locator(".setup-recovery")).to_have_count(20)
        expect(card).to_contain_text("The server has more setup options than it listed.")


def check_setup_list_race(browser, base: str) -> None:
    """A New session click before the first list read lands keeps the card; a later Refresh with rows replaces it."""
    from playwright.sync_api import expect

    held: list = []
    armed = {"first_list": True}

    def route(client):
        upstream = client.connect_to_server()
        holding: set = set()

        def request(raw):
            frame = json.loads(raw)
            if frame.get("method") == "state_session_groups" and armed["first_list"]:
                armed["first_list"] = False
                holding.add(frame["id"])
            upstream.send(raw)

        def response(raw):
            frame = json.loads(raw)
            if frame.get("id") in holding:
                holding.discard(frame["id"])
                held.append((client, raw))
                return
            client.send(raw)

        client.on_message(request)
        upstream.on_message(response)

    with browser.new_context(viewport={"width": 1440, "height": 900}) as context:
        page = context.new_page()
        page.route_web_socket("**/web/socket", route)
        page.goto(base)
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        page.wait_for_function("() => document.getElementById('list-status').textContent === 'Loading sessions…'")
        page.get_by_role("button", name="New session").click()
        card = page.get_by_role("region", name="Set up a provider to start a session")
        expect(card).to_be_visible(timeout=15000)
        deadline = time.monotonic() + 15
        while not held and time.monotonic() < deadline:
            page.wait_for_timeout(50)
        client, raw = held.pop()
        client.send(raw)
        expect(page.locator("#list-status")).to_have_text(re.compile(r"^\d+ sessions?\b"), timeout=15000)
        expect(card).to_be_visible()
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(card).to_be_hidden(timeout=15000)


def check_setup(browser, artifacts: Path) -> None:
    """Serve with no provider (own temp home, so the main smoke's resident sessions are untouched)."""
    shots = artifacts / "setup"
    shots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="zeta-web-setup-") as raw_home:
        home = Path(raw_home)
        zeta_home = home / "zeta"
        zeta_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        server_path = Path(sys.executable).with_name("zeta")
        env = {
            "HOME": str(home),
            "ZETA_HOME": str(zeta_home),
            "PATH": f"{server_path.parent}:/usr/bin:/bin",
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_CACHE_HOME": str(home / "cache"),
            "OLLAMA_HOST": os.environ["OLLAMA_HOST"],
        }
        with (home / "serve.log").open("w") as log, subprocess.Popen(
            [str(server_path), "serve", "--web", "--cwd", str(home)],
            cwd=home, env=env, stdout=log, stderr=log,
        ) as server:
            try:
                tokens = _discovery(zeta_home / "run/serve.ws.json", server)
                base = f"http://127.0.0.1:{tokens['port']}/"
                for index, (name, viewport, scheme) in enumerate((
                    ("light-1440", {"width": 1440, "height": 900}, "light"),
                    ("dark-390", {"width": 390, "height": 844}, "dark"),
                )):
                    with browser.new_context(
                        viewport=viewport, color_scheme=scheme, permissions=["clipboard-read", "clipboard-write"],
                    ) as context:
                        page = context.new_page()
                        errors = []
                        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
                        check_setup_page(page, base, shots / f"{name}-setup.png", empty=index == 0)
                        assert not errors, errors
                check_setup_guard(browser, base, shots / "guard-setup.png")
                check_setup_list_race(browser, base)
                log_text = (home / "serve.log").read_text()
                if any(tokens[key] in log_text for key in ("controller_token", "observer_token")):
                    raise AssertionError("setup smoke serve printed a credential")
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
