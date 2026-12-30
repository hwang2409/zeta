"""CI only: drive the installed zeta wheel in Chromium with a synthetic home."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


def discovery(path: Path, server: subprocess.Popen) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"serve exited before discovery (status {server.returncode})")
        if path.is_file():
            return json.loads(path.read_text())
        time.sleep(0.05)
    raise TimeoutError("serve did not publish discovery")


def _seed_sessions(zeta_home: Path, user_home: Path) -> None:
    from zeta.core.session import SessionManager
    from zeta.project_registry import ProjectRegistry

    project = ProjectRegistry(zeta_home / "projects").create_project("smoke", "smoke")
    manager = SessionManager(zeta_home, user_home=user_home)
    for number in range(21):
        opened = manager.create(
            provider="codex", model="offline", cwd=user_home, auto_project=False,
            project_id=project.project_id if number == 0 else None,
            name=f"Catalog fixture {number + 1:02d}",
        )
        opened.store.close()


def seed(zeta_home: Path, user_home: Path) -> None:
    # Sync Playwright owns a running asyncio loop on this thread; run storage setup off-loop.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(_seed_sessions, zeta_home, user_home).result()


def check_browser(base: str, tokens: dict, home: Path, artifacts: Path) -> None:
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
        expect(page.locator("#role")).to_have_text("Controller · no session attached")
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


def main(artifacts: Path) -> None:
    import zeta

    assert Path(sys.prefix) in Path(zeta.__file__).resolve().parents, "zeta must come from the installed wheel"
    artifacts.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="zeta-web-") as raw_home:
        home = Path(raw_home)
        server_path = Path(sys.executable).with_name("zeta")
        env = {
            "HOME": str(home), "ZETA_HOME": str(home / "zeta"),
            "PATH": f"{server_path.parent}:/usr/bin:/bin",
            "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(home / "cache"),
        }
        os.environ.update(env)
        with (home / "serve.log").open("w") as log, subprocess.Popen(
            [str(server_path), "serve", "--web", "--provider", "codex", "--cwd", str(home)],
            cwd=home, env=env, stdout=log, stderr=log,
        ) as server:
            try:
                tokens = discovery(home / "zeta/run/serve.ws.json", server)
                check_browser(f"http://127.0.0.1:{tokens['port']}/", tokens, home, artifacts)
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
