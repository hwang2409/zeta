"""Smoke checks for web_push_v1 in a real browser: manifest, service worker, the push section, and launch links."""

from __future__ import annotations

import json
from pathlib import Path


def check_push(browser, base: str, artifacts: Path) -> None:
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": 1100, "height": 760})
    context.grant_permissions(["notifications"], origin=base.rstrip("/"))
    try:
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda _error: errors.append("uncaught page exception"))

        manifest = page.request.get(f"{base}manifest.webmanifest")
        assert manifest.status == 200 and manifest.headers["content-type"].startswith("application/manifest+json")
        assert json.loads(manifest.body())["display"] == "standalone"
        icon = page.request.get(f"{base}web/icon-192.png")
        assert icon.status == 200 and icon.headers["content-type"] == "image/png"

        # a tapped attention alert opens the app at the inbox
        page.goto(f"{base}#attention=a1b2c3")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
        assert "attention=" not in page.url, page.url

        # with notifications granted, the app registers its root-scope service worker
        scope = page.evaluate("""async () => {
          const registration = await Promise.race([
            navigator.serviceWorker.ready,
            new Promise((_, reject) => setTimeout(() => reject(new Error("no service worker")), 10000)),
          ]);
          return registration.scope;
        }""")
        assert scope == base, scope

        page.get_by_role("button", name="Devices").click()
        dialog = page.get_by_role("dialog", name="Devices")
        expect(dialog.get_by_role("heading", name="Notifications on this device")).to_be_visible()
        expect(dialog.get_by_role("button", name="Turn on")).to_be_enabled()
        expect(dialog.get_by_text("On iPhone and iPad this works only from the Home Screen app.")).to_be_visible()
        page.screenshot(path=str(artifacts / "push-devices.png"))
        assert not errors, errors
    finally:
        context.close()
