"""Smoke: devices view and sign-out (4401), live tab driven into refusal via allowed_logins + serve restart,
reconnect UX, and styled 403 pages."""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

PROXY_HOST = "smoke.tail123.ts.net"
WRONG_LOCAL_HOST = "wrong.local"
TAILNET_LOGIN = "alice@example.com"
SMOKE_NODE = "nSmoke1CNTRL"
# a stand-in `tailscale` CLI on serve's PATH: whois names the proxy's client address as one tailnet node
_FAKE_TAILSCALE = f"""#!/bin/sh
if [ "$1" = whois ] && [ "$2" = --json ] && [ "$3" = 100.64.0.9 ]; then
  printf '%s\\n' '{{"Node": {{"StableID": "{SMOKE_NODE}", "ComputedName": "smoke-phone"}}, "UserProfile": {{"LoginName": "{TAILNET_LOGIN}"}}}}'
  exit 0
fi
exit 1
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_self_signed(directory: Path, hostname: str) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostname)])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(hostname)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path = directory / "cert.pem"
    key_path = directory / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


class _TailscaleProxy:
    """Minimal TLS reverse proxy modeling Tailscale Serve: injects Tailscale-User-Login without touching CSP."""

    def __init__(self, cert_dir: Path, upstream_port: int, login: str) -> None:
        self.upstream_port = upstream_port
        self.login = login
        self.port = _free_port()
        cert_path, key_path = _write_self_signed(cert_dir, PROXY_HOST)
        self._ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._ssl.load_cert_chain(str(cert_path), str(key_path))
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.Server | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        if not self._ready.wait(timeout=10):
            raise TimeoutError("tailscale test proxy did not start")

    def stop(self) -> None:
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._stop_on_loop)
        self._thread.join(timeout=5)

    def _stop_on_loop(self) -> None:
        if self._server is not None:
            self._server.close()
        if self._loop is not None:
            self._loop.stop()

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            self._server = loop.run_until_complete(
                asyncio.start_server(self._handle, "127.0.0.1", self.port, ssl=self._ssl)
            )
            self._ready.set()
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10)
            lines = head[:-4].split(b"\r\n")
            if not lines:
                return
            is_upgrade = any(line.lower().startswith(b"upgrade:") for line in lines[1:])
            filtered = [
                line for line in lines[1:]
                if not line.lower().startswith((b"tailscale-user-login:", b"x-forwarded-for:"))
                and (is_upgrade or not line.lower().startswith(b"connection:"))
            ]
            if not is_upgrade:
                filtered.append(b"Connection: close")
            filtered.append(f"Tailscale-User-Login: {self.login}".encode())
            filtered.append(b"X-Forwarded-For: 100.64.0.9")
            payload = b"\r\n".join([lines[0], *filtered]) + b"\r\n\r\n"
            try:
                upstream_reader, upstream_writer = await asyncio.wait_for(
                    asyncio.open_connection("127.0.0.1", self.upstream_port), timeout=5
                )
            except OSError:
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return
            upstream_writer.write(payload)
            await upstream_writer.drain()

            async def pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
                try:
                    while chunk := await src.read(16384):
                        dst.write(chunk)
                        await dst.drain()
                except OSError:
                    pass
                finally:
                    try:
                        if dst.can_write_eof():
                            dst.write_eof()
                        else:
                            dst.close()
                    except (OSError, NotImplementedError, AttributeError):
                        pass

            await asyncio.gather(pipe(reader, upstream_writer), pipe(upstream_reader, writer))
        except (asyncio.IncompleteReadError, TimeoutError, OSError, asyncio.LimitOverrunError):
            pass
        finally:
            writer.close()
            if upstream_writer is not None:
                upstream_writer.close()


def _wait_discovery(path: Path, server: subprocess.Popen, expected_port: int) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"access smoke serve exited before discovery (status {server.returncode})")
        if path.is_file():
            try:
                data = json.loads(path.read_text())
            except ValueError:
                data = {}
            if data.get("port") == expected_port:
                return data
        time.sleep(0.05)
    raise TimeoutError("access smoke serve did not publish discovery")


def _stop_serve(server: subprocess.Popen | None) -> None:
    if server is None or server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=5)


def check_live_refusal_and_ux(playwright, artifacts: Path) -> None:
    """Verify M1 (live-tab refusal through real CSP), M2, m1-m5, n1/n2/n4 against an installed wheel serve."""
    from playwright.sync_api import expect

    shots = artifacts / "access-ux"
    shots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="zeta-web-access-") as raw_home:
        home = Path(raw_home)
        zeta_home = home / "zeta"
        zeta_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        serve_port = _free_port()
        proxy = _TailscaleProxy(home, serve_port, TAILNET_LOGIN)
        proxy.start()
        proxy_origin = f"https://{PROXY_HOST}:{proxy.port}"
        server_path = Path(sys.executable).with_name("zeta")
        fake_bin = home / "bin"
        fake_bin.mkdir()
        (fake_bin / "tailscale").write_text(_FAKE_TAILSCALE)
        (fake_bin / "tailscale").chmod(0o755)
        env = {
            "HOME": str(home),
            "ZETA_HOME": str(zeta_home),
            "PATH": f"{fake_bin}:{server_path.parent}:/usr/bin:/bin",
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_CACHE_HOME": str(home / "cache"),
        }
        if "OLLAMA_HOST" in os.environ:
            env["OLLAMA_HOST"] = os.environ["OLLAMA_HOST"]

        def start_serve(log_name: str) -> subprocess.Popen:
            with (home / log_name).open("w") as log:
                proc = subprocess.Popen(
                    [str(server_path), "serve", "--web", "--ws", str(serve_port), "--web-origin", proxy_origin,
                     "--cwd", str(home)],
                    cwd=home, env=env, stdout=log, stderr=log,
                )
            _wait_discovery(zeta_home / "run/serve.ws.json", proc, serve_port)
            return proc

        (zeta_home / "settings.toml").write_text(f'[web]\nallowed_logins = ["{TAILNET_LOGIN}"]\n')
        server: subprocess.Popen | None = None
        try:
            server = start_serve("serve-1.log")
            with (
                playwright.chromium.launch(
                    args=[f"--host-resolver-rules=MAP {PROXY_HOST} 127.0.0.1, MAP {WRONG_LOCAL_HOST} 127.0.0.1"]
                ) as browser,
                browser.new_context(
                    viewport={"width": 1280, "height": 800}, ignore_https_errors=True
                ) as context,
            ):
                page = context.new_page()
                csp_errors: list[str] = []
                page_errors: list[str] = []
                page.on(
                    "console",
                    lambda msg: csp_errors.append(msg.text)
                    if "Content Security Policy" in msg.text else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                page.goto(f"{proxy_origin}/")
                expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
                # m1: visible "Signed in as <login>" prefix and full login title
                expect(page.locator("#identity-toggle")).to_have_text(f"Signed in as {TAILNET_LOGIN}")
                # n1: initial programmatic focus lands on #catalog-title without painting a focus ring
                expect(page.locator("#catalog-title")).to_be_focused()
                assert page.evaluate("() => getComputedStyle(document.activeElement).outlineStyle") == "none"
                # n-new-7: the full login is one tap away (no hover-only title).
                page.locator("#identity-toggle").click()
                expect(page.locator("#identity-login")).to_have_text(TAILNET_LOGIN)
                page.keyboard.press("Escape")
                expect(page.locator("#identity-panel")).to_be_hidden()
                # m5: no .rail element in the DOM
                assert page.locator(".rail").count() == 0
                # n4: alerts-status (when shown) aligns flush-left with .bar
                bar_left = page.locator(".bar").evaluate("el => el.getBoundingClientRect().left")
                alerts_left = page.locator("#alerts-status").evaluate(
                    "el => { const line = el.parentElement; const wasHidden = line.hidden; const prev = el.textContent;"
                    " line.hidden = false; el.textContent = 'Browser alerts are blocked for this site.';"
                    " const left = line.getBoundingClientRect().left;"
                    " line.hidden = wasHidden; el.textContent = prev; return left; }"
                )
                assert abs(alerts_left - bar_left) < 1.5, f"alerts-status misaligned: {alerts_left} vs {bar_left}"

                # Devices: the masthead opens the list; signing this device out closes its socket with 4401,
                # shows the signed-out page with no retry loop, and allowing it again restores access.
                page.locator("#identity-toggle").click()
                page.locator("#open-devices").click()
                expect(page.locator("#devices")).to_be_visible()
                rows = page.locator("#devices-rows .device-row")
                expect(rows).to_have_count(2)
                # Seen from a tailnet device, the Mac is named by its host, not "This Mac".
                expect(rows.nth(0)).to_contain_text("smoke (the Mac running zeta)")
                expect(rows.nth(0)).to_contain_text("Cannot be signed out")
                phone = page.locator(f'#devices-rows [data-device="{SMOKE_NODE}"]')
                expect(phone).to_contain_text("smoke-phone")
                expect(phone).to_contain_text("This device")
                expect(phone).to_contain_text(TAILNET_LOGIN)
                page.screenshot(path=shots / "devices.png")
                phone.get_by_role("button", name="Sign out").click()
                expect(phone).to_contain_text("Sign out this device?")
                expect(phone.get_by_role("button", name="Sign out")).to_be_focused()
                opened: list[str] = []
                page.on("websocket", lambda ws: opened.append(ws.url))
                phone.get_by_role("button", name="Sign out").click()
                expect(page.locator("#refused")).to_be_visible(timeout=15000)
                expect(page.locator("#refused-title")).to_have_text("Signed out")
                expect(page.locator("#refused-text")).to_have_text(
                    "This device was signed out on smoke. Ask the owner to allow it again."
                )
                expect(page.locator("#devices")).to_be_hidden()
                page.screenshot(path=shots / "signed-out.png")
                page.wait_for_timeout(3000)
                assert not opened, f"a signed-out tab reconnected: {opened}"
                signed_out = page.reload()
                assert signed_out is not None and signed_out.status == 403
                expect(page.get_by_role("heading", name="Signed out")).to_be_visible()
                expect(page.locator("main")).to_contain_text("This device was signed out on smoke.")
                page.screenshot(path=shots / "server-403-signed-out.png")
                subprocess.run(
                    [str(server_path), "serve", "devices", "allow", SMOKE_NODE],
                    env=env, check=True, capture_output=True, timeout=30,
                )
                page.goto(f"{proxy_origin}/")
                expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)

                # An open Devices list follows changes made elsewhere (here the CLI), and keeps the
                # keyboard place after an action.
                local = context.new_page()
                local.goto(f"http://127.0.0.1:{serve_port}/")
                expect(local.locator("#connection")).to_have_text("Connected", timeout=15000)
                local.locator("#identity-toggle").click()
                local.locator("#open-devices").click()
                expect(local.locator("#devices-rows .device-row").first).to_contain_text("This Mac")
                local_phone = local.locator(f'#devices-rows [data-device="{SMOKE_NODE}"]')
                expect(local_phone.get_by_role("button", name="Sign out")).to_be_visible(timeout=15000)
                subprocess.run(
                    [str(server_path), "serve", "devices", "revoke", SMOKE_NODE],
                    env=env, check=True, capture_output=True, timeout=30,
                )
                expect(local_phone.get_by_role("button", name="Allow again")).to_be_visible(timeout=12000)
                local_phone.get_by_role("button", name="Allow again").click()
                expect(local_phone.get_by_role("button", name="Sign out")).to_be_focused(timeout=15000)
                local.close()
                expect(page.locator("#refused")).to_be_visible(timeout=15000)
                page.goto(f"{proxy_origin}/")
                expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
                assert not csp_errors, f"unexpected CSP errors: {csp_errors}"
                assert not page_errors, f"unexpected page errors: {page_errors}"

                # Stop serve to check m3 (identity kept), m4 (Retry now keeps focus), m5 (masthead banner),
                # M2 (visible cap <= 5 s), and n2 (neutral severity).
                heading_top = page.locator("#catalog-title").bounding_box()["y"]
                search_box = page.locator("#session-search").bounding_box()
                _stop_serve(server)
                server = None
                expect(page.locator("#connection-banner")).to_be_visible(timeout=15000)
                # n-new-3/4: the banner floats full width under the masthead; nothing under it moves or hides.
                assert page.locator("#catalog-title").bounding_box()["y"] == heading_top
                assert page.locator("#session-search").bounding_box() == search_box
                banner_box = page.locator("#connection-banner").bounding_box()
                assert banner_box["x"] == 0 and banner_box["width"] == page.viewport_size["width"], banner_box
                expect(page.locator("#connection-error")).to_have_attribute("aria-live", "polite")
                expect(page.locator("#masthead-signed-in")).to_have_text(f"{TAILNET_LOGIN} · reconnecting")
                expect(page.locator("#connection-banner")).to_have_attribute("data-severity", "transient")
                expect(page.locator("#list-status")).to_have_text("Offline · waiting to reconnect.")
                retry_btn = page.locator("#reconnect")
                expect(retry_btn).to_be_visible()
                retry_btn.focus()
                retry_btn.click()
                # m4: focus must remain on Retry now during and after the failed retry attempt (never <body>)
                expect(retry_btn).to_be_focused()
                expect(retry_btn).to_have_attribute("aria-disabled", "false", timeout=10000)
                expect(retry_btn).to_be_focused()
                notice = page.locator(".connection-notice").inner_text()
                assert "Retrying in " in notice and not any(
                    f"Retrying in {n} s" in notice for n in range(6, 31)
                ), f"visible backoff exceeded 5 s: {notice!r}"
                page.screenshot(path=shots / "offline-banner.png")
                # n-new-2: Retry now is a 44 px target on a phone.
                desktop_size = page.viewport_size
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.locator("#reconnect").bounding_box()["height"] >= 44
                page.set_viewport_size(desktop_size)

                # M1: change allowed_logins to exclude TAILNET_LOGIN and restart serve while tab stays open.
                (zeta_home / "settings.toml").write_text('[web]\nallowed_logins = ["nobody@example.com"]\n')
                server = start_serve("serve-2.log")
                # Live tab must detect 403 via fetch("/") under real CSP and show #refused.
                expect(page.locator("#refused")).to_be_visible(timeout=15000)
                expect(page.locator("#refused-title")).to_have_text("Access limited")
                expect(page.locator("#refused-login")).to_contain_text(TAILNET_LOGIN)
                expect(page.locator("#refused-login")).to_contain_text("[web] allowed_logins")
                expect(page.locator("#refused-retry")).to_be_focused()
                # n-new-5/6: same words as the server page, the refusal title, and no skip link to a hidden page.
                expect(page.locator("#refused-login")).to_contain_text(f"You are signed in to the tailnet as {TAILNET_LOGIN}.")
                expect(page).to_have_title("Access limited · zeta")
                expect(page.locator("#skip")).to_be_hidden()
                # n-new-1: the card keeps a side inset at 390 px.
                page.set_viewport_size({"width": 390, "height": 844})
                refused_box = page.locator("#refused").bounding_box()
                assert refused_box["x"] >= 16 and refused_box["x"] + refused_box["width"] <= 390 - 16, refused_box
                page.set_viewport_size(desktop_size)
                assert not csp_errors, f"unexpected CSP errors: {csp_errors}"
                assert not page_errors, f"unexpected page errors: {page_errors}"
                page.screenshot(path=shots / "live-refused.png")

                # m2: direct load of the server 403 page loads /web/refused.css and styles Retry as a button.
                css_statuses: list[int] = []
                page.on(
                    "response",
                    lambda resp: css_statuses.append(resp.status) if resp.url.endswith("/web/refused.css") else None,
                )
                reloaded = page.reload()
                assert reloaded is not None and reloaded.status == 403
                expect(page.get_by_role("heading", name="Access limited")).to_be_visible()
                expect(page.locator("main")).to_contain_text(TAILNET_LOGIN)
                expect(page.locator("main")).to_contain_text("[web] allowed_logins")
                retry_link = page.get_by_role("link", name="Retry")
                expect(retry_link).to_be_visible()
                # 304: the signed-out page above already loaded it, so the browser revalidates its copy
                assert css_statuses in ([200], [304]), f"expected /web/refused.css 200 or 304, got {css_statuses}"
                assert page.evaluate("() => getComputedStyle(document.querySelector('a.button')).textDecorationLine") == "none"
                assert not csp_errors, f"unexpected CSP errors on 403 page: {csp_errors}"
                page.screenshot(path=shots / "server-403-tailnet.png")

                # m2: wrong local host 403 page points the user to http://127.0.0.1:<port>/.
                wrong = page.goto(f"http://{WRONG_LOCAL_HOST}:{serve_port}/")
                assert wrong is not None and wrong.status == 403
                expect(page.locator("main")).to_contain_text(f"http://127.0.0.1:{serve_port}/")
                expect(page.locator("main")).not_to_contain_text(TAILNET_LOGIN)
                page.screenshot(path=shots / "server-403-wrong-host.png")
        finally:
            _stop_serve(server)
            proxy.stop()
    print("access-ux smoke: live-tab refusal, reconnect UX, and styled 403 pages passed")
