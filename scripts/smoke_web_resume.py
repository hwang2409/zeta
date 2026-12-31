"""Smoke: R1 resume candidates panel on a fixture home with a parked root and unfinished child."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


def _discovery(path: Path, server: subprocess.Popen) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"resume smoke serve exited before discovery (status {server.returncode})")
        if path.is_file():
            return json.loads(path.read_text())
        time.sleep(0.05)
    raise TimeoutError("resume smoke serve did not publish discovery")


def _seed_parked_root(zeta_home: Path, user_home: Path) -> str:
    from zeta.core.session import SessionManager
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        ToolCall,
        with_message_origin,
    )

    opened = SessionManager(zeta_home, user_home=user_home).create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False, name="Parked resume fixture",
    )
    sid = opened.metadata.session_id
    try:
        opened.store.append_message(with_message_origin(
            Message(MessageRole.USER, [TextContent("Parked root prompt")]), MessageOrigin.USER,
        ))
        opened.store.append_message(Message(MessageRole.ASSISTANT, [TextContent("Delegated to child worker.")]))
        index = opened.store.allocate_agent_index()
        handle = f"{sid}:{index}"
        call = ToolCall(f"call-{index}", "agent", {"prompt": "CHILD_FINISH_OK please"})
        child_dir = opened.store.session_dir / "agents" / str(index)
        resume_descriptor = {
            "account_pins": "pending",
            "background": True,
            "cwd": str(user_home),
            "depth": 1,
            "description": "Unfinished resume worker",
            "effective_max_turns": None,
            "explicit_finish": False,
            "follow_up": False,
            "model": "fixture:1",
            "preset": {
                "accepts_follow_ups": False,
                "allow_delegation": False,
                "explicit_finish": False,
                "max_child_depth": None,
                "max_turns": None,
                "name": "general",
                "preamble": "",
                "prompt_suffix": "",
                "source": "builtin",
                "tool_names": None,
            },
            "provider": "ollama",
            "requested_max_turns": None,
            "requested_model": None,
            "selected_accounts": {},
        }
        opened.store.register_agent_child(
            call,
            child_session_path=str(child_dir),
            description="Unfinished resume worker",
            background=True,
            child_instance_id=handle,
            resume=resume_descriptor,
        )
        with ConversationStore(opened.store.session_dir / "agents", session_id=str(index), cwd=user_home) as child:
            child.mark_agent_parent(call.id)
            child.start_agent_lifecycle(
                model="fixture:1",
                handle=handle,
                started_at="2026-12-30T08:00:00+00:00",
                depth=1,
                agent_type="general",
                description="Unfinished resume worker",
            )
            child.append_message(with_message_origin(
                Message(MessageRole.USER, [TextContent("CHILD_FINISH_OK please")]), MessageOrigin.USER,
            ))
    finally:
        opened.store.close()
    return sid


def check_resume(endpoint: str, artifacts: Path) -> None:
    from playwright.sync_api import expect, sync_playwright

    shots = artifacts / "r1-resume"
    shots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="zeta-web-resume-") as raw_home:
        home = Path(raw_home)
        zeta_home = home / "zeta"
        zeta_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            sid = pool.submit(_seed_parked_root, zeta_home, home).result(timeout=15)

        server_path = Path(sys.executable).with_name("zeta")
        env = {
            "HOME": str(home),
            "ZETA_HOME": str(zeta_home),
            "PATH": f"{server_path.parent}:/usr/bin:/bin",
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_CACHE_HOME": str(home / "cache"),
            "OLLAMA_HOST": endpoint,
        }
        with (home / "serve.log").open("w") as log, subprocess.Popen(
            [str(server_path), "serve", "--web", "--provider", "ollama", "--model", "fixture:1", "--cwd", str(home), "--tools", "agent"],
            cwd=home, env=env, stdout=log, stderr=log,
        ) as server:
            try:
                tokens = _discovery(zeta_home / "run/serve.ws.json", server)
                base = f"http://127.0.0.1:{tokens['port']}/"
                with sync_playwright() as playwright, playwright.chromium.launch() as browser:
                    # 1. Observer gets no Resume panel.
                    with browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="light") as ctx:
                        page = ctx.new_page()
                        errors = []
                        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
                        page.goto(base)
                        page.get_by_label("Connect as").select_option("observer")
                        token = page.get_by_label("Serve token")
                        token.fill(tokens["observer_token"])
                        token.press("Enter")
                        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
                        expect(page.locator("#role")).to_have_text("Observer · read-only")
                        expect(page.locator("#rows .session-select")).to_have_count(1, timeout=15000)
                        expect(page.locator("#resume-panel")).to_be_hidden()
                        assert not errors, errors

                    # 2. Controller sees the parked root row in Resume panel (dark narrow snapshot too).
                    with browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark") as ctx:
                        page = ctx.new_page()
                        errors = []
                        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
                        page.goto(base)
                        token = page.get_by_label("Serve token")
                        token.fill(tokens["controller_token"])
                        token.press("Enter")
                        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
                        panel = page.locator("#resume-panel")
                        expect(panel).to_be_visible(timeout=15000)
                        expect(panel.locator(".resume-row")).to_have_count(1)
                        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                        page.screenshot(path=shots / "resume-panel-390-dark.png")
                        assert not errors, errors

                    # 3. Controller sees one row, verifies module edge cases, and Resume opens the session.
                    with browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="light") as ctx:
                        page = ctx.new_page()
                        errors = []
                        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
                        page.goto(base)
                        token = page.get_by_label("Serve token")
                        token.fill(tokens["controller_token"])
                        token.press("Enter")
                        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
                        panel = page.locator("#resume-panel")
                        expect(panel).to_be_visible(timeout=15000)
                        expect(panel.locator("#resume-title")).to_have_text("Resume 1 session")
                        expect(panel.locator("#resume-disclosure")).not_to_have_attribute("open", "")
                        panel.locator("#resume-title").click()
                        expect(panel.locator("#resume-help")).to_be_visible()
                        expect(panel.locator(".resume-row")).to_have_count(1)
                        expect(panel.locator(".resume-name")).to_have_text("Parked resume fixture")
                        expect(panel).to_contain_text("1 unfinished child")
                        expect(panel).to_contain_text("Latest: Unfinished resume worker")
                        expect(panel.locator("#resume-more")).to_be_hidden()
                        page.screenshot(path=shots / "resume-panel-1280-light.png")

                        # Direct resume.js edge-case checks: complete:false, >3 cap, sessionTitle fallback, no-feature, empty.
                        edge = page.evaluate("""async () => {
                          const {resumeView} = await import("/web/resume.js");
                          const host = document.createElement("section");
                          host.id = "resume-panel-test";
                          const orig = document.getElementById("resume-panel");
                          const savedId = orig.id;
                          orig.id = "resume-panel-orig";
                          host.id = "resume-panel";
                          document.body.append(host);
                          try {
                            const view = resumeView(() => {});
                            // Server without feature -> stays hidden and never calls RPC.
                            let calls = 0;
                            view.attach({
                              connected: true, role: "controller",
                              features: [], requests: [],
                              rpc: { call: async () => { calls++; return {sessions: [], complete: true}; } },
                            });
                            await Promise.resolve();
                            const noFeatureHidden = host.hidden && calls === 0;

                            // 4 rows + complete:false + empty name fallback -> capped at 3 + "More in the session list."
                            view.attach({
                              connected: true, role: "controller",
                              features: ["resume_candidates_v1"], requests: ["resume_candidates"],
                              rpc: {
                                call: async () => ({
                                  sessions: [
                                    {session_id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", name: "", updated_at: "2026-12-30T08:00:00+00:00", unfinished_children: 2, latest_child: "worker-a"},
                                    {session_id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", name: "Second", updated_at: "2026-12-30T07:00:00+00:00", unfinished_children: 1, latest_child: "worker-b"},
                                    {session_id: "cccccccccccccccccccccccccccccccc", name: "Third", updated_at: "2026-12-30T06:00:00+00:00", unfinished_children: 3, latest_child: "worker-c"},
                                    {session_id: "dddddddddddddddddddddddddddddddd", name: "Fourth", updated_at: "2026-12-30T05:00:00+00:00", unfinished_children: 1, latest_child: "worker-d"},
                                  ],
                                  complete: false,
                                }),
                              },
                            });
                            await new Promise((r) => setTimeout(r, 0));
                            const rowCount = host.querySelectorAll(".resume-row").length;
                            const firstTitle = host.querySelector(".resume-name")?.textContent ?? "";
                            const moreVisible = !host.querySelector("#resume-more")?.hidden;
                            const moreText = host.querySelector("#resume-more")?.textContent ?? "";

                            // Empty + complete:true -> hidden.
                            view.attach({
                              connected: true, role: "controller",
                              features: ["resume_candidates_v1"], requests: ["resume_candidates"],
                              rpc: { call: async () => ({sessions: [], complete: true}) },
                            });
                            await new Promise((r) => setTimeout(r, 0));
                            const emptyHidden = host.hidden;

                            return {noFeatureHidden, rowCount, firstTitle, moreVisible, moreText, emptyHidden};
                          } finally {
                            host.remove();
                            orig.id = savedId;
                          }
                        }""")
                        assert edge["noFeatureHidden"], edge
                        assert edge["rowCount"] == 3, edge
                        assert edge["firstTitle"].startswith("Session · "), edge
                        assert edge["moreVisible"] and "more in the session list" in edge["moreText"].lower(), edge
                        assert edge["emptyHidden"], edge

                        # Click Resume -> uses existing resume path and opens as Live · owner.
                        panel.get_by_role("button", name="Resume").click()
                        expect(page.locator("#session-title")).to_have_text("Parked resume fixture", timeout=15000)
                        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
                        expect(page.locator("#entries")).to_contain_text("Parked root prompt", timeout=15000)
                        # Once resumed (now resident/owned), the parked candidate panel clears and hides.
                        expect(panel).to_be_hidden(timeout=15000)
                        page.screenshot(path=shots / "resume-opened-1280-light.png")
                        assert not errors, errors

                    # 4. Ownership rule: a fresh controller tab sees the now-resident session as read-only, not auto-reclaimed.
                    with browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="light") as ctx:
                        page = ctx.new_page()
                        errors = []
                        page.on("pageerror", lambda _error, errors=errors: errors.append("uncaught page exception"))
                        page.goto(base)
                        token = page.get_by_label("Serve token")
                        token.fill(tokens["controller_token"])
                        token.press("Enter")
                        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)
                        expect(page.locator("#resume-panel")).to_be_hidden()
                        page.locator(f'.session-select[data-session="{sid}"]').click()
                        expect(page.locator("#access")).to_have_text("Live · read-only", timeout=15000)
                        assert not errors, errors
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
    print("R1 resume smoke: parked root row, Resume open, observer hidden, and edge cases passed")
