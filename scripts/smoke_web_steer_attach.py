"""Smoke checks for steer-attach, takeover, non-owner open, approval race, and unload guard."""

from __future__ import annotations

import json
import re
from pathlib import Path


def _connect(page, base: str, token: str, *, role: str = "controller") -> None:
    from playwright.sync_api import expect

    page.goto(base)
    if role != "controller":
        page.get_by_label("Connect as").select_option(role)
    field = page.get_by_label("Serve token")
    field.fill(token)
    field.press("Enter")
    expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)


def _shot(page, shots_dir: Path | None, name: str) -> None:
    if shots_dir is not None:
        shots_dir.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=shots_dir / f"{name}.png")


def _take_explicitly(page) -> None:
    """A tab that never owned a resident session reads it; Join live work, then Reclaim session takes it."""
    from playwright.sync_api import expect

    acquire = page.locator("#acquire")
    expect(acquire).to_have_text("Join live work", timeout=15000)
    acquire.click()
    expect(acquire).to_have_text("Reclaim session", timeout=15000)
    acquire.click()


def _open_as_owner(page, session_id: str | None) -> str:
    from playwright.sync_api import expect

    if session_id is None:
        page.get_by_role("button", name="New session").click()
    else:
        page.locator(f'.session-select[data-session="{session_id}"]').click()
        _take_explicitly(page)
    expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
    return page.locator("#session-meta").inner_text().split(" · ")[0]


def check_m3_reload_steer(
    browser, base: str, tokens: dict, release, shots_dir: Path | None = None, *, session_id: str | None = None,
) -> str:
    """m-3: reload mid-turn after steer; on Stop, restore dropped steer text and offer Copy to draft."""
    from playwright.sync_api import expect

    release.clear()
    with browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx:
        page = ctx.new_page()
        _connect(page, base, tokens["controller_token"])
        root = _open_as_owner(page, session_id)

        draft = page.get_by_role("textbox", name="Message")
        draft.fill("m3 slow turn")
        draft.press("Control+Enter")
        expect(page.get_by_text("Fixture reply:", exact=True)).to_be_visible(timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Turn running", timeout=15000)

        steer_text = "steer across reload"
        draft.fill(steer_text)
        draft.press("Control+Enter")
        expect(page.locator("#delivery-status")).to_have_text("Steer accepted.", timeout=15000)
        expect(draft).to_have_value("")

        page.reload()
        expect(page.locator("#connection")).to_have_text("Offline", timeout=15000)
        field = page.get_by_label("Serve token")
        field.fill(tokens["controller_token"])
        field.press("Enter")
        expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)

        page.locator(f'.session-select[data-session="{root}"]').click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Turn running", timeout=15000)
        expect(page.locator("#stop")).to_be_enabled(timeout=15000)

        page.locator("#stop").click()
        expect(page.locator("#session-status")).to_have_text("Turn stopped.", timeout=15000)
        dropped_row = page.locator('#entries > li[data-kind="notice"]', has_text=steer_text).last
        expect(dropped_row).to_be_visible(timeout=15000)
        _shot(page, shots_dir, "m3-after-stop")

        assert draft.input_value() == steer_text, (
            f"m-3: expected dropped steer text restored to draft after reload+Stop, got {draft.input_value()!r}"
        )
        expect(page.locator("#delivery-status")).to_have_text("Steer dropped. Restored to draft.", timeout=15000)
        copy_btn = dropped_row.get_by_role("button", name="Copy to draft")
        expect(copy_btn).to_be_visible(timeout=15000)
        draft.fill("")
        expect(draft).to_have_value("")
        copy_btn.click()
        expect(draft).to_have_value(steer_text, timeout=15000)
        # Follow-up from #2738: copyToDraft appends with a blank line to a non-empty draft.
        draft.fill("existing note")
        copy_btn.click()
        expect(draft).to_have_value(f"existing note\n\n{steer_text}", timeout=15000)
        expect(draft).to_be_focused(timeout=15000)
        return root


def check_m5_owner_takeover(
    browser, base: str, tokens: dict, release, shots_dir: Path | None = None, *, session_id: str | None = None,
) -> str:
    """m-5: when another tab takes ownership during reconnect grace, offer Join live work, never failing Resume."""
    from playwright.sync_api import expect

    release.clear()
    with (
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_a,
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_b,
    ):
        a = ctx_a.new_page()
        sockets: list[tuple] = []

        def route_a(client):
            upstream = client.connect_to_server()
            sockets.append((client, upstream))
            client.on_message(upstream.send)
            upstream.on_message(client.send)

        a.route_web_socket("**/web/socket", route_a)
        _connect(a, base, tokens["controller_token"])
        root = _open_as_owner(a, session_id)

        draft_a = a.get_by_role("textbox", name="Message")
        draft_a.fill("steal slow turn")
        draft_a.press("Control+Enter")
        expect(a.locator("#delivery-status")).to_have_text("Message accepted.", timeout=15000)
        expect(a.locator("#session-status")).to_have_text("Turn running", timeout=15000)
        draft_a.fill("A unsent draft")

        # Hold A offline and close its session socket so the session enters reconnect grace.
        ctx_a.set_offline(True)
        client_ws, upstream_ws = sockets[-1]
        upstream_ws.close()
        client_ws.close()
        expect(a.locator("#access")).to_have_text("Interrupted", timeout=15000)

        # Tab B opens the resident session during grace as a reader, then takes it explicitly.
        b = ctx_b.new_page()
        _connect(b, base, tokens["controller_token"])
        b.locator(f'.session-select[data-session="{root}"]').click()
        _take_explicitly(b)
        expect(b.locator("#access")).to_have_text("Live · owner", timeout=15000)

        # Tab A comes back online; scheduled reclaim receives -32014 (session_controlled).
        ctx_a.set_offline(False)
        expect(a.locator("#connection")).to_have_text("Connected", timeout=15000)
        expect(a.locator("#session-status")).not_to_contain_text("Reconnecting", timeout=15000)
        _shot(a, shots_dir, "m5-a-after-takeover")

        status_text = a.locator("#session-status").inner_text()
        acquire_text = a.locator("#acquire").inner_text() if a.locator("#acquire").is_visible() else ""
        delivery_text = a.locator("#delivery-status").inner_text()
        assert status_text == "Another tab or device now controls this session.", (
            f"m-5: unexpected status after takeover: {status_text!r} (acquire={acquire_text!r}, delivery={delivery_text!r})"
        )
        assert acquire_text == "Join live work", (
            f"m-5: expected 'Join live work' (never failing Resume), got {acquire_text!r}"
        )
        assert delivery_text == "", (
            f"m-5: expected stale 'Message accepted.' cleared, got {delivery_text!r}"
        )
        expect(draft_a).to_have_value("A unsent draft")
        expect(a.locator("#reload-history")).to_be_visible()
        expect(a.locator("#refresh")).to_be_enabled()

        # Joining live work from A succeeds and keeps A's draft.
        a.locator("#acquire").click()
        expect(a.locator("#access")).to_have_text("Live · participant", timeout=15000)
        expect(draft_a).to_have_value("A unsent draft")
        release.set()
        expect(a.locator("#session-status")).to_have_text("Ready", timeout=15000)
        expect(b.locator("#session-status")).to_have_text("Ready", timeout=15000)
        return root


def check_n11_no_reconnecting_for_non_owner(
    browser, base: str, tokens: dict, release, shots_dir: Path | None = None, *, session_id: str | None = None,
) -> str:
    """n-11: a tab that never owned a session must not show 'Reconnecting to your session…'."""
    from playwright.sync_api import expect

    release.set()
    with (
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_a,
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_b,
    ):
        a = ctx_a.new_page()
        _connect(a, base, tokens["controller_token"])
        root = _open_as_owner(a, session_id)
        a.get_by_role("textbox", name="Message").fill("n11 hello")
        a.get_by_role("textbox", name="Message").press("Control+Enter")
        expect(a.locator("#session-status")).to_have_text("Ready", timeout=15000)

        b = ctx_b.new_page()
        _connect(b, base, tokens["controller_token"])
        b.evaluate("""() => {
          window.__n11Seq = [];
          const snap = () => {
            const g = (id) => {
              const e = document.getElementById(id);
              return e && !e.hidden ? e.textContent.trim() : "";
            };
            const item = {
              access: g("access"),
              status: g("session-status"),
              empty: g("transcript-empty"),
              conn: g("connection"),
            };
            const prev = window.__n11Seq.at(-1);
            if (!prev || JSON.stringify(prev) !== JSON.stringify(item)) window.__n11Seq.push(item);
          };
          new MutationObserver(snap).observe(document.body, {
            subtree: true, childList: true, characterData: true, attributes: true,
          });
          snap();
        }""")
        b.locator(f'.session-select[data-session="{root}"]').click()
        expect(b.locator("#access")).to_have_text("Live · read-only", timeout=15000)
        expect(b.locator("#acquire")).to_have_text("Join live work", timeout=15000)
        _shot(b, shots_dir, "n11-non-owner-opened")
        seq = b.evaluate("window.__n11Seq")
        bad = [
            step for step in seq
            if "reconnecting" in step["status"].lower()
            or "reconnecting" in step["empty"].lower()
            or "reconnecting" in step["access"].lower()
            or "reconnecting" in step["conn"].lower()
        ]
        assert not bad, f"n-11: non-owner tab showed reconnecting copy: {bad!r} (full seq={seq!r})"
        return root


def check_n6_approval_race(
    browser, base: str, tokens: dict, release, shots_dir: Path | None = None, *, session_id: str | None = None,
) -> str:
    """n-6: in an approval race, the losing tab always shows 'Another tab or device already <approved|denied> this.'."""
    from playwright.sync_api import expect

    release.set()
    with (
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_a,
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_b,
    ):
        a = ctx_a.new_page()
        _connect(a, base, tokens["controller_token"])
        root = _open_as_owner(a, session_id)

        b = ctx_b.new_page()
        b_state = {"hold_stream": False, "inject_settling_once": None, "settling_end": None}

        def route_b(client):
            upstream = client.connect_to_server()
            join_ids = set()

            def req(raw):
                frame = json.loads(raw)
                if frame.get("method") == "session_interaction_join" and b_state["inject_settling_once"] is not None:
                    join_ids.add(frame["id"])
                upstream.send(raw)

            def resp(raw):
                frame = json.loads(raw)
                if frame.get("method") == "event" and b_state["hold_stream"]:
                    return
                if frame.get("id") in join_ids and "result" in frame:
                    join_ids.discard(frame["id"])
                    if b_state["inject_settling_once"] is not None:
                        req_id, pending_decision = b_state["inject_settling_once"]
                        b_state["inject_settling_once"] = None
                        b_state["hold_stream"] = False
                        status_obj = frame["result"].setdefault("status", {})
                        pending_list = list(status_obj.get("pending_approvals") or [])
                        if not any(item.get("request_id") == req_id for item in pending_list):
                            pending_list.append({
                                "request_id": req_id,
                                "tool_call": {"id": f"tc-{req_id}", "name": "bash", "arguments": {}},
                                "resolution_pending": pending_decision,
                            })
                        status_obj["pending_approvals"] = pending_list
                        frame["result"]["messages"] = [
                            row for row in frame["result"].get("messages", [])
                            if not (row.get("event") == "approval_end" and row.get("request_id") == req_id)
                        ]
                        stream_id = frame["result"]["replay"]["stream_id"]
                        b_state["settling_end"] = (client, stream_id, req_id, pending_decision)
                        client.send(json.dumps(frame))
                        return
                client.send(raw)

            client.on_message(req)
            upstream.on_message(resp)

        b.route_web_socket("**/web/socket", route_b)
        _connect(b, base, tokens["controller_token"])
        b.locator(f'.session-select[data-session="{root}"]').click()
        expect(b.locator("#acquire")).to_have_text("Join live work", timeout=15000)
        b.locator("#acquire").click()
        expect(b.locator("#access")).to_have_text("Live · participant", timeout=15000)

        # Round 1 (Timing A): approval_end arrives at B before B's click fires on the grabbed button.
        a.get_by_role("textbox", name="Message").fill("Fixture approval race 1")
        a.get_by_role("textbox", name="Message").press("Control+Enter")
        expect(a.locator("#approval-cards > li")).to_have_count(1, timeout=15000)
        expect(b.locator("#approval-cards > li")).to_have_count(1, timeout=15000)
        btn_b = b.locator("#approval-cards").get_by_role("button", name="Approve once").first.element_handle()
        a.locator("#approval-cards").get_by_role("button", name="Deny").first.click()
        expect(a.locator("#approval-status")).to_have_text("Denial recorded.", timeout=15000)
        expect(b.locator("#approval-cards > li")).to_have_count(0, timeout=15000)
        b.evaluate("el => el.click()", btn_b)
        _shot(b, shots_dir, "n6-race-late-click")
        b_status_1 = b.locator("#approval-status").inner_text()
        assert b_status_1 == "Another tab or device already denied this.", (
            f"n-6 (late click): expected denied race message on losing tab, got {b_status_1!r}"
        )
        expect(a.locator("#session-status")).to_have_text("Ready", timeout=15000)

        # Round 2 (Timing B): B's RPC gets -32006 while A's settlement is still resolution_pending,
        # then approval_end lands right after reconcile.
        a.get_by_role("textbox", name="Message").fill("Fixture approval race 2")
        a.get_by_role("textbox", name="Message").press("Control+Enter")
        expect(a.locator("#approval-cards > li")).to_have_count(1, timeout=15000)
        expect(b.locator("#approval-cards > li")).to_have_count(1, timeout=15000)
        req_id = b.locator("#approval-cards .approval-id code").first.inner_text()
        b_state["hold_stream"] = True
        b_state["inject_settling_once"] = (req_id, "approve")
        a.locator("#approval-cards").get_by_role("button", name="Approve once").first.click()
        expect(a.locator("#approval-status")).to_have_text("Approval recorded.", timeout=15000)
        expect(a.locator("#session-status")).to_have_text("Ready", timeout=15000)
        b.locator("#approval-cards").get_by_role("button", name="Deny").first.click()
        expect(b.locator("#approval-status")).to_have_text(
            "Another tab or device already approved this.", timeout=15000
        )
        # Deliver approval_end on the reconcile stream; the race notice must stay visible, not be wiped!
        assert b_state["settling_end"] is not None
        end_client, stream_id, end_req_id, _ = b_state["settling_end"]
        b_state["settling_end"] = None
        end_client.send(json.dumps({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "event": "approval_end",
                "session_id": root,
                "stream_id": stream_id,
                "seq": 1,
                "request_id": end_req_id,
                "data": {"decision": "allow"},
            },
        }))
        expect(b.locator("#approval-cards > li")).to_have_count(0, timeout=15000)
        _shot(b, shots_dir, "n6-race-settling")
        b_status_2 = b.locator("#approval-status").inner_text()
        assert b_status_2 == "Another tab or device already approved this.", (
            f"n-6 (settling race): expected approved race message after approval_end, got {b_status_2!r}"
        )

        # Rejoin B cleanly after the synthetic seq:1 event before Round 3.
        b.locator("#reload-history").click()
        expect(b.locator("#access")).to_have_text("Live · participant", timeout=15000)

        # Round 3 (Timing C): live simultaneous dispatch on both tabs (same pattern as race.py).
        a.get_by_role("textbox", name="Message").fill("Fixture approval race 3")
        a.get_by_role("textbox", name="Message").press("Control+Enter")
        expect(a.locator("#approval-cards > li")).to_have_count(1, timeout=15000)
        expect(b.locator("#approval-cards > li")).to_have_count(1, timeout=15000)
        ha = a.locator("#approval-cards").get_by_role("button", name="Approve once").first.element_handle()
        hb = b.locator("#approval-cards").get_by_role("button", name="Approve once").first.element_handle()
        a.evaluate("el => el.click()", ha)
        b.evaluate("el => el.click()", hb)
        expect(a.locator("#approval-cards > li")).to_have_count(0, timeout=15000)
        expect(b.locator("#approval-cards > li")).to_have_count(0, timeout=15000)
        expect(a.locator("#session-status")).to_have_text("Ready", timeout=15000)
        expect(b.locator("#session-status")).to_have_text("Ready", timeout=15000)
        statuses = {a.locator("#approval-status").inner_text(), b.locator("#approval-status").inner_text()}
        assert statuses == {"Approval recorded.", "Another tab or device already approved this."}, (
            f"n-6 (simultaneous): expected one winner and one race loser message, got {statuses!r}"
        )
        return root


def check_beforeunload_background_work(
    browser, base: str, tokens: dict, release, beta_release, gamma_release,
    shots_dir: Path | None = None, *, session_id: str | None = None,
) -> str:
    """Observation: owned session with running children/tasks warns on beforeunload; non-owners and idle do not."""
    from playwright.sync_api import expect

    release.set()
    beta_release.clear()
    gamma_release.clear()
    with (
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_owner,
        browser.new_context(viewport={"width": 1280, "height": 820}, color_scheme="light") as ctx_peer,
    ):
        owner = ctx_owner.new_page()
        _connect(owner, base, tokens["controller_token"])
        root = _open_as_owner(owner, session_id)

        # Idle owner with no background work must not prevent unload.
        idle_prevented = owner.evaluate(
            "() => !window.dispatchEvent(new Event('beforeunload', {cancelable: true}))"
        )
        assert not idle_prevented, "beforeunload should not warn when no background work is running"

        owner.get_by_role("textbox", name="Message").fill("SPAWN2 nested refresh")
        owner.get_by_role("textbox", name="Message").press("Control+Enter")
        expect(owner.locator("#session-status")).to_have_text(
            re.compile(r"^Ready · \d+ background tasks? running$"), timeout=20000
        )
        _shot(owner, shots_dir, "obs-bg-running")

        running_prevented = owner.evaluate(
            "() => !window.dispatchEvent(new Event('beforeunload', {cancelable: true}))"
        )
        assert running_prevented, "beforeunload: expected owned session with running children to prevent unload"

        # Real browser close(run_before_unload=True) must trigger a beforeunload dialog.
        dialogs = []

        def on_dialog(dialog):
            dialogs.append(dialog.type)
            dialog.dismiss()

        owner.on("dialog", on_dialog)
        owner.close(run_before_unload=True)
        expect(owner.locator("#access")).to_have_text("Live · owner", timeout=15000)
        assert dialogs == ["beforeunload"], f"beforeunload: expected real beforeunload dialog, got {dialogs!r}"

        # A read-only / participant peer must NOT warn on unload.
        peer = ctx_peer.new_page()
        _connect(peer, base, tokens["controller_token"])
        peer.locator(f'.session-select[data-session="{root}"]').click()
        expect(peer.locator("#access")).to_have_text("Live · read-only", timeout=15000)
        peer_prevented = peer.evaluate(
            "() => !window.dispatchEvent(new Event('beforeunload', {cancelable: true}))"
        )
        assert not peer_prevented, "beforeunload: read-only tab must not warn on unload"

        # Once background children finish, owner tab stops warning on unload.
        gamma_release.set()
        beta_release.set()
        expect(owner.locator("#session-status")).to_have_text("Ready", timeout=30000)
        finished_prevented = owner.evaluate(
            "() => !window.dispatchEvent(new Event('beforeunload', {cancelable: true}))"
        )
        assert not finished_prevented, "beforeunload: expected unload warning to clear after children finish"
        return root


def check_steer_attach(
    browser, base: str, tokens: dict, release, beta_release, gamma_release, artifacts: Path,
) -> None:
    shots_dir = artifacts / "steer-attach"
    root = check_m3_reload_steer(browser, base, tokens, release, shots_dir)
    check_m5_owner_takeover(browser, base, tokens, release, shots_dir, session_id=root)
    check_n11_no_reconnecting_for_non_owner(browser, base, tokens, release, shots_dir, session_id=root)
    check_n6_approval_race(browser, base, tokens, release, shots_dir, session_id=root)
    check_beforeunload_background_work(
        browser, base, tokens, release, beta_release, gamma_release, shots_dir, session_id=root,
    )
    print("steer-attach smoke: m-3, m-5, n-11, n-6, and beforeunload checks passed")
