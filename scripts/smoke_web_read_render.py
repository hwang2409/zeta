"""Installed-wheel Chromium checks for M4 (safe markdown), M5 (tool summaries), and m9 (earlier-page args)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _seed_read_render(zeta_home: Path, user_home: Path) -> None:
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

    # M4 + M5 fixture: markdown rendering, XSS safety, user plain text, and collapsed tool summaries.
    render_sess = manager.create(
        provider="ollama", model="fixture:1", cwd=user_home, auto_project=False,
        name="Read render fixture",
    )
    render_sess.store.append_message(with_message_origin(
        Message(MessageRole.USER, [TextContent(
            "User **not bold** `not code` <script>window.__xss_user=1</script>"
        )]),
        MessageOrigin.USER,
    ))
    render_sess.store.append_message(Message(
        MessageRole.ASSISTANT,
        [
            TextContent(
                "## Render Check\n\n"
                "Prose with **bold marker**, *italic marker*, `inline_code_token`, "
                "[safe link](https://example.com/zeta) and [blocked link](javascript:alert(1)).\n\n"
                "> Quoted insight line\n\n"
                "- First bullet item\n"
                "- Second bullet item\n\n"
                "```sh\necho fenced_code_block\n```\n\n"
                "Untrusted tags: <script>window.__xss=1</script> and "
                "<img src=x onerror=\"window.__xss=2\">."
            ),
            ToolUseContent(ToolCall("rr_bash_1", "bash", {
                "command": "echo summary-line-check && git status --short",
            })),
            ToolUseContent(ToolCall("rr_read_1", "read", {
                "path": "src/zeta/server/web_assets/transcript.js",
            })),
            ToolUseContent(ToolCall("rr_agent_1", "agent", {
                "agent_type": "research",
                "description": "Audit tool card headers",
                "prompt": "Check tool.py",
            })),
        ],
    ))
    render_sess.store.append_message(Message(
        MessageRole.TOOL_RESULT, [], tool_result=ToolResult("rr_bash_1", "summary-line-check", False),
    ))
    render_sess.store.append_message(Message(
        MessageRole.TOOL_RESULT, [], tool_result=ToolResult("rr_read_1", "export const $ = ...", False),
    ))
    render_sess.store.append_message(Message(
        MessageRole.TOOL_RESULT, [], tool_result=ToolResult("rr_agent_1", "Audit complete.", False),
    ))
    render_sess.store.close()


def _connect(page, base: str, token: str) -> None:
    from playwright.sync_api import expect

    page.goto(base)
    tok = page.get_by_label("Serve token")
    tok.fill(token)
    tok.press("Enter")
    expect(page.locator("#connection")).to_have_text("Connected", timeout=15000)


def check_read_render(browser, base: str, tokens: dict, home: Path) -> None:
    from playwright.sync_api import expect

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(_seed_read_render, home / "zeta", home).result()

    with browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light") as ctx:
        page = ctx.new_page()
        page_errors = []
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        _connect(page, base, tokens["controller_token"])

        # Step 1 (M4): Markdown elements render (strong, code, pre), raw HTML stays text,
        # user messages stay plain text, proportional prose vs mono code, and huge-text cap holds.
        page.get_by_role("button", name="Read render fixture", exact=True).click()
        expect(page.locator("#entries details.tool")).to_have_count(3, timeout=15000)

        assistant_md = page.locator('#entries li[data-kind="assistant"] .entry-markdown').first
        expect(assistant_md.locator("h2")).to_have_text("Render Check")
        expect(assistant_md.locator("strong")).to_have_text("bold marker")
        expect(assistant_md.locator("em")).to_have_text("italic marker")
        expect(assistant_md.locator(":not(pre) > code")).to_have_text("inline_code_token")
        expect(assistant_md.locator("pre code")).to_have_text("echo fenced_code_block")
        expect(assistant_md.locator("blockquote")).to_contain_text("Quoted insight line")
        expect(assistant_md.locator("ul li")).to_have_count(2)

        safe_link = assistant_md.locator("a")
        expect(safe_link).to_have_count(1)
        expect(safe_link).to_have_text("safe link")
        expect(safe_link).to_have_attribute("href", "https://example.com/zeta")
        rel = safe_link.get_attribute("rel") or ""
        assert "noopener" in rel.split(), f"M4: expected rel=noopener, got {rel!r}"
        expect(assistant_md).to_contain_text("[blocked link](javascript:alert(1))")

        # XSS payloads stay literal text; zero <script> or <img> nodes created.
        expect(assistant_md.locator("script")).to_have_count(0)
        expect(assistant_md.locator("img")).to_have_count(0)
        expect(assistant_md).to_contain_text("<script>window.__xss=1</script>")
        expect(assistant_md).to_contain_text('<img src=x onerror="window.__xss=2">')
        assert page.evaluate("() => [window.__xss, window.__xss_user]") == [None, None]

        # User messages stay plain text (no markdown elements rendered).
        user_text = page.locator('#entries li[data-kind="user"] .entry-text').first
        expect(user_text).to_have_text("User **not bold** `not code` <script>window.__xss_user=1</script>")
        expect(user_text.locator("strong, code, script")).to_have_count(0)

        # Prose uses a proportional font while inline code and fenced pre use monospace.
        fonts = page.evaluate("""() => {
          const md = document.querySelector('#entries li[data-kind="assistant"] .entry-markdown');
          const p = md.querySelector('p');
          const code = md.querySelector(':not(pre) > code');
          const pre = md.querySelector('pre');
          return {
            prose: getComputedStyle(p).fontFamily,
            code: getComputedStyle(code).fontFamily,
            pre: getComputedStyle(pre).fontFamily,
          };
        }""")
        assert fonts["prose"] != fonts["code"], f"M4: prose should differ from mono code: {fonts!r}"
        assert fonts["code"] == fonts["pre"], f"M4: inline code and pre should share mono font: {fonts!r}"

        # Bound work on huge messages: > MAX_MARKDOWN_LENGTH falls back to plain text.
        cap_result = page.evaluate("""async () => {
          const {renderMarkdown, MAX_MARKDOWN_LENGTH} = await import('/web/markdown.js');
          const host = document.createElement('div');
          const huge = '**bold** '.repeat(Math.ceil((MAX_MARKDOWN_LENGTH + 2000) / 9));
          const t0 = performance.now();
          renderMarkdown(host, huge);
          const ms = performance.now() - t0;
          return {
            plain: host.dataset.plain,
            strongCount: host.querySelectorAll('strong').length,
            len: host.textContent.length,
            expectedLen: huge.length,
            ms,
          };
        }""")
        assert cap_result["plain"] == "true" and cap_result["strongCount"] == 0, f"M4 cap failed: {cap_result!r}"
        assert cap_result["len"] == cap_result["expectedLen"], f"M4 cap truncated text: {cap_result!r}"

        # Under the length cap, many lines still render as markdown, and the tail keeps inline formatting.
        long_result = page.evaluate("""async () => {
          const {renderMarkdown} = await import('/web/markdown.js');
          const host = document.createElement('div');
          const prose = Array.from({length: 600}, (_, i) => `line ${i} **b${i}**`).join('\\n\\n');
          renderMarkdown(host, `${prose}\\n\\nlast \\`tail_code\\``);
          return {
            plain: host.dataset.plain ?? null,
            strongCount: host.querySelectorAll('strong').length,
            tailCode: host.querySelector('p:last-child > code')?.textContent ?? null,
          };
        }""")
        assert long_result == {"plain": None, "strongCount": 600, "tailCode": "tail_code"}, (
            f"M4 long message lost markdown: {long_result!r}"
        )

        # Step 2 (M5): Collapsed tool cards show one-line argument summaries (bash, read, agent).
        bash_card = page.locator("#entries details.tool").nth(0)
        expect(bash_card.locator("summary strong")).to_have_text("bash")
        expect(bash_card.locator("summary code.tool-summary")).to_have_text("echo summary-line-check && git status --short")
        expect(bash_card.locator("summary span")).to_have_text("Done")

        read_card = page.locator("#entries details.tool").nth(1)
        expect(read_card.locator("summary strong")).to_have_text("read")
        expect(read_card.locator("summary code.tool-summary")).to_have_text("src/zeta/server/web_assets/transcript.js")

        agent_card = page.locator("#entries details.tool").nth(2)
        expect(agent_card.locator("summary strong")).to_have_text("agent")
        expect(agent_card.locator("summary code.tool-summary")).to_have_text("research · Audit tool card headers")

        # m9: Orphan tool card at top of stored & live page links to load earlier messages.
        page.get_by_role("button", name="Split tool fixture", exact=True).click()
        expect(page.locator("#entries details.tool")).to_have_count(1, timeout=15000)
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash", timeout=15000)
        orphan = page.locator("#entries details.tool").first
        orphan.locator("summary").click()
        expect(orphan).to_contain_text("Arguments are on an earlier page")
        expect(orphan).not_to_contain_text("Not available")
        orphan.get_by_role("button", name="Load earlier messages").click()
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(page.locator("#entries details.tool summary code.tool-summary").first).to_have_text("echo split")

        # m9 on live pane too ("Live split tool fixture" is resident from check_followups).
        page.get_by_role("button", name="Live split tool fixture", exact=True).click()
        expect(page.locator("#entries details.tool")).to_have_count(1, timeout=15000)
        expect(page.locator("#entries details.tool summary strong").first).to_have_text("bash", timeout=15000)
        live_orphan = page.locator("#entries details.tool").first
        live_orphan.locator("summary").click()
        expect(live_orphan).to_contain_text("Arguments are on an earlier page")
        live_orphan.get_by_role("button", name="Load earlier messages").click()
        expect(page.locator("#history-position")).to_have_text("History · 1 page back", timeout=15000)
        expect(page.locator("#entries details.tool summary code.tool-summary").first).to_have_text("echo live-split")

        # Verify child pane renders M4, M5, and m9 through child-replay.js.
        child_check = page.evaluate("""async () => {
          const {projection} = await import('/web/replay.js');
          const {childTranscript} = await import('/web/child-replay.js');
          const entriesEl = document.getElementById('child-entries');
          let loadedEarlier = 0;
          const renderChild = childTranscript(() => { loadedEarlier++; });
          const model = projection();
          model.message({
            role: 'tool',
            tool_result: {tool_call_id: 'orphan_1', tool_name: 'bash', content: 'ok', is_error: false},
          });
          model.message({
            role: 'assistant',
            content: [
              {type: 'text', text: 'Child **bold** `code` <img src=x onerror=alert(1)>'},
              {type: 'tool_use', tool_call: {id: 'c_bash', name: 'bash', arguments: {command: 'echo child-summary'}}},
            ],
          });
          model.event({event: 'approval_request', request_id: 'r_noargs', tool_call: {id: 'c_noargs', name: 'bash'}});
          renderChild(model, '', true, {hasEarlier: true, canLoadEarlier: true});
          await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
          const orphanBtn = entriesEl.querySelector('details.tool button.tool-earlier-link');
          orphanBtn?.click();
          return {
            childStrong: entriesEl.querySelector('.entry-markdown strong')?.textContent ?? null,
            childCode: entriesEl.querySelector('.entry-markdown code')?.textContent ?? null,
            childImgCount: entriesEl.querySelectorAll('img').length,
            childSummary: entriesEl.querySelectorAll('details.tool summary code.tool-summary')[1]?.textContent ?? null,
            orphanNote: entriesEl.querySelector('details.tool .tool-earlier-note')?.textContent ?? null,
            noArgsNote: entriesEl.querySelectorAll('details.tool .tool-earlier-note').length,
            noArgsText: [...entriesEl.querySelectorAll('details.tool')].at(-1)?.querySelector('pre')?.textContent ?? null,
            loadedEarlier,
          };
        }""")
        assert child_check == {
            "childStrong": "bold",
            "childCode": "code",
            "childImgCount": 0,
            "childSummary": "echo child-summary",
            "orphanNote": "Arguments are on an earlier page. Load earlier messages",
            "noArgsNote": 1,
            "noArgsText": "Not available",
            "loadedEarlier": 1,
        }, f"child pane read-render mismatch: {child_check!r}"

        assert not page_errors, f"read-render page errors: {page_errors!r}"
        page.close()
