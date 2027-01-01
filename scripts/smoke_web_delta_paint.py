"""Installed-wheel Chromium check: a streamed burst of assistant deltas repaints the workspace a bounded number of times.

The page clock is paused while the burst arrives, so a per-frame repaint (one per delta) and a coalesced one
are told apart by a count, not by timing. Every ``paint()`` rewrites ``#access``, so its mutation records
count paints.
"""

from __future__ import annotations

import time
from threading import Event

DELTA_BURST_PROMPT = "DELTA_BURST_FIXTURE"
DELTA_BURST_CHUNKS = [f"w{index} " for index in range(200)]
DELTA_BURST_HEAD = "start "
DELTA_BURST_TAIL = "end"
# The offline model and the check share these, so load this module once per smoke run.
burst_go = Event()
burst_finish = Event()

_COUNT_FRAMES = r"""
(() => {
  window.__deltaCount = 0; window.__deltaText = ""; window.__turnEnded = false;
  const Socket = window.WebSocket;
  window.WebSocket = class extends Socket {
    constructor(...args) {
      super(...args);
      this.addEventListener("message", (message) => {
        let params;
        try { params = JSON.parse(message.data).params; } catch { return; }
        if (params?.event === "assistant_delta" && typeof params.delta === "string") {
          window.__deltaCount += 1; window.__deltaText += params.delta;
        }
        if (params?.event === "agent_end") window.__turnEnded = true;
      });
    }
  };
})();
"""

_COUNT_PAINTS = """() => {
  window.__paints = 0;
  new MutationObserver((records) => { window.__paints += records.length; })
    .observe(document.getElementById("access"), {childList: true});
}"""


def delta_burst_reply(frame) -> None:
    """The offline model's reply to DELTA_BURST_PROMPT: a head, a hold, 200 fast chunks, a hold, then the tail."""
    frame({"content": DELTA_BURST_HEAD}, False)
    burst_go.wait(15)
    for chunk in DELTA_BURST_CHUNKS:
        frame({"content": chunk}, False)
    burst_finish.wait(15)
    frame({"content": DELTA_BURST_TAIL}, True)


def _wait(page, expression: str, seconds: float = 15) -> None:
    deadline = time.monotonic() + seconds
    while not page.evaluate(expression):
        if time.monotonic() > deadline:
            state = page.evaluate(
                "({deltas: window.__deltaCount, tail: window.__deltaText.slice(-40),"
                " status: document.getElementById('session-status').textContent})"
            )
            raise AssertionError(f"timed out waiting for {expression[:60]}: {state}")
        page.wait_for_timeout(20)


def check_delta_paint(browser, base, tokens) -> None:
    from playwright.sync_api import expect

    burst_go.clear()
    burst_finish.clear()
    with browser.new_context(viewport={"width": 1100, "height": 760}, color_scheme="light") as context:
        page = context.new_page()
        page.add_init_script(_COUNT_FRAMES)
        page.clock.install()
        page.goto(base)
        token = page.get_by_label("Serve token")
        token.fill(tokens["controller_token"])
        token.press("Enter")
        expect(page.locator("#list-status")).to_contain_text("Showing", timeout=15000)
        page.get_by_role("button", name="New session").click()
        expect(page.locator("#access")).to_have_text("Live · owner", timeout=15000)
        draft = page.get_by_role("textbox", name="Message")
        draft.fill(DELTA_BURST_PROMPT)
        page.get_by_role("button", name="Send").click()
        expect(page.locator("#entries .entry-text").last).to_have_text(DELTA_BURST_HEAD.strip(), timeout=15000)
        expect(page.locator("#session-status")).to_have_text("Turn running")
        # Freeze page timers and animation frames: only event-driven paints run until the clock moves.
        page.clock.pause_at(page.evaluate("Date.now()") + 1)
        page.evaluate(_COUNT_PAINTS)
        burst_go.set()
        joined = DELTA_BURST_HEAD + "".join(DELTA_BURST_CHUNKS)
        _wait(page, f"window.__deltaText === {joined!r}")
        deltas = page.evaluate("window.__deltaCount")
        paints = page.evaluate("window.__paints")
        assert deltas >= 50, f"the fixture burst reached the page as only {deltas} deltas"
        assert paints <= 12, f"{deltas} streamed deltas caused {paints} workspace paints; expected at most 12"
        print(f"delta paint: {deltas} streamed deltas, {paints} workspace paints", flush=True)
        # One coalescing interval later the settled transcript shows every delta, in order.
        page.clock.run_for(300)
        expect(page.locator("#entries .entry-text").last).to_have_text(joined.rstrip())
        assert page.evaluate("window.__paints") <= paints + 2
        expect(page.locator("#session-status")).to_have_text("Turn running")
        burst_finish.set()
        _wait(page, "window.__turnEnded")
        # Turn end repaints at once, with the clock still paused: no pending coalescing timer is needed.
        expect(page.locator("#session-status")).to_have_text("Ready")
        page.clock.run_for(50)
        expect(page.locator("#entries .entry-text").last).to_have_text(joined + DELTA_BURST_TAIL)
        page.clock.resume()
