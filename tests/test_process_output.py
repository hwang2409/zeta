from __future__ import annotations

import random
import sys
from typing import Any

import pytest

from zeta.protocol import TOOL_OUTPUT_MAX_BYTES
from zeta.tools._shared import process_output
from zeta.tools._shared.process_output import fit_output_page


@pytest.mark.parametrize(
    ("data", "raw_limit", "cursor", "output"),
    [
        pytest.param(b"ascii", 3, 3, "asc", id="ascii"),
        pytest.param(b"ascii", 5, 5, "ascii", id="equal-limit"),
        pytest.param(b"ascii", 6, 5, "ascii", id="over-limit"),
        pytest.param("éclair".encode(), 3, 3, "éc", id="multibyte-at-boundary"),
        pytest.param(b"a\xc3\xa9", 3, 3, "aé", id="mixed-ascii-then-multibyte"),
        pytest.param(b"\xff", 1, 1, "�", id="invalid-utf8-fallback"),
        pytest.param(b"", 4, 0, "", id="empty"),
        pytest.param(b"ascii\xc3\xa9", 6, 5, "ascii", id="mixed-ascii-then-multibyte-limit"),
        pytest.param(b"\xe2A", 1, 1, "�", id="invalid-lead-emits-with-next-byte"),
        pytest.param(b"ab\xffcd\xc3\xa9", 4, 4, "ab�c", id="invalid-byte-mid-page"),
        pytest.param("é".encode() * 4 + b"\xe2\x82", 9, 8, "é" * 4, id="truncated-tail-over-limit"),
        pytest.param("é".encode() * 4 + b"\xe2\x82", 10, 10, "é" * 4 + "�", id="truncated-tail-within-limit"),
    ],
)
def test_output_page_preserves_utf8_and_raw_cursor(
    data: bytes, raw_limit: int, cursor: int, output: str,
) -> None:
    page = fit_output_page(
        data, task_id="example", start=0, total=len(data), running=False,
        exit_code=0, note=None, raw_limit=raw_limit, text_budget=None,
    )
    assert page.result["output"] == output
    assert page.result["cursor"] == cursor
    remaining = len(data) - cursor
    assert page.result["remaining_bytes"] == remaining
    assert page.result["has_more"] is bool(remaining)
    if remaining:
        assert f"next_cursor: {cursor}\n" in page.content
        tail = fit_output_page(
            data[cursor:], task_id="example", start=cursor, total=len(data),
            running=False, exit_code=0, note=None, raw_limit=remaining, text_budget=None,
        )
        assert output + tail.result["output"] == data.decode(errors="replace")
        assert tail.result["cursor"] == len(data)
        assert tail.result["has_more"] is False
    else:
        assert "next_cursor:" not in page.content


def test_output_page_fits_ascii_and_continuation_under_wire_cap() -> None:
    data = b"a" * (TOOL_OUTPUT_MAX_BYTES + 1)
    page = fit_output_page(
        data, task_id="example", start=0, total=len(data), running=False,
        exit_code=0, note=None, raw_limit=len(data), text_budget=None,
    )
    cursor = page.result["cursor"]
    assert 0 < cursor < len(data)
    assert page.result["output"] == data[:cursor].decode("ascii")
    assert f"next_cursor: {cursor}\n" in page.content
    assert len(page.content.encode()) <= TOOL_OUTPUT_MAX_BYTES


# Parity oracle: the per-token page fitter as it was before the ASCII fast path.
def _reference_page(
    data: bytes, *, task_id: str, start: int, total: int, running: bool,
    exit_code: int | None, note: str | None, raw_limit: int, text_budget: int | None,
) -> process_output.OutputPage:
    """The pre-fast-path page fitter, kept verbatim as the parity oracle."""
    wire = TOOL_OUTPUT_MAX_BYTES
    location = f"task-output://{task_id}"
    status = f"running: {running}\nexit_code: {exit_code}\n"

    def header(cursor: int) -> str:
        return f"task_id: {task_id}\ncursor: {cursor}\n{status}"

    def footer(cursor: int, remaining: int) -> str:
        return (
            "\nhas_more: true\n"
            f"next_cursor: {cursor}\n"
            f"total_bytes: {total}\n"
            f"remaining_bytes: {remaining}\n"
            f"output_location: {location}\n"
            f"retrieve with task_output (since={cursor}); do not use read"
        )

    # Endpoint digits occur once in the header and twice more in the footer.
    header_ch, header_bytes = len(header(0)) - 1, len(header(0).encode()) - 1
    footer_ch, footer_bytes = len(footer(0, 0)) - 3, len(footer(0, 0).encode()) - 3
    chars: list[str] = []
    shown_bytes = 0
    selected = consumed = 0
    live_tail = running and start + len(data) == total
    offered = False
    for end, token, width in process_output._utf8_tokens(data, live_tail=live_tail):
        offered = True
        if end > raw_limit:
            break
        shown_bytes += width
        chars.append(token)
        cursor = start + end
        left = total - cursor
        digits = len(str(cursor))
        overhead_chars, overhead_bytes = header_ch + digits, header_bytes + digits
        if left:
            extra = 2 * digits + len(str(left))
            overhead_chars += footer_ch + extra
            overhead_bytes += footer_bytes + extra
        if shown_bytes + overhead_bytes <= wire and (
            text_budget is None or len(chars) + overhead_chars <= text_budget
        ):
            consumed, selected = end, len(chars)
        # A later EOF page can fit without a continuation footer, so only
        # stop early once even the shorter form would overflow.
        if shown_bytes + header_bytes + digits > wire or (
            text_budget is not None and len(chars) + header_ch + digits > text_budget
        ):
            break
    output = "".join(chars[:selected])
    cursor = start + consumed
    left = total - cursor
    # Incomplete live tails have no complete token yet. Do not suggest polling
    # the same cursor, but retain accounting for their pending raw bytes.
    no_new = running and not offered
    if not selected and left and not no_new:
        raise process_output.OutputBudgetError("task_output budget too small for a complete page")
    prefix = header(cursor)
    suffix = f"\nNo new output. {process_output.COMPLETION_GUIDANCE}" if no_new else footer(cursor, left) if left else ""
    extra_text = len(prefix) + len(suffix)
    extra_bytes = len(prefix.encode()) + len(suffix.encode())
    if extra_bytes > wire or (text_budget is not None and extra_text > text_budget):
        raise process_output.OutputBudgetError("task_output budget too small for status")
    if note is not None:
        note_bytes = wire if output else wire - extra_bytes
        if not output and text_budget is not None:
            note = note[:text_budget - extra_text]
        note = note.encode()[:note_bytes].decode(errors="ignore")
    result = {
        "task_id": task_id, "output": output, "cursor": cursor, "running": running,
        "exit_code": exit_code, "has_more": left > 0, "total_bytes": total,
        "remaining_bytes": left, "output_location": location,
    }
    if note is not None:
        result["note"] = note
    if no_new:
        result["no_new_output"] = True
    content = prefix + (output or note or "")
    return process_output.OutputPage((content.rstrip() if no_new else content) + suffix, result)


def _page_or_error(fit: Any, data: bytes, **kwargs: Any) -> object:
    try:
        page = fit(data, **kwargs)
    except process_output.OutputBudgetError as exc:
        return ("error", str(exc))
    return (page.content, page.result)


def _random_data(rng: random.Random, size: int) -> bytes:
    kind = rng.choice(("ascii", "ascii", "utf8", "invalid", "ascii-then-utf8"))
    if kind == "ascii":
        return bytes(rng.choice(b"ab c\n") for _ in range(size))
    if kind == "invalid":
        pool = [b"a", b"\n", b"\xff", b"\xe2", b"\xc3", b"\xa9", "\u00e9".encode(), "\u2713".encode()]
    else:
        pool = [b"a", b" ", "\u00e9".encode(), "\u2713".encode(), "\U0001f600".encode()]
    if kind == "ascii-then-utf8":
        head = b"x" * rng.choice((9, 10, 2_999, 3_000, 7_999, 8_000, size))
        return (head + b"".join(rng.choice(pool) for _ in range(size)))[:size]
    return b"".join(rng.choice(pool) for _ in range(size))[:size]


def test_output_page_matches_token_fitter_on_random_pages() -> None:
    rng = random.Random(625)
    starts = (0, 1, 5, 9, 90, 995, 9_995, 99_990, 999_995, 9_999_999, 12_345_678)
    for case in range(1_500):
        size = rng.choice((0, 1, 2, 10, 11, 500, 2_999, 3_000, 3_003, 7_900, 8_000, 8_003, rng.randrange(9_001)))
        data = _random_data(rng, size)
        start = max(0, rng.choice(starts) - rng.randrange(size + 1))
        total = start + len(data) + rng.choice((0, 0, 1, 9, 10, 11, 99, 100, 10**6))
        kwargs: dict[str, Any] = {
            "task_id": rng.choice(("t1", "task-\u00e9")), "start": start, "total": total,
            "running": rng.random() < 0.5, "exit_code": rng.choice((None, 0, 1)),
            "note": rng.choice((None, "note")), "raw_limit": rng.choice((10, 3_000, 8_000)),
            "text_budget": rng.choice((None, None, 50, 200, 3_000, 8_000)),
        }
        expected = _page_or_error(_reference_page, data, **kwargs)
        assert _page_or_error(fit_output_page, data, **kwargs) == expected, (case, size, kwargs)


def test_ascii_output_page_matches_token_fitter_at_digit_crossings(monkeypatch: pytest.MonkeyPatch) -> None:
    # Put the binding fit end just before, at and after each place where the
    # cursor or remaining-byte count gains a digit, under a binding wire cap
    # and under a binding text budget.
    module = sys.modules[__name__]
    size = 24
    data = bytes(b"ab c\n"[i % 5] for i in range(size))
    cases = 0
    for power in (1, 2, 3, 4, 7):
        for crossing in (1, 2, 11, size - 1, size):
            start = 10**power - crossing
            totals = {start + size, start + size + 1, start + 10**power}
            totals |= {start + end + 10**j + d for end in (crossing, 13) for j in range(4) for d in (-1, 0, 1)}
            for total in sorted(t for t in totals if t >= start + size):
                kwargs: dict[str, Any] = {
                    "task_id": "t1", "start": start, "total": total, "running": False,
                    "exit_code": 0, "note": None, "raw_limit": size,
                }
                full = _reference_page(data, **kwargs, text_budget=None)
                overhead = len(full.content) - len(full.result["output"])
                for limit in range(overhead - size - 3, overhead + size + 3):
                    for wire, text_budget in ((limit, None), (TOOL_OUTPUT_MAX_BYTES, limit)):
                        monkeypatch.setattr(process_output, "TOOL_OUTPUT_MAX_BYTES", wire)
                        monkeypatch.setattr(module, "TOOL_OUTPUT_MAX_BYTES", wire)
                        call = dict(kwargs, text_budget=text_budget)
                        expected = _page_or_error(_reference_page, data, **call)
                        assert _page_or_error(fit_output_page, data, **call) == expected, (wire, call)
                        cases += 1
    assert cases > 10_000


def test_ascii_output_page_does_not_tokenize_each_byte(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    tokens = process_output._utf8_tokens

    def counted(data: bytes, *, live_tail: bool):
        calls.append(len(data))
        return tokens(data, live_tail=live_tail)

    # test-contract: complexity ASCII pages are fitted in closed form, not per byte
    monkeypatch.setattr(process_output, "_utf8_tokens", counted)
    data = (b"compiling module zeta.tools.bash ... ok\n" * 300)[:8_003]
    page = fit_output_page(
        data, task_id="t1", start=0, total=10**6, running=True, exit_code=None,
        note=None, raw_limit=8_000, text_budget=None,
    )
    assert calls == [], "ASCII pages must not walk the per-byte token loop"
    assert page.result["output"] == data[: page.result["cursor"]].decode()
