from __future__ import annotations

import pytest

from zeta.protocol import TOOL_OUTPUT_MAX_BYTES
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
