from __future__ import annotations

import random
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest

from zeta.tools.edit import _match_replacements

if TYPE_CHECKING:
    from zeta.protocol.types import StructuredToolResult


def _reference_match(
    content: str,
    replacements: list[tuple[str, str]],
    raw_path: str,
    *,
    batch: bool,
) -> list[tuple[int, int, str, int]] | str:
    """The matcher before ZETA-108: a full overlapping count per old_string."""

    def count(old_string: str) -> int:
        total = 0
        start = 0
        while (match := content.find(old_string, start)) != -1:
            total += 1
            start = match + 1
        return total

    matches: list[tuple[int, int, str, int]] = []
    for index, (old_string, new_string) in enumerate(replacements):
        label = f"edits {index + 1}: " if batch else ""
        match_count = count(old_string)
        if match_count == 0:
            return f"{label}old_string not found in {raw_path}"
        if match_count > 1:
            return (
                f"{label}old_string found {match_count} times in "
                f"{raw_path}; must be unique"
            )
        start = content.find(old_string)
        matches.append((start, start + len(old_string), new_string, index))
    matches.sort(key=lambda match: match[0])
    for previous, current in pairwise(matches):
        if current[0] < previous[1]:
            return f"edits {previous[3] + 1} and {current[3] + 1} overlap in {raw_path}"
    return matches


def _assert_match_result(
    actual: list[tuple[int, int, str, int]] | StructuredToolResult,
    expected: list[tuple[int, int, str, int]] | str,
    content: str,
    *,
    case: object = None,
) -> None:
    if isinstance(expected, list):
        assert actual == expected, case
        return
    assert isinstance(actual, dict), case
    assert actual["isError"] is True, case
    structured = actual["structuredContent"]
    assert isinstance(structured, dict), case
    assert structured["error"]["message"] == expected, case
    blocks = actual["content"]
    assert blocks and blocks[0]["text"] == expected, case
    if expected.endswith("old_string not found in f"):
        assert "current_excerpt" in structured, case
        excerpt = structured["current_excerpt"]
        assert isinstance(excerpt["start_line"], int), case
        assert 1 <= excerpt["start_line"] <= content.count("\n") + 1, case
        assert isinstance(excerpt["text"], str), case
        assert len(excerpt["text"]) <= 800, case
        assert excerpt["text"] in content, case
        assert len(blocks) == 2, case
        assert blocks[1]["text"] == (
            f"current excerpt (from line {excerpt['start_line']}):\n{excerpt['text']}"
        ), case
    else:
        assert "current_excerpt" not in structured, case
        assert len(blocks) == 1, case


@pytest.mark.parametrize(
    ("content", "replacements", "batch", "expected"),
    [
        ("aaaa", [("aa", "b")], False, "old_string found 3 times in f; must be unique"),
        ("abc", [("", "x")], False, "old_string found 4 times in f; must be unique"),
        ("", [("", "x")], False, [(0, 0, "x", 0)]),
        ("abc", [("zz", "x")], False, "old_string not found in f"),
        ("abc", [("zz", "x")], True, "edits 1: old_string not found in f"),
        ("abcabc", [("a", "x"), ("abc", "y")], True, "edits 1: old_string found 2 times in f; must be unique"),
        ("abcd", [("cd", "x"), ("bc", "y")], True, "edits 2 and 1 overlap in f"),
        ("abcd", [("bc", "x"), ("bc", "y")], True, "edits 1 and 2 overlap in f"),
        ("abcd", [("cd", "x"), ("ab", "y")], True, [(0, 2, "y", 1), (2, 4, "x", 0)]),
        ("é😀e\u0301", [("😀", "x"), ("e\u0301", "y")], True, [(1, 2, "x", 0), (2, 4, "y", 1)]),
        ("é😀e\u0301", [("e", "x")], False, [(2, 3, "x", 0)]),
    ],
)
def test_match_replacements_semantics(
    content: str,
    replacements: list[tuple[str, str]],
    batch: bool,
    expected: list[tuple[int, int, str, int]] | str,
) -> None:
    _assert_match_result(_match_replacements(content, replacements, "f", batch=batch), expected, content)
    assert _reference_match(content, replacements, "f", batch=batch) == expected


def test_match_replacements_equals_old_implementation_on_random_corpus() -> None:
    rng = random.Random(108)
    for _ in range(3000):
        # the small alphabet reaches ambiguity, the large one unique and overlapping matches
        alphabet = rng.choice(["ab\né😀", "abcdefghijklmnopqrstuvwxyz é😀\n"])
        content = "".join(rng.choices(alphabet, k=rng.randrange(0, 200)))
        replacements = []
        for _ in range(rng.randrange(1, rng.choice([6, 51]))):
            if content and rng.random() < 0.7:
                start = rng.randrange(len(content))
                old_string = content[start : start + rng.randrange(1, 8)]
            else:
                old_string = "".join(rng.choices(alphabet, k=rng.randrange(0, 4)))
            replacements.append((old_string, rng.choice(["", "x", "😀"])))
        batch = len(replacements) > 1 or rng.random() < 0.5
        expected = _reference_match(content, replacements, "f", batch=batch)
        _assert_match_result(
            _match_replacements(content, replacements, "f", batch=batch),
            expected,
            content,
            case=(content, replacements),
        )
