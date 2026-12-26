"""Approval rule syntax: ``tool`` or ``tool(pattern)``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ApprovalRule:
    """One allow/deny/ask entry with optional action and subject scope.

    ``read`` matches every ``read`` call. ``bash(git status*)`` matches a
    ``bash`` call whose declared subject argument (``command`` for ``bash``)
    satisfies ``fnmatch.fnmatchcase`` against the pattern. That is the only
    matching mode: a misread pattern is an unintended auto-approval, so
    predictability beats expressiveness here.
    """

    tool: str
    subject_pattern: str | None = None
    action: str | None = None

    @property
    def pattern(self) -> str | None:
        """Compatibility spelling for the subject glob."""

        return self.subject_pattern

    def __str__(self) -> str:
        if self.action is not None:
            scope = self.action
            if self.subject_pattern is not None:
                scope += f" {self.subject_pattern}"
            return f"{self.tool}({scope})"
        if self.subject_pattern is None:
            return self.tool
        return f"{self.tool}({self.subject_pattern})"


def exact_pattern(subject: str) -> str:
    """Return the subject pattern that matches only ``subject`` itself."""

    return "".join(f"[{c}]" if c in "*?[" else c for c in subject)


def parse_approval_rule(text: str) -> ApprovalRule:
    """Parse ``tool`` or ``tool(pattern)``; anything else is a ``ValueError``.

    The tool name may not be empty or contain whitespace or parentheses, and
    the pattern may not be empty. The pattern is taken verbatim.
    """

    if type(text) is not str:
        raise ValueError(
            f"invalid approval rule {text!r}: expected a string, "
            f"got {type(text).__name__}"
        )
    if "(" not in text:
        tool, pattern = text, None
    elif text.endswith(")"):
        tool, pattern = text[:-1].split("(", 1)
        if not pattern:
            raise ValueError(f"invalid approval rule {text!r}: empty argument pattern")
        if pattern.endswith(" ") and "(" not in pattern and ")" not in pattern:
            raise ValueError(f"invalid approval rule {text!r}: empty subject pattern")
    else:
        raise ValueError(
            f"invalid approval rule {text!r}: missing closing parenthesis; "
            "expected 'tool' or 'tool(pattern)'"
        )
    if not tool or "(" in tool or ")" in tool or any(ch.isspace() for ch in tool):
        raise ValueError(
            f"invalid approval rule {text!r}: tool name must be nonempty "
            "with no whitespace or parentheses"
        )
    return ApprovalRule(tool, pattern)
