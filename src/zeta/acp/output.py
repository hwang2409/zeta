"""Bounded ACP reply display and independent closing-report input."""

import json
from dataclasses import dataclass

from ..input_redaction import redact_oauth_callbacks
from ..memory.safety import redact_secrets

OUTPUT_BYTES = 10_000
# A valid report can include 8,000 Unicode characters plus framing and fields.
_REPORT_BYTES = 33_000
# The receipt stores the text more than once in ASCII-escaped JSON. Charge
# the escaped size here so non-ASCII output cannot crowd out the failure reason.
_PARTIAL_BYTES = 1_200
_TRUNCATION = "\n[ACP reply truncated]"


@dataclass(frozen=True)
class PromptReply:
    text: str
    report_text: str
    truncated: bool


class PromptOutput:
    """Keep a monotonic display prefix and a separate, line-aligned report suffix."""

    def __init__(self) -> None:
        self._prefix = bytearray()
        self._suffix = bytearray()
        self._suffix_cut = False
        self._truncated = False

    @property
    def has_text(self) -> bool:
        return bool(self._prefix)

    def append(self, text: str) -> str:
        data = text.encode()
        overflow = len(self._suffix) + len(data) - _REPORT_BYTES
        if overflow > 0:
            self._suffix_cut = True
            if overflow >= len(self._suffix):
                self._suffix[:] = data[-_REPORT_BYTES:]
            else:
                del self._suffix[:overflow]
                self._suffix.extend(data)
        else:
            self._suffix.extend(data)
        if self._truncated:
            return ""
        kept = data[:OUTPUT_BYTES - len(self._prefix)].decode(errors="ignore")
        kept_data = kept.encode()
        self._prefix.extend(kept_data)
        if len(data) > len(kept_data):
            self._truncated = True
            return kept + _TRUNCATION
        return kept

    def display_text(self) -> str:
        return self._prefix.decode() + (_TRUNCATION if self._truncated else "")

    def reply(self) -> PromptReply:
        suffix = self._suffix.partition(b"\n")[2] if self._suffix_cut else self._suffix
        return PromptReply(self.display_text(), suffix.decode(), self._truncated)

    def partial_report(self) -> str:
        # Only a failed prompt reports partial work, and its last line may be cut
        # (by truncation, a wire failure, or a timeout). Omit it before redaction:
        # a cut secret can be too short to match, so never copy it to the receipt.
        prefix = self._prefix.rpartition(b"\n")[0]
        safe = redact_secrets(redact_oauth_callbacks(prefix.decode()))
        # A failed prompt or the prefix boundary can cut off a multiline key
        # before its closing marker, so omit any remaining PEM block.
        if (begin := safe.lower().find("-----begin ")) != -1:
            safe = safe[:begin]
        safe = safe.strip()
        if len(json.dumps(safe)) <= _PARTIAL_BYTES:
            return safe
        budget = _PARTIAL_BYTES - len(json.dumps("…"))
        for index, char in enumerate(safe):
            budget -= len(json.dumps(char)) - 2
            if budget < 0:
                return safe[:index] + "…"
        raise AssertionError("over-budget excerpt did not truncate")
