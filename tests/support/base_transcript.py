"""Base 0ec3c92d0 follow-tail paint, used only as a live-stream paint oracle."""

from zeta.tui.transcript.streaming_text import StreamingText

from .full_transcript import FullTranscript


class BaseTranscript(FullTranscript):
    """Paint a live tail with base's bounded clip, everything else in full."""

    def _tail_lines(self, width: int, height: int, *, settled_only: bool = False):
        if settled_only:
            return None  # Base painted active-card frames from the full projection.
        # Base 0ec3c92d0 TranscriptVirtualMixin._tail_lines, verbatim.
        lines = []
        trimming_trailing_blanks = True
        reached_start = True
        for unit in reversed(self._units):
            if unit is None:
                unit_lines = [[]]
            elif isinstance(unit.value, StreamingText):
                _base_offset, unit_lines = self._streaming_tail_lines(
                    unit.value, width, height
                )
            else:
                unit_lines = self._unit_parsed_lines(unit, width)
            if trimming_trailing_blanks:
                unit_lines = list(unit_lines)
                while unit_lines and not unit_lines[-1]:
                    unit_lines.pop()
                trimming_trailing_blanks = not unit_lines
            if unit_lines:
                lines[:0] = unit_lines
            if len(lines) >= height and not trimming_trailing_blanks:
                reached_start = False
                break
        if reached_start:
            while lines and not "".join(fragment[1] for fragment in lines[0]):
                lines.pop(0)
        lines = lines[-height:] or [[]]
        # Base had no painted-row addresses; the screen does not use them.
        return lines, [(None, 0)] * len(lines)
