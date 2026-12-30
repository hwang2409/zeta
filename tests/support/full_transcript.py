"""Pre-optimization full transcript projection, used only as a paint oracle."""

from zeta.tui import theme
from zeta.tui.transcript.transcript import TranscriptWidget
from zeta.tui.transcript.transcript_virtual import PaintProjection


class FullTranscript(TranscriptWidget):
    def _tail_lines(self, width: int, height: int, *, settled_only: bool = False) -> None:
        return None

    def _parsed_projection(self, width: int) -> PaintProjection:
        if width in self._parsed_cache:
            return self._parsed_cache[width]
        # The old _assembled_lines loop and trims, with unit/local addresses
        # carried alongside for today's painted-frame input dispatch.
        lines, rows = [], []
        for unit in self._units:
            fragments = [[]] if unit is None else self._unit_parsed_lines(unit, width)
            lines.extend(fragments)
            rows.extend((unit, i) for i in range(len(fragments)))
        while lines and not lines[-1]:
            lines.pop()
            rows.pop()
        while lines and not ''.join(fragment[1] for fragment in lines[0]):
            lines.pop(0)
            rows.pop(0)
        if not lines:
            lines, rows = [[]], [(None, 0)]
        limited = self._limit_lines(
            list(zip(lines, rows)),
            first_line=lambda row: ''.join(fragment[1] for fragment in row[0]),
            marker=lambda text: ([(theme.DIM, text)], (None, 0)),
        )
        projection = ([line for line, _ in limited], [row for _, row in limited])
        self._parsed_cache[width] = projection
        return projection
