"""Read OSC 8 hyperlinks from raw terminal output, as a terminal would."""

from __future__ import annotations

import re

_TOKEN = re.compile(
    r"\x1b\]8;([^;\x1b]*);([^\x1b]*)\x1b\\"  # OSC 8 open or close
    r"|\x1b\[[0-?]*[ -/]*[@-~]"  # CSI: cursor moves, SGR, erase
    r"|\x1b[^\[\]]"  # other two-byte escapes
    r"|[\x00-\x1f]"  # controls, \r and \n
    r"|(.)",  # one printed cell
    re.DOTALL,
)


def written_links(raw: str) -> dict[str, str]:
    """Return each link target with the cells written under it, in write order.

    Fails if a link is open when the frame ends: it would leak into the shell.
    """

    linked: dict[str, str] = {}
    current = None
    for match in _TOKEN.finditer(raw):
        if match.group(2) is not None:
            current = match.group(2) or None
        elif match.group(3) is not None and current is not None:
            linked[current] = linked.get(current, "") + match.group(3)
    assert current is None, "a link is still open at the end of the frame"
    return linked
