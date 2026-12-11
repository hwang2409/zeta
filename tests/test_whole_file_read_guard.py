"""A whole-file read of a session-style file goes through ``read_session_file``.

Writers publish these files by atomic replace, and Linux path lookup can keep returning
the replaced inode (link count 0) until the rename finishes. ``read_session_file`` returns
that complete earlier copy; ``open_session_file`` raises ``SessionFileReplaced`` after its
retries. Whole-file reads built on ``open_session_file`` failed this way twice (ZETA-475:
agent lifecycle reads, then accounts.json and oauth.json).
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "src" / "zeta"
FIX = (
    "read the whole file with read_session_file(directory_fd, name) "
    "(src/zeta/core/session_files.py); it survives an atomic replace"
)

# Functions that open with open_session_file and read to EOF on purpose, with the reason.
ALLOWED = {
    ("project_inbox.py", "_spilled_body"): "the same open serves a capped read; bodies are written once",
    ("session_retention/__init__.py", "_read_json"): "checks the size and charges the scan budget on the fd first",
    ("tools/agent/__init__.py", "_read_agent_transcript"): "checks an fstat cache key on the fd first",
    ("tui/_attachments.py", "_read_attachment"): "sniffs the type and checks the size on the fd first",
}


def _read_only_open(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "open_session_file"):
        return False
    flags = {child.attr for arg in node.args[2:] for child in ast.walk(arg) if isinstance(child, ast.Attribute)}
    return "O_RDONLY" in flags and not flags & {"O_RDWR", "O_WRONLY"}


def _read_to_eof(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "read"
        and not node.keywords
        and (not node.args or (isinstance(node.args[0], ast.Constant) and node.args[0].value in (None, -1)))
    )


def _own_nodes(function: ast.AST):
    """Nodes of ``function`` outside its nested functions."""
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _whole_file_reads(tree: ast.AST, where: str) -> list[tuple[str, str]]:
    found = []
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = list(_own_nodes(function))
        if any(map(_read_only_open, nodes)) and any(map(_read_to_eof, nodes)):
            found.append((where, function.name))
    return found


def test_whole_file_reads_use_read_session_file() -> None:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        where = path.relative_to(SRC).as_posix()
        found += _whole_file_reads(ast.parse(path.read_text(), str(path)), where)
    offending = [f"{where}:{name}: open_session_file(..., O_RDONLY) then .read() to EOF; {FIX}"
                 for where, name in found if (where, name) not in ALLOWED]
    assert not offending, "\n".join(offending)
    assert set(found) == set(ALLOWED), f"stale ALLOWED entries: {set(ALLOWED) - set(found)}"


def test_guard_flags_a_whole_file_read_through_open_session_file() -> None:
    source = (
        "def read_it(directory_fd):\n"
        "    with os.fdopen(open_session_file(directory_fd, 'x.json', os.O_RDONLY), 'rb') as handle:\n"
        "        return handle.read()\n"
    )
    assert _whole_file_reads(ast.parse(source), "x.py") == [("x.py", "read_it")]
