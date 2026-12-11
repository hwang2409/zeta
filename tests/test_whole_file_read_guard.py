"""A whole-file read of a session-style file goes through ``read_session_file``.

Writers publish these files by atomic replace, and Linux path lookup can keep returning
the replaced inode (link count 0) until the rename finishes. ``read_session_file`` returns
that complete earlier copy; ``open_session_file`` raises ``SessionFileReplaced`` after its
retries. Whole-file reads built on ``open_session_file`` failed this way in ZETA-475
(lifecycle and account reads) and ZETA-487 (bounded reads).

This checks stream reads in the same function as the open, not raw descriptor I/O
or data flow across helper calls.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src" / "zeta"
FIX = (
    "read the whole file with read_session_file(directory_fd, name, limit=...) "
    "(src/zeta/core/session_files.py); it survives an atomic replace"
)

# Descriptor reads that are not replaceable with a whole-file bytes read.
ALLOWED = {
    ("project_inbox.py", "_spilled_body"): "the descriptor branch validates or returns a truncated prefix",
    ("session_retention/pin.py", "is_retention_pinned"): "a replaced pin must be treated as unsafe, not as a snapshot",
    ("session_retention/pin.py", "_safe_sidecar"): "pin mutation requires validating a still-linked sidecar",
    ("tools/agent/__init__.py", "_read_agent_transcript"): "looks up a cache key before reading and rechecks it on the same fd after",
    ("tui/_attachments.py", "_read_attachment"): "sniffs a prefix before deciding whether the file can be read in full",
    ("tui/agent_view_state.py", "_read_bounded_messages"): "seeks into the transcript and streams its tail",
}


def _read_only_open(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "open_session_file"):
        return False
    flags = {child.attr for arg in node.args[2:] for child in ast.walk(arg) if isinstance(child, ast.Attribute)}
    return "O_RDONLY" in flags and not flags & {"O_RDWR", "O_WRONLY"}


def _stream_read(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "read"
        and not (isinstance(node.func.value, ast.Name) and node.func.value.id == "os")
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
        if any(map(_read_only_open, nodes)) and any(map(_stream_read, nodes)):
            found.append((where, function.name))
    return found


def test_whole_file_reads_use_read_session_file() -> None:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        where = path.relative_to(SRC).as_posix()
        found += _whole_file_reads(ast.parse(path.read_text(), str(path)), where)
    offending = [f"{where}:{name}: open_session_file(..., O_RDONLY) and a stream .read(...); {FIX}"
                 for where, name in found if (where, name) not in ALLOWED]
    assert not offending, "\n".join(offending)
    assert set(found) == set(ALLOWED), f"stale ALLOWED entries: {set(ALLOWED) - set(found)}"


@pytest.mark.parametrize("argument", ["", "limit + 1"])
def test_guard_flags_a_whole_file_read_through_open_session_file(argument: str) -> None:
    source = (
        "def read_it(directory_fd):\n"
        "    with os.fdopen(open_session_file(directory_fd, 'x.json', os.O_RDONLY), 'rb') as handle:\n"
        f"        return handle.read({argument})\n"
    )
    assert _whole_file_reads(ast.parse(source), "x.py") == [("x.py", "read_it")]
