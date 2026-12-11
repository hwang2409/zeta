"""Reject new low-signal test patterns found on added diff lines."""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TIME_ERROR = (
    "wait on a readiness event or inject a clock; timeouts are hang guards only "
    "(use '# test-contract: latency <reason>' on this line or the line above only "
    "when real product latency is the contract)"
)
SHORT_TIMEOUT_ERROR = (
    "use a generous hang guard, hang_guard(N) with N >= 10 from "
    "tests/support/owned.py, and wait on the event; use an injected clock for "
    "timeout behavior"
)
LITERAL_HANG_GUARD_ERROR = (
    "literal hang guard does not scale on slow runners: use "
    "await_or_fail(x, what=...) or hang_guard(N) from tests/support/owned.py"
)
DIGEST_ERROR = "assert semantic fields, not a hash"
CONTRACT_ERROR = (
    "assert through <public interface> or mark the contract with "
    "'# test-contract: complexity <reason>', 'durability <reason>', or "
    "'seam <reason>' on this line or the line above"
)
CONTRACT_KINDS = {
    "bootstrap",
    "complexity",
    "durability",
    "latency",
    "seam",
    "transport",
}
# A transport marker only names a non-serve reader; it does not excuse a missing deadline.
DEADLINE_MARKER_KINDS = CONTRACT_KINDS - {"transport"}
ASYNC_BLOCKING_CODE = "TQ007"
ASYNC_BLOCKING_ERROR = (
    "sync filesystem call {call} in async def {function} blocks the event loop; "
    "move it off the loop with `await asyncio.to_thread(...)`, or mark a reviewed "
    "exception with `# async-blocking: <reason>`"
)
ASYNC_PATH_METHODS = {
    "is_dir",
    "is_file",
    "exists",
    "stat",
    "lstat",
    "open",
    "read_text",
    "read_bytes",
    "write_text",
    "write_bytes",
    "mkdir",
    "unlink",
    "rename",
    "replace",
    "iterdir",
    "glob",
    "rglob",
    "resolve",
    "touch",
}
ASYNC_OS_FUNCTIONS = {
    "stat",
    "lstat",
    "open",
    "scandir",
    "listdir",
    "makedirs",
    "remove",
    "unlink",
    "rename",
    "replace",
}
ASYNC_SHUTIL_FUNCTIONS = {
    "copy",
    "copy2",
    "copyfile",
    "copytree",
    "move",
    "rmtree",
    "make_archive",
    "unpack_archive",
}
ASYNC_PATH_NAME_HINTS = {"path", "directory", "root", "cwd", "file", "dir"}
GLOBAL_BOOTSTRAP_ERROR = (
    "global test bootstrap {name} hides production startup; use a local fixture "
    "and a real subprocess test; use '# test-contract: bootstrap <reason>' on "
    "this line or the line above for an intended session-wide harness setting"
)
MIN_HANG_GUARD_SECONDS = 10
AWAIT_DEADLINE_ERROR = (
    "await without a deadline: use `await await_or_fail(x, what=...)` "
    "(tests/support/owned.py), or asyncio.wait_for(x, hang_guard())"
)
POLLING_SPIN_ERROR = (
    "polling loop without a deadline: wrap the wait in await_or_fail "
    "(tests/support/owned.py) or give it an explicit deadline "
    "(asyncio.timeout(hang_guard(N))), or wait on an event set by the producer"
)
SYNC_DEADLINE_ERROR = (
    "blocking wait without a deadline: pass timeout=hang_guard() "
    "(tests/support/owned.py)"
)
AWAIT_DEADLINE_CODE = "TQ004"
RATCHET_PATH = Path("tests/test_quality_ratchet.txt")
POLLING_SPIN_RATCHET_PATH = Path("tests/test_polling_spin_ratchet.txt")
GLOBAL_BOOTSTRAP_ALLOWLIST = {
    "ZETA_TEST_PARENT_PID",  # harness identity for child-process ownership checks
    "ZETA_STALL_WATCHDOG",  # disables an unrelated watchdog during test setup
    "ZETA_TEST_AUDIT_LEDGER",  # passes the fixture's audit destination to children
    "ZETA_TEST_LIVE_HOME",  # identifies the guarded live-home fixture
    "ZETA_TEST_OWNERSHIP_TOKEN",  # authenticates writes from guarded children
}
RAW_SERVE_READ_CODE = "TQ008"
RAW_SERVE_READ_ERROR = (
    "raw serve-socket read bypasses the shared client: use "
    "tests/support/server_client.py read helpers (send + read_until), which keep "
    "reading until every sent request has its response; mark a reader that is "
    "not a newline JSON-RPC serve socket with "
    "'# test-contract: transport <reason>' on this line or the line above"
)
# Serve frames on a socket are newline-framed, so readline is the only raw read the
# shared client can replace; readuntil/readexactly read HTTP or websocket framing.
RAW_SERVE_READ_METHODS = {"readline"}
SERVE_CLIENT_MODULE = Path("tests/support/server_client.py")
RAW_SERVE_WRITE_CODE = "TQ009"
RAW_SERVE_WRITE_ERROR = (
    "send serve requests with tests/support/server_client.py send() so read "
    "helpers and close_serve read the response; mark a deliberate malformed or "
    "raw-transport frame with '# test-contract: transport <reason>'"
)
RAW_SERVE_WRITE_METHODS = {"write", "writelines"}
STDLIB_HTTP_SERVER_CODE = "TQ010"
STDLIB_HTTP_SERVER_ERROR = (
    "stdlib HTTPServer.server_bind calls socket.getfqdn, which stalls ~35 s on "
    "macOS CI: use LoopbackHTTPServer from tests/support/http_servers.py"
)
STDLIB_HTTP_SERVERS = {"HTTPServer", "ThreadingHTTPServer"}


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    column: int
    code: str
    message: str

    def render(self) -> str:
        return f"{self.path}:{self.line}:{self.column}: {self.code} {self.message}"


def _normalized_diff_line(line: str) -> str:
    return re.sub(r"\s+", "", line)


def _diff_header_path(value: str) -> Path | None:
    if value == "/dev/null":
        return None
    return Path(value[2:] if value.startswith(("a/", "b/")) else value)


def _added_lines(diff: str) -> dict[Path, set[int]]:
    added_by_path: dict[Path, list[tuple[int, str]]] = {}
    deleted_by_path: dict[Path, list[str]] = {}
    source_path: Path | None = None
    destination_path: Path | None = None
    new_line = 0
    hunk = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            source_path = None
            destination_path = None
            new_line = 0
            header = line.removeprefix("diff --git ")
            if header.startswith("a/") and " b/" in header:
                source, destination = header.split(" b/", 1)
                source_path = _diff_header_path(source)
                destination_path = _diff_header_path(f"b/{destination}")
            continue
        if line.startswith("--- "):
            source_path = _diff_header_path(line[4:])
            continue
        if line.startswith("+++ "):
            destination_path = _diff_header_path(line[4:])
            if destination_path is not None:
                added_by_path.setdefault(destination_path, [])
                deleted_by_path.setdefault(destination_path, [])
            continue
        match = hunk.match(line)
        if match:
            new_line = int(match.group(1))
            continue
        if destination_path is None:
            continue
        if line.startswith("+"):
            added_by_path[destination_path].append(
                (new_line, _normalized_diff_line(line[1:]))
            )
            new_line += 1
        elif line.startswith("-") and source_path is not None:
            deleted_by_path[destination_path].append(_normalized_diff_line(line[1:]))
        elif line.startswith(" "):
            new_line += 1

    changed: dict[Path, set[int]] = {}
    for changed_path, additions in added_by_path.items():
        unmatched_deletions = deleted_by_path[changed_path].copy()
        changed[changed_path] = set()
        for line_number, normalized in additions:
            if normalized in unmatched_deletions:
                unmatched_deletions.remove(normalized)
            else:
                changed[changed_path].add(line_number)
    return changed


def _file_diff_lines(diff: str, path: Path) -> list[str] | None:
    selected: list[str] | None = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if selected is not None:
                break
            continue
        if line.startswith("+++ "):
            selected = [] if _diff_header_path(line[4:]) == path else None
        elif selected is not None:
            selected.append(line)
    return selected


def _destination_cursor(match: re.Match[str]) -> int:
    start = int(match.group(1))
    count = int(match.group(2) or 1)
    return start if count == 0 else start - 1


def _base_source(diff: str, path: Path, source: str) -> str | None:
    file_diff = _file_diff_lines(diff, path)
    if file_diff is None:
        return None

    current = source.splitlines()
    previous: list[str] = []
    cursor = 0
    in_hunk = False
    hunk = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    for line in file_diff:
        if match := hunk.match(line):
            next_cursor = _destination_cursor(match)
            previous.extend(current[cursor:next_cursor])
            cursor = next_cursor
            in_hunk = True
        elif in_hunk and line.startswith(" "):
            previous.append(current[cursor])
            cursor += 1
        elif in_hunk and line.startswith("+"):
            cursor += 1
        elif in_hunk and line.startswith("-"):
            previous.append(line[1:])
    previous.extend(current[cursor:])
    ending = "\n" if previous and source.endswith("\n") else ""
    return "\n".join(previous) + ending


def _is_test_path(path: Path) -> bool:
    return path.suffix == ".py" and (
        path.name.startswith("test_") or "tests" in path.parts
    )


def _rule_families(path: Path) -> set[str]:
    families: set[str] = set()
    if _is_test_path(path) or path.name in {"conftest.py", "sitecustomize.py"}:
        families.add("test")
    if path.parts[:2] == ("src", "zeta"):
        families.add("async")
    return families


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _literal_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        value = float(node.operand.value)
        return value if isinstance(node.op, ast.UAdd) else -value
    return None


def _marker(lines: list[str], line: int) -> tuple[str, str] | None:
    for candidate in (line, line - 1):
        if candidate < 1 or candidate > len(lines):
            continue
        marker_line = lines[candidate - 1]
        if candidate == line - 1 and not marker_line.lstrip().startswith("#"):
            continue
        match = re.search(
            r"#\s*test-contract:\s*([a-z-]+)(?:\s+([^#\s].*?))?\s*$",
            marker_line,
        )
        if match and match.group(1) in CONTRACT_KINDS and match.group(2):
            return match.group(1), match.group(2).strip()
        match = re.search(r"#\s*async-blocking:\s*([^#\s].*?)\s*$", marker_line)
        if match:
            return "async-blocking", match.group(1).strip()
    return None


def _has_marker(lines: list[str], line: int, contracts: set[str]) -> bool:
    marker = _marker(lines, line)
    return marker is not None and marker[0] in contracts


def _touches_added_line(node: ast.AST, added: set[int]) -> bool:
    end = getattr(node, "end_lineno", node.lineno)
    return any(node.lineno <= line <= end for line in added)


def _contains_timing_reference(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and _name(child.func) in {
            "time.monotonic",
            "time.perf_counter",
            "monotonic",
            "perf_counter",
        }:
            return True
        if isinstance(child, (ast.Name, ast.Attribute)):
            identifier = child.id if isinstance(child, ast.Name) else child.attr
            if "elapsed" in identifier.lower():
                return True
        if (
            isinstance(child, ast.Subscript)
            and isinstance(child.slice, ast.Constant)
            and child.slice.value == "elapsed"
        ):
            return True
    return False


def _serialized_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        if not any(
            isinstance(part, ast.Call)
            and _name(part.func) in {"json.dumps", "pickle.dumps"}
            for part in ast.walk(node.value)
        ):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def _is_serialized_digest(node: ast.AST, serialized_names: set[str]) -> bool:
    for child in ast.walk(node):
        if not isinstance(child, ast.Call) or _name(child.func) not in {
            "hashlib.sha256",
            "sha256",
        }:
            continue
        if not child.args:
            continue
        digest_input = child.args[0]
        if (
            isinstance(digest_input, ast.Name) and digest_input.id in serialized_names
        ) or any(
            isinstance(part, ast.Call)
            and _name(part.func) in {"json.dumps", "pickle.dumps"}
            for part in ast.walk(digest_input)
        ):
            return True
    return False


def _literal_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        try:
            ast.literal_eval(value)
        except (ValueError, TypeError):
            continue
        names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def _is_literal_reference(node: ast.AST, literal_names: set[str]) -> bool:
    return isinstance(node, (ast.Constant, ast.Dict, ast.List, ast.Set, ast.Tuple)) or (
        isinstance(node, ast.Name) and node.id in literal_names
    )


def _private_patch(node: ast.Call) -> bool:
    function = _name(node.func)
    if function.endswith(".setattr") and len(node.args) >= 2:
        target, name = node.args[:2]
        return (isinstance(name, ast.Constant) and str(name.value).startswith("_")) or (
            isinstance(target, ast.Constant)
            and isinstance(target.value, str)
            and target.value.rsplit(".", 1)[-1].startswith("_")
        )
    if function in {"patch", "unittest.mock.patch"} and node.args:
        target = node.args[0]
        return (
            isinstance(target, ast.Constant)
            and isinstance(target.value, str)
            and target.value.rsplit(".", 1)[-1].startswith("_")
        )
    if function.endswith("patch.object") and len(node.args) >= 2:
        name = node.args[1]
        return isinstance(name, ast.Constant) and str(name.value).startswith("_")
    return False


def _mock_contract_assertion(node: ast.AST) -> bool:
    count_names = {"call_count", "await_count", "mock_calls", "call_args_list"}
    assert_methods = (
        "assert_called",
        "assert_not_called",
        "assert_awaited",
        "assert_not_awaited",
        "assert_has_calls",
        "assert_has_awaits",
    )
    if isinstance(node, ast.Assert):
        return any(
            isinstance(child, ast.Attribute) and child.attr in count_names
            for child in ast.walk(node.test)
        )
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        method = _name(node.value.func).rsplit(".", 1)[-1]
        return method.startswith(assert_methods)
    return False


SUBPROCESS_WAIT_FUNCTIONS = {"run", "call", "check_call", "check_output"}
TIMEOUT_CONTEXT_FUNCTIONS = {
    "asyncio.timeout",
    "timeout",
    "asyncio.timeout_at",
    "timeout_at",
}


def _subprocess_wait_names(tree: ast.Module) -> set[str]:
    """Return the call names that reach a subprocess wait function in this file.

    `subprocess.run` always counts; `import subprocess as sp` adds `sp.run` and
    `from subprocess import run as r` adds `r`.
    """
    names = {f"subprocess.{function}" for function in SUBPROCESS_WAIT_FUNCTIONS}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess" and alias.asname:
                    names.update(
                        f"{alias.asname}.{function}"
                        for function in SUBPROCESS_WAIT_FUNCTIONS
                    )
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name in SUBPROCESS_WAIT_FUNCTIONS
            )
    return names


def _deadline_offset(node: ast.AST) -> float | None:
    """Return N from a `clock + N` (or `N + clock`) deadline, else None."""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return None
    right = _literal_number(node.right)
    return right if right is not None else _literal_number(node.left)


def _wait_timeout(node: ast.Call, subprocess_waits: set[str]) -> float | None:
    """Return the literal timeout of a known wait call, else None.

    Only the listed wait calls count, so a product API under test that takes a
    `timeout=` argument is not read as a hang guard.
    """
    function = _name(node.func)
    method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
    keyword_name = "timeout"
    position: int | None = None
    if function in {"asyncio.to_thread", "to_thread"}:
        # to_thread(ready.wait, 3) runs ready.wait(3) in a thread.
        if not node.args:
            return None
        inner = ast.Call(
            func=node.args[0], args=node.args[1:], keywords=node.keywords
        )
        return _wait_timeout(inner, subprocess_waits)
    if function in {"asyncio.wait_for", "wait_for"}:
        position = 1
    elif function in {"asyncio.timeout", "timeout"}:
        keyword_name, position = "delay", 0
    elif function in {"asyncio.timeout_at", "timeout_at"}:
        when = node.args[0] if node.args else next(
            (keyword.value for keyword in node.keywords if keyword.arg == "when"),
            None,
        )
        return None if when is None else _deadline_offset(when)
    elif function in {"await_or_fail", "asyncio.wait"} or function in subprocess_waits:
        pass
    elif method in {"wait", "join", "result"}:
        position = 0
    elif method == "communicate":
        position = 1
    elif method == "get":
        # queue.get(block, timeout) only; dict.get(key, default) and
        # client.get(url, timeout=...) take a non-bool first argument.
        if node.args and not (
            isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, bool)
        ):
            return None
        position = 1
    else:
        return None
    if position is not None and len(node.args) > position:
        return _literal_number(node.args[position])
    for keyword in node.keywords:
        if keyword.arg == keyword_name:
            return _literal_number(keyword.value)
    return None


def _short_hang_guard(node: ast.Call) -> bool:
    """Return whether node is `hang_guard(N)` with a literal N below the floor."""
    if _name(node.func) != "hang_guard":
        return False
    seconds = _literal_number(node.args[0]) if node.args else None
    for keyword in node.keywords:
        if keyword.arg == "seconds":
            seconds = _literal_number(keyword.value)
    return seconds is not None and seconds < MIN_HANG_GUARD_SECONDS


def _timing_findings(
    path: Path, node: ast.AST, lines: list[str], subprocess_waits: set[str]
) -> list[Finding]:
    if isinstance(node, ast.Call):
        timeout = _wait_timeout(node, subprocess_waits)
        message = SHORT_TIMEOUT_ERROR if _short_hang_guard(node) else None
        if timeout is not None and timeout > 0:
            if timeout < MIN_HANG_GUARD_SECONDS:
                message = SHORT_TIMEOUT_ERROR
            # await_or_fail applies hang_guard to its own timeout.
            elif _name(node.func) != "await_or_fail":
                message = LITERAL_HANG_GUARD_ERROR
        if message and not _has_marker(lines, node.lineno, {"latency"}):
            return [Finding(path, node.lineno, node.col_offset + 1, "TQ001", message)]
        if _name(node.func) in {"time.sleep", "asyncio.sleep"}:
            delay = _literal_number(node.args[0]) if node.args else None
            if (
                delay is not None
                and delay > 0
                and not _has_marker(lines, node.lineno, {"latency"})
            ):
                return [
                    Finding(path, node.lineno, node.col_offset + 1, "TQ001", TIME_ERROR)
                ]
    if (
        isinstance(node, ast.Assert)
        and any(isinstance(child, ast.Compare) for child in ast.walk(node.test))
        and _contains_timing_reference(node.test)
        and not _has_marker(lines, node.lineno, {"latency"})
    ):
        return [Finding(path, node.lineno, node.col_offset + 1, "TQ001", TIME_ERROR)]
    return []


def _digest_findings(
    path: Path, node: ast.AST, literal_names: set[str], serialized_names: set[str]
) -> list[Finding]:
    if not isinstance(node, ast.Assert):
        return []
    comparisons = [
        child for child in ast.walk(node.test) if isinstance(child, ast.Compare)
    ]
    violates = any(
        (
            _is_serialized_digest(compare.left, serialized_names)
            and any(
                _is_literal_reference(value, literal_names)
                for value in compare.comparators
            )
        )
        or (
            any(
                _is_serialized_digest(value, serialized_names)
                for value in compare.comparators
            )
            and _is_literal_reference(compare.left, literal_names)
        )
        for compare in comparisons
    )
    if not violates:
        return []
    return [Finding(path, node.lineno, node.col_offset + 1, "TQ002", DIGEST_ERROR)]


def _private_patch_identity(node: ast.Call) -> str:
    return ast.dump(node, include_attributes=False)


def _private_patch_counts(source: str | None) -> Counter[str]:
    if source is None:
        return Counter()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return Counter()
    return Counter(
        _private_patch_identity(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _private_patch(node)
    )


def _new_private_patch_nodes(tree: ast.AST, base_source: str | None) -> set[int]:
    previous = _private_patch_counts(base_source)
    new_nodes: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _private_patch(node):
            continue
        identity = _private_patch_identity(node)
        if previous[identity]:
            previous[identity] -= 1
        else:
            new_nodes.add(id(node))
    return new_nodes


def _node_has_marker(lines: list[str], node: ast.AST, contracts: set[str]) -> bool:
    end = getattr(node, "end_lineno", node.lineno)
    return any(_has_marker(lines, line, contracts) for line in range(node.lineno, end + 1))


def _contract_findings(
    path: Path, node: ast.AST, lines: list[str], new_private_patches: set[int]
) -> list[Finding]:
    violates = (
        isinstance(node, ast.Call)
        and _private_patch(node)
        and id(node) in new_private_patches
    ) or _mock_contract_assertion(node)
    if not violates or _node_has_marker(
        lines, node, {"complexity", "durability", "seam"}
    ):
        return []
    return [Finding(path, node.lineno, node.col_offset + 1, "TQ003", CONTRACT_ERROR)]


def _enclosing_nodes(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> list[ast.AST]:
    ancestors: list[ast.AST] = []
    while node in parents:
        node = parents[node]
        ancestors.append(node)
    return ancestors


def _inside_timeout_context(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    return any(
        isinstance(ancestor, ast.AsyncWith)
        and any(
            isinstance(item.context_expr, ast.Call)
            and _name(item.context_expr.func) in TIMEOUT_CONTEXT_FUNCTIONS
            for item in ancestor.items
        )
        for ancestor in _enclosing_nodes(node, parents)
    )


def _scoped_walk(node: ast.AST) -> list[ast.AST]:
    result: list[ast.AST] = []

    class Visitor(ast.NodeVisitor):
        def generic_visit(self, current: ast.AST) -> None:
            result.append(current)
            for child in ast.iter_child_nodes(current):
                if isinstance(
                    child,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
                ):
                    continue
                self.visit(child)

    Visitor().visit(node)
    return result


def _binds_name(node: ast.AST, name: str, direct_imports: set[int]) -> bool:
    if isinstance(node, ast.Name):
        return node.id == name and not isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.arg):
        return node.arg == name
    if isinstance(node, ast.alias):
        bound = node.asname or node.name.split(".")[0]
        return (node.name == "*" or bound == name) and id(node) not in direct_imports
    return any(
        value == name or isinstance(value, list) and name in value
        for field in ("name", "names", "rest")
        if (value := getattr(node, field, None)) is not None
    )


def _direct_sleep_modules(tree: ast.Module) -> set[str]:
    """Return direct sleep modules whose names have no uncertain binding.

    An unrelated binding anywhere in the file, including a trailing ``del asyncio``
    or a star import, disables that module for the whole file. This deliberate false
    negative avoids scoping false positives.
    """
    direct_aliases: set[int] = set()
    direct_imports: Counter[str] = Counter()
    for statement in filter(lambda node: isinstance(node, ast.Import), tree.body):
        for imported in statement.names:
            if (imported.name, imported.asname) in {("asyncio", None), ("anyio", None)}:
                direct_aliases.add(id(imported))
                direct_imports[imported.name] += 1

    candidates: set[str] = set()
    for module, count in direct_imports.items():
        if count == 1:
            candidates.add(module)

    for node in ast.walk(tree):
        for module in tuple(candidates):
            if _binds_name(node, module, direct_aliases):
                candidates.remove(module)
    return candidates


def _literal_zero_sleep(node: ast.AST, modules: set[str]) -> bool:
    return (
        isinstance(node, ast.Await)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "sleep"
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id in modules
        and bool(node.value.args)
        and isinstance(node.value.args[0], ast.Constant)
        and not isinstance(node.value.args[0].value, bool)
        and node.value.args[0].value == 0
    )


def _finite_polling_timeout(node: ast.AsyncWith) -> bool:
    return any(
        isinstance(call := item.context_expr, ast.Call)
        and _name(call.func) in TIMEOUT_CONTEXT_FUNCTIONS
        and bool(call.args)
        and not (
            isinstance(call.args[0], ast.Constant) and call.args[0].value is None
        )
        for item in node.items
    )


def _polling_spin_findings(
    path: Path,
    tree: ast.Module,
    eligible_nodes: set[ast.AST] | None = None,
) -> list[Finding]:
    modules = _direct_sleep_modules(tree)
    findings: list[Finding] = []

    class Visitor(ast.NodeVisitor):
        deadline_depth = 0

        def _visit_scope(self, node: ast.AST) -> None:
            previous = self.deadline_depth
            self.deadline_depth = 0
            self.generic_visit(node)
            self.deadline_depth = previous

        visit_FunctionDef = _visit_scope
        visit_AsyncFunctionDef = _visit_scope
        visit_ClassDef = _visit_scope

        def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
            self.deadline_depth += _finite_polling_timeout(node)
            self.generic_visit(node)
            self.deadline_depth -= _finite_polling_timeout(node)

        def visit_While(self, node: ast.While) -> None:
            if (
                not self.deadline_depth
                and (eligible_nodes is None or node in eligible_nodes)
                and any(
                    _literal_zero_sleep(child, modules)
                    for child in _scoped_walk(node)
                )
            ):
                findings.append(
                    Finding(
                        path,
                        node.lineno,
                        node.col_offset + 1,
                        AWAIT_DEADLINE_CODE,
                        POLLING_SPIN_ERROR,
                    )
                )
            self.generic_visit(node)

    Visitor().visit(tree)
    return findings


def _inside_deadline_argument(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    child = node
    for ancestor in _enclosing_nodes(node, parents):
        if (
            isinstance(ancestor, ast.Call)
            and _name(ancestor.func)
            in {
                "asyncio.wait_for",
                "wait_for",
                "asyncio.timeout",
                "timeout",
                "await_or_fail",
            }
            and any(child is argument for argument in ancestor.args)
        ):
            return True
        if isinstance(ancestor, (ast.stmt, ast.comprehension)):
            return False
        child = ancestor
    return False


def _enclosing_function_touches_added_line(
    node: ast.AST, added: set[int], parents: dict[ast.AST, ast.AST]
) -> bool:
    return any(
        _touches_added_line(ancestor, added)
        for ancestor in _enclosing_nodes(node, parents)
        if isinstance(ancestor, (ast.AsyncFunctionDef, ast.FunctionDef))
    )


def _is_unbounded_sync_wait(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    return (
        isinstance(node, ast.Call)
        and not node.args
        and not node.keywords
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"join", "wait"}
        and not any(
            isinstance(ancestor, ast.Await)
            for ancestor in _enclosing_nodes(node, parents)
        )
        and not _inside_deadline_argument(node, parents)
    )


def _unwrap_transparent(node: ast.AST) -> ast.AST:
    """Strip asyncio.shield/ensure_future/create_task, zero-arg lambdas, and functools.partial."""
    while True:
        if isinstance(node, ast.Lambda) and not (
            node.args.posonlyargs
            or node.args.args
            or node.args.vararg
            or node.args.kwonlyargs
            or node.args.kwarg
        ):
            node = node.body
            continue
        if (
            isinstance(node, ast.Call)
            and node.args
            and _name(node.func)
            in {
                "asyncio.shield",
                "shield",
                "asyncio.ensure_future",
                "ensure_future",
                "asyncio.create_task",
                "create_task",
                "functools.partial",
                "partial",
            }
        ):
            node = node.args[0]
            continue
        return node


def _is_blocking_to_thread(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or _name(node.func) not in {
        "asyncio.to_thread",
        "to_thread",
    }:
        return False
    if not node.args:
        return False
    target = _unwrap_transparent(node.args[0])
    if isinstance(target, ast.Call):
        target = target.func
    if not isinstance(target, ast.Attribute):
        return False
    if target.attr in {"recv", "recv_into", "read", "readline", "accept"}:
        return True
    return target.attr == "get" and "queue" in _name(target.value).lower()


def _bounded_asyncio_wait(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _name(node.func) == "asyncio.wait"
        and any(
            keyword.arg == "timeout"
            and not (
                isinstance(keyword.value, ast.Constant) and keyword.value.value is None
            )
            for keyword in node.keywords
        )
    )


def _deadline_findings(
    path: Path,
    node: ast.AST,
    lines: list[str],
    parents: dict[ast.AST, ast.AST],
) -> list[Finding]:
    if _is_unbounded_sync_wait(node, parents):
        return (
            []
            if _has_marker(lines, node.lineno, DEADLINE_MARKER_KINDS)
            else [
                Finding(
                    path,
                    node.lineno,
                    node.col_offset + 1,
                    AWAIT_DEADLINE_CODE,
                    SYNC_DEADLINE_ERROR,
                )
            ]
        )
    if not isinstance(node, ast.Await):
        return []
    value = _unwrap_transparent(node.value)
    violates = (
        isinstance(value, (ast.Name, ast.Attribute))
        or _is_blocking_to_thread(value)
        or (
            isinstance(value, ast.Call)
            and (
                _name(value.func) == "asyncio.gather"
                or (isinstance(value.func, ast.Attribute) and value.func.attr == "wait")
            )
        )
    )
    if (
        not violates
        or _has_marker(lines, node.lineno, DEADLINE_MARKER_KINDS)
        or _bounded_asyncio_wait(value)
        or _inside_timeout_context(node, parents)
        or _inside_deadline_argument(node, parents)
    ):
        return []
    return [
        Finding(
            path,
            node.lineno,
            node.col_offset + 1,
            AWAIT_DEADLINE_CODE,
            AWAIT_DEADLINE_ERROR,
        )
    ]


def _scan_added_nodes(
    path: Path,
    nodes: list[ast.AST],
    lines: list[str],
    literal_names: set[str],
    serialized_names: set[str],
    new_private_patches: set[int],
    subprocess_waits: set[str],
) -> list[Finding]:
    findings: list[Finding] = []
    for node in nodes:
        findings.extend(_timing_findings(path, node, lines, subprocess_waits))
        findings.extend(_digest_findings(path, node, literal_names, serialized_names))
        findings.extend(_contract_findings(path, node, lines, new_private_patches))
        findings.extend(_raw_serve_read_findings(path, node, lines))
        findings.extend(_raw_serve_write_findings(path, node, lines))
        findings.extend(_stdlib_http_server_findings(path, node))
    return findings


def _stdlib_http_server_findings(path: Path, node: ast.AST) -> list[Finding]:
    """Flag a test that builds or subclasses a stock stdlib HTTP server."""
    if path == Path("tests/support/http_servers.py"):
        return []
    if isinstance(node, ast.Call):
        names = [node.func]
    elif isinstance(node, ast.ClassDef):
        names = node.bases
    else:
        return []
    if not any(_name(name).rsplit(".", 1)[-1] in STDLIB_HTTP_SERVERS for name in names):
        return []
    return [
        Finding(
            path,
            node.lineno,
            node.col_offset + 1,
            STDLIB_HTTP_SERVER_CODE,
            STDLIB_HTTP_SERVER_ERROR,
        )
    ]


def _raw_serve_read_findings(
    path: Path, node: ast.AST, lines: list[str]
) -> list[Finding]:
    """Flag line reads on a stream reader named like a serve socket reader."""
    if (
        path == SERVE_CLIENT_MODULE
        or not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Attribute)
        or node.func.attr not in RAW_SERVE_READ_METHODS
    ):
        return []
    receiver = _name(node.func.value).rsplit(".", 1)[-1]
    if (
        receiver != "reader" and not receiver.endswith("_reader")
    ) or _has_marker(lines, node.lineno, {"transport"}):
        return []
    return [
        Finding(
            path,
            node.lineno,
            node.col_offset + 1,
            RAW_SERVE_READ_CODE,
            RAW_SERVE_READ_ERROR,
        )
    ]


def _is_jsonrpc_request(node: ast.AST) -> bool:
    """True for a request literal: a dict, or str/bytes text, with both id and method.

    A response has no method and a notification has no id; neither expects a
    response, so neither is a request.
    """
    for child in ast.walk(node):
        if isinstance(child, ast.Dict):
            keys = {key.value for key in child.keys if isinstance(key, ast.Constant)}
            if {"id", "method"} <= keys:
                return True
    text = "".join(
        child.value if isinstance(child.value, str) else child.value.decode("latin-1")
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, (str, bytes))
    )
    return '"id"' in text and '"method"' in text


def _raw_serve_write_findings(
    path: Path, node: ast.AST, lines: list[str]
) -> list[Finding]:
    """Flag a JSON-RPC request literal written to a stream outside the shared client.

    shortcut: a request built in a variable first is not seen; widen to name
    tracking if such writes show up.
    """
    if (
        path == SERVE_CLIENT_MODULE
        or not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Attribute)
        or node.func.attr not in RAW_SERVE_WRITE_METHODS
        or not any(_is_jsonrpc_request(arg) for arg in node.args)
        or _has_marker(lines, node.lineno, {"transport"})
    ):
        return []
    return [
        Finding(
            path,
            node.lineno,
            node.col_offset + 1,
            RAW_SERVE_WRITE_CODE,
            RAW_SERVE_WRITE_ERROR,
        )
    ]


def _scan_deadline_nodes(
    path: Path,
    nodes: list[ast.AST],
    lines: list[str],
    parents: dict[ast.AST, ast.AST],
) -> list[Finding]:
    return [
        finding
        for node in nodes
        for finding in _deadline_findings(path, node, lines, parents)
    ]


def _deadline_nodes(
    nodes: list[ast.AST],
    added_nodes: list[ast.AST],
    added: set[int],
    parents: dict[ast.AST, ast.AST],
) -> list[ast.AST]:
    return [
        node
        for node in nodes
        if node in added_nodes
        or _enclosing_function_touches_added_line(node, added, parents)
    ]


def _env_name(node: ast.AST, source: str) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if node.value.startswith("ZETA_") else None
    return ast.get_source_segment(source, node) or ast.unparse(node)


def _environment_receivers(tree: ast.AST) -> set[str]:
    receivers = {"os.environ"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            for imported in node.names:
                if imported.name == "environ":
                    receivers.add(imported.asname or imported.name)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _name(node.value) == "os.environ"
        ):
            receivers.add(node.targets[0].id)
    return receivers


def _env_receiver(node: ast.AST, receivers: set[str]) -> str | None:
    receiver = _name(node)
    return receiver if receiver in receivers else None


def _literal_key_names(node: ast.Dict, source: str) -> list[str]:
    return [
        name
        for key in node.keys
        if key is not None
        for name in [_env_name(key, source)]
        if name
    ]


def _assignment_bootstrap_names(
    node: ast.Assign | ast.AugAssign, source: str, receivers: set[str]
) -> list[str]:
    if isinstance(node, ast.AugAssign):
        return (
            _literal_key_names(node.value, source)
            if _env_receiver(node.target, receivers) is not None
            and isinstance(node.value, ast.Dict)
            else []
        )
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Subscript):
        return []
    target = node.targets[0]
    if _env_receiver(target.value, receivers) is None:
        return []
    name = _env_name(target.slice, source)
    return [name] if name else []


def _direct_environment_call_names(node: ast.Call, source: str) -> list[str]:
    if _name(node.func) != "os.putenv" or not node.args:
        return []
    name = _env_name(node.args[0], source)
    return [name] if name else []


def _monkeypatch_call_names(node: ast.Call, source: str) -> list[str]:
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "setenv":
        return []
    receiver = node.func.value
    if _name(receiver) != "monkeypatch" and not (
        isinstance(receiver, ast.Call) and _name(receiver.func) == "MonkeyPatch"
    ):
        return []
    if not node.args:
        return []
    name = _env_name(node.args[0], source)
    return [name] if name else []


def _call_bootstrap_names(
    node: ast.Call, source: str, receivers: set[str]
) -> list[str]:
    if direct := _direct_environment_call_names(node, source):
        return direct
    if monkeypatch := _monkeypatch_call_names(node, source):
        return monkeypatch
    if not isinstance(node.func, ast.Attribute) or not node.args:
        return []
    if _env_receiver(node.func.value, receivers) is None:
        return []
    if node.func.attr == "update" and isinstance(node.args[0], ast.Dict):
        return _literal_key_names(node.args[0], source)
    if node.func.attr == "setdefault":
        name = _env_name(node.args[0], source)
        return [name] if name else []
    return []


def _global_bootstrap_names(
    node: ast.AST, source: str, receivers: set[str]
) -> list[str]:
    if isinstance(node, (ast.Assign, ast.AugAssign)):
        return _assignment_bootstrap_names(node, source, receivers)
    if isinstance(node, ast.Call):
        return _call_bootstrap_names(node, source, receivers)
    return []


def _is_session_fixture(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call) or _name(decorator.func) not in {
            "pytest.fixture",
            "fixture",
        }:
            continue
        return any(
            keyword.arg == "scope"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == "session"
            for keyword in decorator.keywords
        )
    return False


def _global_bootstrap_findings(
    path: Path, tree: ast.AST, source: str, added: set[int]
) -> list[Finding]:
    module_scope = path.name in {"conftest.py", "sitecustomize.py"}
    findings: list[Finding] = []
    receivers = _environment_receivers(tree)
    lines = source.splitlines()

    def visit(node: ast.AST, global_scope: bool = module_scope) -> None:
        child_scope = global_scope
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            child_scope = _is_session_fixture(node) or node.name in {
                "pytest_configure",
                "pytest_sessionstart",
                "pytest_load_initial_conftests",
            }
        if (
            global_scope
            and hasattr(node, "lineno")
            and _touches_added_line(node, added)
        ):
            for name in _global_bootstrap_names(node, source, receivers):
                if name in GLOBAL_BOOTSTRAP_ALLOWLIST or _has_marker(
                    lines, node.lineno, {"bootstrap"}
                ):
                    continue
                findings.append(
                    Finding(
                        path,
                        node.lineno,
                        node.col_offset + 1,
                        "TQ005",
                        GLOBAL_BOOTSTRAP_ERROR.format(name=name),
                    )
                )
        for child in ast.iter_child_nodes(node):
            visit(child, child_scope)

    visit(tree)
    return findings


def _path_annotation(node: ast.AST) -> bool:
    return _name(node).rsplit(".", 1)[-1].endswith(("Path", "PurePath"))


def _path_constructor_names(tree: ast.AST) -> set[str]:
    names = {"Path", "PurePath", "PosixPath", "WindowsPath", "pathlib.Path"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "pathlib":
            names.update(item.asname or item.name for item in node.names)
        elif isinstance(node, ast.Import) and any(
            item.name == "pathlib" for item in node.names
        ):
            names.add("pathlib")
    return names


def _path_attribute_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and _path_annotation(node.annotation):
            target = _name(node.target)
            if target:
                names.add(target)
    return names


def _path_assigned_names(tree: ast.AST, constructors: set[str]) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _name(node.value.func) in constructors
        ):
            names.update(
                target for target in (_name(item) for item in node.targets) if target
            )
    return names


def _path_names(tree: ast.AST) -> set[str]:
    constructors = _path_constructor_names(tree)
    return constructors | _path_attribute_names(tree) | _path_assigned_names(tree, constructors)


def _is_path_receiver(
    node: ast.AST, path_names: set[str], receivers: set[str]
) -> bool:
    if isinstance(node, ast.Call):
        return _name(node.func) in path_names
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _is_path_receiver(node.left, path_names, receivers)
    name = _name(node)
    if not name:
        return False
    if (
        name in path_names
        or name.rsplit(".", 1)[-1] in path_names
        or name in receivers
        or name.startswith("pathlib.")
    ):
        return True
    return any(part.casefold() in ASYNC_PATH_NAME_HINTS for part in name.split("."))


def _async_blocking_call(
    node: ast.Call, path_names: set[str], receivers: set[str]
) -> str | None:
    name = _name(node.func)
    if name in {"os." + function for function in ASYNC_OS_FUNCTIONS}:
        return name
    if name.startswith("os.path.") and name.rsplit(".", 1)[-1] in {
        "exists",
        "isdir",
        "isfile",
        "getsize",
    }:
        return name
    if name == "open":
        return name
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in ASYNC_PATH_METHODS
        and _is_path_receiver(node.func.value, path_names, receivers)
    ):
        return f"Path.{node.func.attr}"
    if name.startswith("shutil.") and name.rsplit(".", 1)[-1] in ASYNC_SHUTIL_FUNCTIONS:
        return name
    return None


def _async_blocking_findings(
    path: Path, tree: ast.AST, lines: list[str], added: set[int]
) -> list[Finding]:
    path_names = _path_names(tree)
    findings: list[Finding] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function: str | None = None
            self.async_depth = 0
            self.receivers: list[set[str]] = []

        @property
        def current_receivers(self) -> set[str]:
            return self.receivers[-1] if self.receivers else set()

        def _seed_receivers(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
            names = {
                argument.arg
                for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                if argument.annotation and _path_annotation(argument.annotation)
            }
            if node.args.vararg and node.args.vararg.annotation and _path_annotation(node.args.vararg.annotation):
                names.add(node.args.vararg.arg)
            if node.args.kwarg and node.args.kwarg.annotation and _path_annotation(node.args.kwarg.annotation):
                names.add(node.args.kwarg.arg)
            return names

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            previous = self.function
            self.function = node.name
            self.async_depth += 1
            self.receivers.append(self._seed_receivers(node))
            for statement in node.body:
                self.visit(statement)
            self.receivers.pop()
            self.async_depth -= 1
            self.function = previous

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if self.async_depth == 0:
                self.generic_visit(node)
            # nested synchronous functions are deliberately excluded

        def visit_Lambda(self, node: ast.Lambda) -> None:
            if self.async_depth == 0:
                self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if _path_annotation(node.annotation):
                target = _name(node.target)
                if target:
                    self.current_receivers.add(target)
            self.generic_visit(node)

        def visit_Assign(self, node: ast.Assign) -> None:
            if isinstance(node.value, ast.Call) and _name(node.value.func) in path_names:
                for target in node.targets:
                    target_name = _name(target)
                    if target_name:
                        self.current_receivers.add(target_name)
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            if self.async_depth and node.lineno in added:
                call = _async_blocking_call(node, path_names, self.current_receivers)
                if call and not _has_marker(lines, node.lineno, {"async-blocking"}):
                    findings.append(
                        Finding(
                            path,
                            node.lineno,
                            node.col_offset + 1,
                            ASYNC_BLOCKING_CODE,
                            ASYNC_BLOCKING_ERROR.format(
                                call=call, function=self.function
                            ),
                        )
                    )
            self.generic_visit(node)

    Visitor().visit(tree)
    return findings


def lint_source(
    path: Path, source: str, added: set[int], base_source: str | None = None
) -> list[Finding]:
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [
            Finding(
                path,
                exc.lineno or 1,
                exc.offset or 1,
                "TQ000",
                "cannot parse changed test",
            )
        ]

    try:
        compile(source, str(path), "exec")
    except SyntaxError:
        polling_spin_enabled = False
    else:
        polling_spin_enabled = True

    lines = source.splitlines()
    literal_names = _literal_names(tree)
    serialized_names = _serialized_names(tree)
    new_private_patches = _new_private_patch_nodes(tree, base_source)
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    nodes = [node for node in ast.walk(tree) if hasattr(node, "lineno")]
    added_nodes = [node for node in nodes if _touches_added_line(node, added)]
    deadline_nodes = _deadline_nodes(nodes, added_nodes, added, parents)
    families = _rule_families(path)
    findings = (
        _scan_added_nodes(
            path,
            added_nodes,
            lines,
            literal_names,
            serialized_names,
            new_private_patches,
            _subprocess_wait_names(tree),
        )
        if "test" in families
        else []
    )
    if "async" in families:
        findings.extend(_async_blocking_findings(path, tree, lines, added))
    if "test" in families:
        findings.extend(_scan_deadline_nodes(path, deadline_nodes, lines, parents))
        if polling_spin_enabled:
            findings.extend(
                _polling_spin_findings(path, tree, set(deadline_nodes))
            )
        findings.extend(_global_bootstrap_findings(path, tree, source, added))
    return sorted(set(findings), key=lambda item: (item.line, item.column, item.code))


def lint_diff(diff: str, root: Path | None = None) -> list[Finding]:
    root = Path.cwd() if root is None else root
    findings: list[Finding] = []
    for path, added in _added_lines(diff).items():
        if not added or not _rule_families(path):
            continue
        source_path = root / path
        if source_path.is_file():
            findings.extend(
                lint_source(
                    path,
                    source := source_path.read_text(encoding="utf-8"),
                    added,
                    _base_source(diff, path, source),
                )
            )
    return sorted(
        findings, key=lambda item: (str(item.path), item.line, item.column, item.code)
    )


def _function_at_line(tree: ast.AST, line: int) -> str:
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.lineno <= line <= (node.end_lineno or node.lineno)
    ]
    if not matches:
        return "<module>"
    return min(
        matches, key=lambda node: (node.end_lineno or node.lineno) - node.lineno
    ).name


def finding_ratchet_key(root: Path, finding: Finding) -> str:
    tree = ast.parse((root / finding.path).read_text(encoding="utf-8"))
    return f"{finding.path}::{_function_at_line(tree, finding.line)}"


def _scan_deadline_findings(
    root: Path,
) -> tuple[list[Finding], list[Finding], dict[Path, ast.AST]]:
    findings: list[Finding] = []
    polling_spins: list[Finding] = []
    trees: dict[Path, ast.AST] = {}
    for source_path in sorted((root / "tests").rglob("*.py")):
        path = source_path.relative_to(root)
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        trees[path] = tree
        lines = source.splitlines()
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        for node in ast.walk(tree):
            findings.extend(_deadline_findings(path, node, lines, parents))
        polling_spins.extend(_polling_spin_findings(path, tree))
    findings.extend(polling_spins)
    return findings, polling_spins, trees


def _read_allowlist(root: Path, path: Path) -> set[str]:
    allowlist_path = root / path
    if not allowlist_path.is_file():
        return set()
    return {
        line.strip()
        for line in allowlist_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _read_ratchet(root: Path) -> set[str]:
    return _read_allowlist(root, RATCHET_PATH)


def _polling_spin_slots(
    findings: list[Finding], trees: dict[Path, ast.AST]
) -> dict[str, Finding]:
    slots: dict[str, Finding] = {}
    counts: Counter[str] = Counter()
    for finding in sorted(findings, key=lambda item: (str(item.path), item.line)):
        tree = trees[finding.path]
        function_key = f"{finding.path}::{_function_at_line(tree, finding.line)}"
        loop = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.While) and node.lineno == finding.line
        )
        fingerprint = hashlib.sha256(
            ast.dump(loop, include_attributes=False).encode()
        ).hexdigest()[:16]
        identity = f"{function_key}::{fingerprint}"
        counts[identity] += 1
        slots[f"{identity}::{counts[identity]}"] = finding
    return slots


def lint_all(root: Path | None = None, *, use_ratchet: bool = True) -> list[Finding]:
    root = Path.cwd() if root is None else root
    findings, polling_spins, trees = _scan_deadline_findings(root)
    for source_path in sorted((root / "src" / "zeta").rglob("*.py")):
        path = source_path.relative_to(root)
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        trees[path] = tree
        findings.extend(
            _async_blocking_findings(
                path,
                tree,
                source.splitlines(),
                set(range(1, len(source.splitlines()) + 1)),
            )
        )
    if not use_ratchet:
        return findings
    ratchet = _read_ratchet(root)
    visible = {
        finding
        for finding in findings
        if f"{finding.path}::{_function_at_line(trees[finding.path], finding.line)}"
        not in ratchet
    }
    current_slots = _polling_spin_slots(polling_spins, trees)
    allowed_slots = _read_allowlist(root, POLLING_SPIN_RATCHET_PATH)
    visible.update(
        finding for slot, finding in current_slots.items() if slot not in allowed_slots
    )
    for stale_slot in sorted(allowed_slots - current_slots.keys()):
        path_text = stale_slot.split("::", 1)[0]
        visible.add(
            Finding(
                Path(path_text),
                1,
                1,
                AWAIT_DEADLINE_CODE,
                f"stale polling-spin allowlist entry {stale_slot}; delete it",
            )
        )
    return sorted(visible, key=lambda item: (str(item.path), item.line, item.column))


def lint_polling_spins(root: Path | None = None) -> list[Finding]:
    root = Path.cwd() if root is None else root
    _, polling_spins, trees = _scan_deadline_findings(root)
    current_slots = _polling_spin_slots(polling_spins, trees)
    allowed_slots = _read_allowlist(root, POLLING_SPIN_RATCHET_PATH)
    findings = [
        finding for slot, finding in current_slots.items() if slot not in allowed_slots
    ]
    for stale_slot in sorted(allowed_slots - current_slots.keys()):
        findings.append(
            Finding(
                Path(stale_slot.split("::", 1)[0]),
                1,
                1,
                AWAIT_DEADLINE_CODE,
                f"stale polling-spin allowlist entry {stale_slot}; delete it",
            )
        )
    return sorted(findings, key=lambda item: (str(item.path), item.line, item.column))


def write_ratchet(root: Path | None = None) -> tuple[int, int]:
    root = Path.cwd() if root is None else root
    findings, _, _ = _scan_deadline_findings(root)
    keys = sorted({finding_ratchet_key(root, finding) for finding in findings})
    (root / RATCHET_PATH).write_text("".join(f"{key}\n" for key in keys))
    return len(findings), len(keys)


def select_base(event_name: str, base_ref: str = "") -> str:
    if event_name in {"pull_request", "workflow_dispatch"}:
        if event_name == "pull_request" and not base_ref:
            raise ValueError("pull_request requires a base ref")
        subprocess.run(
            ["git", "fetch", "--no-tags", "origin", base_ref or "main"], check=True
        )
        return subprocess.check_output(
            ["git", "merge-base", "HEAD", "FETCH_HEAD"], text=True
        ).strip()
    if event_name == "push":
        return subprocess.check_output(["git", "rev-parse", "HEAD^"], text=True).strip()
    raise ValueError(f"unsupported github event: {event_name}")


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["--base"] and len(arguments) in {2, 3}:
        print(select_base(arguments[1], arguments[2] if len(arguments) == 3 else ""))
        return 0
    if arguments == ["--write-ratchet"]:
        raw_count, key_count = write_ratchet()
        print(f"wrote {key_count} keys from {raw_count} findings to {RATCHET_PATH}")
        return 0
    if arguments == ["--all"]:
        findings = lint_all()
    elif arguments == ["--polling-spins"]:
        findings = lint_polling_spins()
    elif len(arguments) == 1:
        diff = (
            sys.stdin.read()
            if arguments[0] == "-"
            else Path(arguments[0]).read_text(encoding="utf-8")
        )
        findings = lint_diff(diff)
    else:
        print(
            "usage: lint_test_quality.py <unified-diff-path|-> | --all | "
            "--polling-spins | --write-ratchet | "
            "--base <pull_request|push|workflow_dispatch> "
            "[base-ref]",
            file=sys.stderr,
        )
        return 2
    for finding in findings:
        print(finding.render())
    return bool(findings)


if __name__ == "__main__":
    raise SystemExit(main())
