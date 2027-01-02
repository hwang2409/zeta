"""Select the platform-sensitive tests for the labeled-PR macOS run (ZETA-470).

With ``--platform-subset`` this plugin keeps the tests marked ``platform`` plus every
test under a ``--platform-include`` path, and deselects the rest before
``pytest_shard`` divides the shards. Without the option it does nothing.

A test is platform when it carries ``@pytest.mark.platform`` or when the source of its
function, of the repo test helpers it reaches, or of its fixtures uses one of
``CATEGORIES``. The classifier reads test code only. Product code counts through a
curated list of product modules whose job is a category (``_MODULES``: the bash tool,
stdio MCP, serve sockets, lock modules, ...); a test that reaches platform behavior
through other product code (store locks, ``PRODUCT_NEUTRAL``) needs the explicit marker.
A test that reads ``sys.platform`` is platform. Plain file reads and writes are not
platform, and importing ``zeta`` alone is not.
"""

from __future__ import annotations

import ast
import gc
import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest

PROCESSES, PTY, SIGNALS, FILE_LOCKS, SOCKETS, FILESYSTEM, EVENT_LOOP, OS_CHECK = CATEGORIES = (
    "processes",
    "pty",
    "signals",
    "file-locks",
    "sockets",
    "filesystem",
    "event-loop",
    "os-check",
)

# Any use of these modules (or a name imported from them) is platform.
_MODULES = {
    "subprocess": PROCESSES,
    "multiprocessing": PROCESSES,
    "resource": PROCESSES,
    "asyncio.subprocess": PROCESSES,
    "pty": PTY,
    "tty": PTY,
    "termios": PTY,
    "signal": SIGNALS,
    "fcntl": FILE_LOCKS,
    "socket": SOCKETS,
    "socketserver": SOCKETS,
    "http.server": SOCKETS,
    "select": EVENT_LOOP,
    "selectors": EVENT_LOOP,
    # Product modules whose job is one of the categories: a test that uses them starts
    # real processes, ptys, sockets, or lock files even if its own code never does.
    "zeta.core.process": PROCESSES,
    "zeta.cli.process_name": PROCESSES,
    "zeta.tools.bash": PROCESSES,
    "zeta.tools.search": PROCESSES,
    "zeta.tools.zeta_background": PROCESSES,
    "zeta.tools._shared.process": PROCESSES,
    "zeta.tools._shared.background_spawn": PROCESSES,
    "zeta.tools._shared.tool_process_record": PROCESSES,
    "zeta.mcp.stdio": PROCESSES,
    "zeta.acp.quota": PROCESSES,
    "zeta.remote.transport": PROCESSES,
    "zeta.remote.update": PROCESSES,
    "zeta.upgrade._provenance": PROCESSES,
    "zeta.upgrade.lifecycle": PROCESSES,
    "zeta.upgrade._install": PROCESSES,
    "zeta.upgrade._launch": FILE_LOCKS,
    "zeta.upgrade.coordinator": FILE_LOCKS,
    "zeta.upgrade.pane": PROCESSES,
    "zeta.remote_sync.ssh": PROCESSES,
    "scripts.bench.telemetry_capture_gate": PROCESSES,
    "zeta.telemetry.receiver.app": SIGNALS,
    "zeta.telemetry.receiver.autostart": PROCESSES,
    "zeta.telemetry.health": PROCESSES,
    "zeta.telemetry.receiver.process": PROCESSES,
    "zeta.telemetry.receiver.write_guard": PROCESSES,
    "zeta.telemetry.receiver.reclaim": FILE_LOCKS,
    "zeta.telemetry.spool": FILESYSTEM,
    "zeta.telemetry.attempt_output": SOCKETS,
    "zeta.telemetry.capture_client": SOCKETS,
    "zeta.telemetry.receiver.capacity": FILESYSTEM,
    "zeta.telemetry.receiver.capture": SOCKETS,
    "zeta.telemetry.receiver._capture_child": SOCKETS,
    "zeta.telemetry.receiver._capture_ipc": SOCKETS,
    "zeta.telemetry.receiver._capture_worker": PROCESSES,
    "zeta.telemetry.receiver.control_stream": SOCKETS,
    "zeta.voice.process": PROCESSES,
    "zeta.voice._capture_supervisor": PROCESSES,
    "zeta.subscription_proxy.codex_child": PTY,
    "zeta.server.server": SOCKETS,
    "zeta.server.transport": SOCKETS,
    "zeta.remote.bridge": SOCKETS,
    "zeta.remote.host": SOCKETS,
    "zeta.locking": FILE_LOCKS,
    "zeta.web_devices": FILE_LOCKS,
    "zeta.core.session_tree_budget": FILE_LOCKS,
    "zeta.core.session_publication": FILE_LOCKS,
    "zeta.core.store.session_scrub": FILE_LOCKS,
    "zeta.core.session_operation.transaction": FILE_LOCKS,
    "zeta.core.child_spawn_operation": FILE_LOCKS,

    "zeta.project_locking": FILE_LOCKS,
    # one nonblocking flock per durable role claim; contention decides the claim winner
    "zeta.durable_roles": FILE_LOCKS,
    "zeta.core.hooks": PROCESSES,
    "zeta.core.checkpoints.workspace": PROCESSES,
    "zeta.worktrees": PROCESSES,
    "zeta.media.image_normalization": PROCESSES,
    "zeta.tui._attachments": PROCESSES,
    "zeta.voice.audio": PROCESSES,
    "zeta.subscription_proxy.codex_command": SIGNALS,
    "zeta.subscription_proxy.runtime": SIGNALS,
    "zeta.resident.health": FILESYSTEM,
    "zeta.resident.runtime": SIGNALS,
    "zeta.core.session_execution.lifetime": FILE_LOCKS,
    "zeta.fleet.machine": SOCKETS,
    # one unix datagram socket per host process; wakes cross processes through it
    "zeta.host_wake": SOCKETS,
    "zeta.fleet.presence": FILE_LOCKS,
    "zeta.fleet.machine_identity": FILE_LOCKS,
    "zeta.fleet_board.watch_ci": PROCESSES,
    "zeta.core.store._history_rebuild": FILE_LOCKS,
    "zeta.cli.fleet": SIGNALS,
    "zeta.core.login_flow": SOCKETS,
    "zeta.remote.descriptor": SOCKETS,
    "zeta.server.diagnostics": SOCKETS,
    "zeta.tools._atomic_replace": FILESYSTEM,
    "zeta.tools._shared.sandbox": FILESYSTEM,
    "zeta.tools._shared.write_scope": FILESYSTEM,
    "zeta.tools.websearch": SOCKETS,
    "zeta.tui.stderr_capture": EVENT_LOOP,
}
# Product modules that use a platform primitive but whose tests need no macOS run, each
# with why. tests/test_platform_marks.py fails for a product module that uses one and is
# in neither this list nor _MODULES.
PRODUCT_NEUTRAL = {
    # A private lock file under every store, session, or record write: the same flock as
    # zeta.locking. Listing them would select most of the suite; contention tests use
    # zeta.locking or carry @pytest.mark.platform.
    **dict.fromkeys(
        (
            "zeta.accounts.pool", "zeta.accounts.store", "zeta.attention_forks", "zeta.attention_records",
            "zeta.attention_replies", "zeta.core.session", "zeta.core.session_execution",
            "zeta.core.session_execution.retention_access", "zeta.core.session_files",
            "zeta.core.session_links", "zeta.core.store._execution_owner", "zeta.core.store._observer",
            "zeta.diagnostics.tui_stalls", "zeta.mcp.management",
            "zeta.mcp.oauth_store", "zeta.mcp.stderr_log", "zeta.oauth", "zeta.relay.credential",
            "zeta.session_liveness", "zeta.session_retention._helpers",
            "zeta.session_retention.handshake", "zeta.session_retention.index_prune",
            "zeta.storage_format", "zeta.subscription_proxy.status",
            "zeta.tools._shared.background_output_archive", "zeta.tools._spill",
            "zeta.transcript_search.index",
        ),
        "store lock file",
    ),
    "zeta.accounts.pool_alert": "os.kill(pid, 0) liveness probe of the serve discovery pid; its tests carry the mark",
    "zeta.core.project_context": "git discovery; same behavior on both OSes, tests that run git directly are selected",
    "zeta.providers.anthropic": "darwin-gated keychain read; its tests set sys.platform",
    "zeta.remote_sync": "one git query and a lock file; the ssh transport is zeta.remote_sync.ssh",
    "zeta.tools._shared.background_task_owner": "reads signal numbers from exit codes only",
    "zeta.tools.fetch": "getaddrinfo for the address check; its tests stub resolution",
    "zeta.tui.app": "the `!` shell escape only; every TUI test imports the app",
}
_OS = {
    PROCESSES: "fork system popen setsid setpgid setpgrp getpgid waitpid wait wait4"
    " posix_spawn posix_spawnp execv execve execvp spawnv spawnvp",
    PTY: "openpty forkpty",
    SIGNALS: "kill killpg",
    FILE_LOCKS: "lockf",
    FILESYSTEM: "link symlink chmod fchmod lchmod chown fchown lchown fsync fdatasync"
    " utime mkfifo mknod umask",
    EVENT_LOOP: "pipe pipe2 dup2 set_blocking",
}
_QUALNAMES = {f"os.{name}": category for category, names in _OS.items() for name in names.split()} | {
    "asyncio.create_subprocess_exec": PROCESSES,
    "asyncio.create_subprocess_shell": PROCESSES,
    "asyncio.open_connection": SOCKETS,
    "asyncio.start_server": SOCKETS,
    "asyncio.open_unix_connection": SOCKETS,
    "asyncio.start_unix_server": SOCKETS,
    "prompt_toolkit.input.create_pipe_input": EVENT_LOOP,
    # A test that branches on the OS behaves differently on macOS by construction.
    "sys.platform": OS_CHECK,
    # Repo helpers whose callers reach the platform only through product code.
    "tests.support.sockets.short_socket_path": SOCKETS,
    # Package re-exports of the product modules in _MODULES.
    "zeta.mcp.StdioMCPClient": PROCESSES,
    "zeta.server.ZetaServer": SOCKETS,
    "zeta.server.run_server": SOCKETS,
    "zeta.server.ServerAlreadyListeningError": SOCKETS,
    "zeta.telemetry.receiver.run_receiver": PROCESSES,
}
# Method names that mean the platform on whatever object they are called.
_METHODS = {
    "subprocess_exec": PROCESSES,
    "subprocess_shell": PROCESSES,
    "add_signal_handler": SIGNALS,
    "remove_signal_handler": SIGNALS,
    "create_connection": SOCKETS,
    "create_unix_connection": SOCKETS,
    "create_server": SOCKETS,
    "create_unix_server": SOCKETS,
    "create_datagram_endpoint": SOCKETS,
    "sock_connect": SOCKETS,
    "sock_accept": SOCKETS,
    "sock_recv": SOCKETS,
    "sock_sendall": SOCKETS,
    "symlink_to": FILESYSTEM,
    "hardlink_to": FILESYSTEM,
    "chmod": FILESYSTEM,
    "lchmod": FILESYSTEM,
    "is_fifo": FILESYSTEM,
    "add_reader": EVENT_LOOP,
    "add_writer": EVENT_LOOP,
    "remove_reader": EVENT_LOOP,
    "connect_read_pipe": EVENT_LOOP,
    "connect_write_pipe": EVENT_LOOP,
}
# Modules with both platform and plain functions: getattr() with a computed name on them
# hides which one runs. Computed imports hide it for these and the platform modules.
_MIXED = {"os", "asyncio"}
# A computed ``zeta.<name>`` import stays readable: it names product code, not the OS.
_OPAQUE_ROOTS = _MIXED | {name.split(".")[0] for name in _MODULES if not name.startswith("zeta.")}
_SETUP_METHODS = (
    "setup_method", "setup_class", "teardown_method", "teardown_class",
    "setUp", "setUpClass", "asyncSetUp", "tearDown", "tearDownClass", "asyncTearDown",
)
_MODULE_SETUP = (
    "setup_module", "teardown_module", "setup_function", "teardown_function",
    "setUpModule", "tearDownModule",
)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def category_of(qualname: str) -> str | None:
    """Platform category of a dotted name such as ``os.kill`` or ``subprocess.run``."""
    if qualname in _QUALNAMES:
        return _QUALNAMES[qualname]
    parts = qualname.split(".")
    for end in range(len(parts), 0, -1):
        category = _MODULES.get(".".join(parts[:end]))
        if category is not None:
            return category
    return None


@dataclass
class _Module:
    path: Path
    dotted: str
    tree: ast.Module
    bindings: dict[str, str]  # imported name -> dotted name it refers to
    defs: dict[str, list[ast.stmt]] = field(default_factory=dict)
    starts: dict[int, tuple[ast.AST, ast.ClassDef | None]] = field(default_factory=dict)


@dataclass(frozen=True)
class Unreadable:
    path: Path
    line: int
    form: str


class PlatformClassifier:
    """Classify test functions under ``root`` by the platform behavior their source reaches."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._modules: dict[Path, _Module | None] = {}
        self._resolved: dict[str, Path] = {}
        self._by_name: dict[str, _Module | None] = {}  # as given, before resolve()
        self._files: dict[str, Path | None] = {}
        self._done: dict[tuple[Path, int], str | None] = {}
        self._active: set[tuple[Path, int]] = set()
        self._cuts = 0

    def reason_at(self, path: Path | str, line: int) -> str | None:
        """Why the function starting at ``line`` of ``path`` is platform, or ``None``."""
        module = self._module(path)
        if module is None or line not in module.starts:
            return None
        node, owner = module.starts[line]
        return self._reason(module, node, owner)

    def function_reason(self, function: object) -> str | None:
        code = getattr(inspect.unwrap(function), "__code__", None)
        if code is None:
            return None
        return self.reason_at(code.co_filename, code.co_firstlineno)

    def is_autouse(self, function: object) -> bool:
        code = getattr(inspect.unwrap(function), "__code__", None)
        module = self._module(code.co_filename) if code else None
        if module is None or code.co_firstlineno not in module.starts:
            return False
        node = module.starts[code.co_firstlineno][0]
        return any(
            keyword.arg == "autouse" and isinstance(keyword.value, ast.Constant) and keyword.value.value
            for decorator in node.decorator_list
            if isinstance(decorator, ast.Call)
            for keyword in decorator.keywords
        )

    def module_reason(self, path: Path) -> str | None:
        """Why anything in ``path`` is platform: the blind-spot check's file rule."""
        module = self._module(path)
        return None if module is None else self._reason(module, module.tree, None)

    def selected_by_source(self, path: Path) -> bool:
        """Whether a test in ``path`` is platform by an explicit mark or by its own source and
        helpers, without collecting it. Fixtures need collection: the blind-spot check
        collects only the files where this is False."""
        module = self._module(path)
        if module is None:
            return False
        if any(_is_pytestmark(statement) for statement in module.tree.body):
            return True
        tests: list[tuple[ast.stmt, ast.ClassDef | None]] = []
        for statement in module.tree.body:
            if isinstance(statement, _FUNCTIONS) and statement.name.startswith("test"):
                tests.append((statement, None))
            elif isinstance(statement, ast.ClassDef) and statement.name.startswith("Test"):
                tests += [
                    (method, statement) for method in statement.body
                    if isinstance(method, _FUNCTIONS) and method.name.startswith("test")
                ]
        return any(
            has_explicit_mark(node) or (owner is not None and has_explicit_mark(owner))
            or self._reason(module, node, owner)
            for node, owner in tests
        )

    def unreadable(self, path: Path) -> list[Unreadable]:
        """Calls whose target the classifier cannot name (computed getattr or import), outside
        a statement that carries an explicit ``platform`` mark."""
        module = self._module(path)
        if module is None or any(_is_pytestmark(statement) for statement in module.tree.body):
            return []
        found = []
        for statement in module.tree.body:
            if has_explicit_mark(statement):
                continue
            nodes = list(ast.walk(statement))
            constants, forwarded = _loop_constants(nodes), _forwarded_calls(nodes)
            for node in nodes:
                if id(node) in forwarded:
                    continue
                form = self._opaque_call(module, node, constants)
                if form is not None:
                    found.append(Unreadable(path, node.lineno, form))
        return found

    # -- module index ------------------------------------------------------------------

    def _dotted(self, path: Path) -> str:
        parts = path.relative_to(self._root).with_suffix("").parts
        if parts[0] == "src":
            parts = parts[1:]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)

    def _readable(self, path: Path) -> bool:
        # Test code only: product modules are the explicit-marker case.
        if not path.is_relative_to(self._root) or path.suffix != ".py":
            return False
        relative = path.relative_to(self._root)
        return (
            relative.parts[0] == "tests"
            or "tests" in relative.parts[:-1]
            or path.name.startswith("test_")
            or path.name == "conftest.py"
        )

    def resolve(self, path: Path | str) -> Path:
        # Path.resolve() costs a syscall per part; collection asks ~750k times for ~500 files.
        key = str(path)
        if key not in self._resolved:
            self._resolved[key] = Path(key).resolve()
        return self._resolved[key]

    def _module(self, path: Path | str) -> _Module | None:
        key = str(path)
        if key not in self._by_name:
            resolved = self.resolve(key)
            if resolved not in self._modules:
                self._modules[resolved] = self._parse(resolved) if self._readable(resolved) else None
            self._by_name[key] = self._modules[resolved]
        return self._by_name[key]

    def _parse(self, path: Path) -> _Module | None:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        except (OSError, SyntaxError, UnicodeDecodeError):
            return None
        dotted = self._dotted(path)
        functions, imports = _index(tree)
        module = _Module(path, dotted, tree, _bindings(imports, dotted, path.name == "__init__.py"))
        for statement in tree.body:
            for name in _bound_names(statement):
                module.defs.setdefault(name, []).append(statement)
        for node, owner in functions:
            module.starts[node.lineno] = (node, owner)
            for decorator in node.decorator_list:
                module.starts.setdefault(decorator.lineno, (node, owner))
        return module

    def _file(self, dotted: str) -> Path | None:
        if dotted not in self._files:
            parts = dotted.split(".")
            self._files[dotted] = next(
                (
                    candidate
                    for base in (self._root, self._root / "src")
                    for candidate in (base.joinpath(*parts).with_suffix(".py"), base.joinpath(*parts, "__init__.py"))
                    if candidate.is_file()
                ),
                None,
            )
        return self._files[dotted]

    def _symbol(self, qualname: str) -> tuple[_Module, str] | None:
        """Repo test module and top-level name that a dotted name refers to."""
        parts = qualname.split(".")
        for end in range(len(parts) - 1, 0, -1):
            path = self._file(".".join(parts[:end]))
            if path is not None:
                module = self._module(path)
                return (module, parts[end]) if module is not None else None
        return None

    # -- reachability --------------------------------------------------------------------

    def _reason(self, module: _Module, node: ast.AST, owner: ast.ClassDef | None) -> str | None:
        key = (module.path, id(node))
        if key in self._done:
            return self._done[key]
        if key in self._active:
            self._cuts += 1
            return None
        self._active.add(key)
        cuts = self._cuts
        try:
            reason = self._scan(module, node, owner)
        finally:
            self._active.discard(key)
        # A "no" that relied on a cycle cut may change once the cut function finishes.
        if reason is not None or cuts == self._cuts:
            self._done[key] = reason
        return reason

    def _scan(self, module: _Module, node: ast.AST, owner: ast.ClassDef | None) -> str | None:
        nodes = list(ast.walk(node))
        constants = _loop_constants(nodes)
        if isinstance(node, _FUNCTIONS) and node.name.startswith("test"):
            for name in _MODULE_SETUP:
                for statement in module.defs.get(name, ()):
                    if reason := self._reason(module, statement, None):
                        return f"{name} -> {reason}"
        if isinstance(node, _FUNCTIONS) and owner is not None:
            for found, method, cls in self._methods(module, owner, _SETUP_METHODS):
                if method is not node and (reason := self._reason(found, method, cls)):
                    return reason
        for child in nodes:
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    name = alias.name if isinstance(child, ast.Import) else f"{child.module}.{alias.name}"
                    if category := category_of(name):
                        return f"{category}: import {name}"
            elif isinstance(child, ast.Attribute) and child.attr in _METHODS:
                return f"{_METHODS[child.attr]}: .{child.attr}()"
            elif (
                owner is not None
                and isinstance(child, ast.Attribute)
                and isinstance(child.value, ast.Name)
                and child.value.id in ("self", "cls")
            ):
                for found, method, cls in self._methods(module, owner, (child.attr,)):
                    if reason := self._reason(found, method, cls):
                        return reason
            if _is_call(child, "getattr") and len(child.args) >= 2 and isinstance(child.args[1], ast.Name):
                base = self._qualname(module, child.args[0])
                for name in constants.get(child.args[1].id, ()) if base else ():
                    if category := category_of(f"{base}.{name}"):
                        return f"{category}: {base}.{name}"
            qualname = self._qualname(module, child)
            if qualname is None:
                if isinstance(child, ast.Name) and child.id in module.defs:
                    for statement in module.defs[child.id]:
                        if statement is not node and (reason := self._reason(module, statement, None)):
                            return f"{child.id} -> {reason}"
                continue
            if category := category_of(qualname):
                return f"{category}: {qualname}"
            target = self._symbol(qualname)
            if target is not None:
                found, name = target
                for statement in found.defs.get(name, ()):
                    if reason := self._reason(found, statement, None):
                        return f"{found.dotted}.{name} -> {reason}"
        return None

    def _methods(
        self, module: _Module, owner: ast.ClassDef, names: tuple[str, ...], depth: int = 0
    ) -> Iterator[tuple[_Module, ast.stmt, ast.ClassDef]]:
        """Methods called ``names`` on ``owner`` and on its repo base classes, each with the
        module and class that define it."""
        for node in owner.body:
            if isinstance(node, _FUNCTIONS) and node.name in names:
                yield module, node, owner
        for base in owner.bases if depth < 8 else ():
            if isinstance(base, ast.Name) and base.id in module.defs:
                found, name = module, base.id
            elif (qualname := self._qualname(module, base)) and (target := self._symbol(qualname)):
                found, name = target
            else:
                continue
            for statement in found.defs.get(name, ()):
                if isinstance(statement, ast.ClassDef) and statement is not owner:
                    yield from self._methods(found, statement, names, depth + 1)

    def _qualname(self, module: _Module, node: ast.AST) -> str | None:
        """Dotted name of an imported name, attribute chain, or ``getattr(x, "name")``."""
        if isinstance(node, ast.Name):
            return module.bindings.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self._qualname(module, node.value)
            return None if base is None else f"{base}.{node.attr}"
        if _is_call(node, "getattr") and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            base = self._qualname(module, node.args[0])
            return None if base is None else f"{base}.{node.args[1].value}"
        if (
            isinstance(node, ast.Call)
            and self._import_call(module, node)
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            return str(node.args[0].value)
        return None

    def _import_call(self, module: _Module, node: ast.Call) -> bool:
        name = self._qualname(module, node.func) or getattr(node.func, "id", None)
        return name in ("__import__", "importlib.import_module", "importlib.__import__")

    def _opaque_call(
        self, module: _Module, node: ast.AST, constants: dict[str, tuple[str, ...]]
    ) -> str | None:
        if not isinstance(node, ast.Call):
            return None
        if _is_call(node, "getattr") and len(node.args) >= 2 and not isinstance(node.args[1], ast.Constant):
            name = node.args[1]
            if isinstance(name, ast.Name) and name.id in constants:
                return None
            base = self._qualname(module, node.args[0])
            if base is not None and base in _MIXED:
                return f"getattr({base}, {ast.unparse(node.args[1])})"
            return None
        if node.args and not isinstance(node.args[0], ast.Constant) and self._import_call(module, node):
            # f"zeta.{name}" still names its package; only a computed package is opaque.
            argument = node.args[0]
            head = argument.values[0] if isinstance(argument, ast.JoinedStr) and argument.values else None
            if isinstance(head, ast.Constant) and "." in head.value and head.value.split(".")[0] not in _OPAQUE_ROOTS:
                return None
            return f"{ast.unparse(node.func)}({ast.unparse(argument)})"
        return None

def _is_call(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name


def _loop_constants(nodes: list[ast.AST]) -> dict[str, tuple[str, ...]]:
    """Names bound by ``for name in ("a", "b")`` loops, with the strings they take."""
    constants: dict[str, tuple[str, ...]] = {}
    for loop in nodes:
        if (
            isinstance(loop, (ast.For, ast.AsyncFor, ast.comprehension))
            and isinstance(loop.target, ast.Name)
            and isinstance(loop.iter, (ast.Tuple, ast.List, ast.Set))
            and all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in loop.iter.elts)
        ):
            constants[loop.target.id] = (
                *constants.get(loop.target.id, ()), *(item.value for item in loop.iter.elts)
            )
    return constants


def _forwarded_calls(nodes: list[ast.AST]) -> set[int]:
    """``getattr(x, name)`` calls inside a ``__getattr__(self, name)`` proxy. They forward
    the product's own lookups: product-level platform use, not the test's."""
    return {
        id(call)
        for function in nodes
        if isinstance(function, _FUNCTIONS) and function.name == "__getattr__" and function.args.args
        for call in ast.walk(function)
        if _is_call(call, "getattr")
        and len(call.args) >= 2
        and isinstance(call.args[1], ast.Name)
        and call.args[1].id == function.args.args[-1].arg
    }


def _bound_names(statement: ast.stmt) -> Iterator[str]:
    if isinstance(statement, (*_FUNCTIONS, ast.ClassDef)):
        yield statement.name
    elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Name):
                    yield node.id


def _index(
    tree: ast.Module,
) -> tuple[list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]], list[ast.stmt]]:
    """Every function with the class it is a method of, and every import, in one
    pre-order pass. Recursive generators here cost a third of collection time."""
    functions, imports = [], []
    stack: list[tuple[ast.AST, ast.ClassDef | None]] = [(tree, None)]
    while stack:
        node, owner = stack.pop()
        if isinstance(node, _FUNCTIONS):
            functions.append((node, owner))
            owner = None
        elif isinstance(node, ast.ClassDef):
            owner = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        children = list(ast.iter_child_nodes(node))
        stack.extend((child, owner) for child in reversed(children))
    return functions, imports


def _bindings(imports: list[ast.stmt], dotted: str, package: bool) -> dict[str, str]:
    # Imports at any depth: one inside a function resolves file-wide, a small superset.
    bindings = {}
    for node in imports:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                bindings[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = dotted.split(".")[: len(dotted.split(".")) - node.level + package]
                base = ".".join([*anchor, *([base] if base else [])])
            for alias in node.names:
                bindings[alias.asname or alias.name] = f"{base}.{alias.name}"
    return bindings


@contextmanager
def gc_paused() -> Iterator[None]:
    """Pause the cyclic GC while classifying. Parsing every test file builds millions of
    AST nodes, and each full collection rescans them: more than half the classifier's time.
    AST nodes hold no cycles, so dropping the classifier frees them by refcount."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _is_pytestmark(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Assign) and has_explicit_mark(statement)


def has_explicit_mark(decorated: ast.stmt) -> bool:
    """Whether a def/class carries ``@pytest.mark.platform`` (or a module ``pytestmark`` does)."""
    if isinstance(decorated, ast.Assign):
        expressions = [decorated.value] if any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in decorated.targets
        ) else []
    else:
        expressions = getattr(decorated, "decorator_list", [])
    return any(
        isinstance(node, ast.Attribute) and node.attr == "platform"
        and isinstance(node.value, ast.Attribute) and node.value.attr == "mark"
        for expression in expressions
        for node in ast.walk(expression)
    )


# -- pytest plugin ----------------------------------------------------------------------


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--platform-subset",
        action="store_true",
        help="keep only tests marked `platform` (explicitly or by tests/support/platform_marks.py)",
    )
    parser.addoption(
        "--platform-include",
        action="append",
        default=[],
        metavar="PATH",
        help="with --platform-subset, also keep every test under PATH (repeatable)",
    )


def item_reason(classifier: PlatformClassifier, item: pytest.Item) -> str | None:
    """Why ``item`` is platform through its own function or a fixture it uses."""
    function = getattr(item, "function", None)
    if function is not None and (reason := classifier.function_reason(function)):
        return reason
    fixtureinfo = getattr(item, "_fixtureinfo", None)
    for name, definitions in (fixtureinfo.name2fixturedefs.items() if fixtureinfo else ()):
        fixture = definitions[-1].func
        # An autouse fixture from a conftest or plugin applies to every test, so it tells
        # nothing about this one; one defined in the test's own file does.
        code = getattr(inspect.unwrap(fixture), "__code__", None)
        if code is None or (
            classifier.resolve(code.co_filename) != classifier.resolve(item.path) and classifier.is_autouse(fixture)
        ):
            continue
        if reason := classifier.function_reason(fixture):
            return f"fixture {name} -> {reason}"
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # Runs before pytest_shard's trylast hook, so every shard divides the same subset.
    if not config.getoption("--platform-subset"):
        return
    with gc_paused():
        _select(config, items)


def _select(config: pytest.Config, items: list[pytest.Item]) -> None:
    classifier = PlatformClassifier(config.rootpath)
    includes = [(config.invocation_params.dir / path).resolve() for path in config.getoption("--platform-include")]
    selected, deselected = [], []
    for item in items:
        if item.get_closest_marker("platform") is None and (reason := item_reason(classifier, item)):
            item.add_marker(pytest.mark.platform(reason=reason))
        path = classifier.resolve(item.path)
        keep = item.get_closest_marker("platform") is not None or any(
            path == include or path.is_relative_to(include) for include in includes
        )
        (selected if keep else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
